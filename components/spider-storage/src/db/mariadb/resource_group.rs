use std::sync::Arc;

use async_trait::async_trait;
use const_format::formatcp;
use dashmap::DashSet;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use sqlx::Connection;
use sqlx::MySqlPool;
use subtle::ConstantTimeEq;

use crate::db::DbError;
use crate::db::ResourceGroupManagement;
use crate::db::mariadb::MariaDbStorageConnector;
use crate::db::mariadb::batch::Statement;
use crate::db::mariadb::mysql_error::is_duplicate_entry;
use crate::db::mariadb::run_read_committed_tx;
use crate::db::mariadb::schema::RESOURCE_GROUPS_TABLE_NAME;

/// The IDs of resource groups that exist in the database, shared by a connector's clones.
///
/// Every ID in it is the ID of a resource group whose row was committed when the ID was added, and
/// resource groups are never deleted, so every ID in it names an existing resource group.
#[derive(Clone, Debug, Default)]
pub(super) struct KnownResourceGroups {
    ids: Arc<DashSet<ResourceGroupId>>,
}

impl KnownResourceGroups {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The IDs of every resource group in the database of `pool` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::QueryScalar::fetch_all`]'s errors.
    pub(super) async fn load(pool: &MySqlPool) -> Result<Self, sqlx::Error> {
        const QUERY: &str = formatcp!("SELECT `id` FROM `{RESOURCE_GROUPS_TABLE_NAME}`;");

        let ids = sqlx::query_scalar::<_, ResourceGroupId>(QUERY)
            .fetch_all(pool)
            .await?;
        Ok(Self {
            ids: Arc::new(ids.into_iter().collect()),
        })
    }

    /// Adds `resource_group_id`, the ID of a resource group whose row is committed.
    fn insert(&self, resource_group_id: ResourceGroupId) {
        self.ids.insert(resource_group_id);
    }
}

impl MariaDbStorageConnector {
    /// Adds `resource_group_id` to the known resource groups without checking that the database
    /// holds it, so that a test can make the known resource groups name an absent resource group.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn insert_unchecked_known_resource_group(&self, resource_group_id: ResourceGroupId) {
        self.known_resource_groups.insert(resource_group_id);
    }

    /// Checks that `resource_group_id` names a resource group: in the known resource groups if it
    /// is there, without any I/O, or else in the database, in one round trip, adding it to the
    /// known resource groups if the database holds it.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::ResourceGroupNotFound`] if the database holds no resource group of
    ///   `resource_group_id`.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::raw_sql::RawSql::fetch_all`]'s errors.
    pub(super) async fn ensure_known_resource_group(
        &self,
        resource_group_id: ResourceGroupId,
    ) -> Result<(), DbError> {
        const QUERY_PREFIX: &str =
            formatcp!("SELECT `id` FROM `{RESOURCE_GROUPS_TABLE_NAME}` WHERE `id` = ");

        if self.known_resource_groups.ids.contains(&resource_group_id) {
            return Ok(());
        }
        let statement = Statement::new(QUERY_PREFIX).id(resource_group_id);
        let rows = sqlx::raw_sql(statement.as_str())
            .fetch_all(&self.pool)
            .await?;
        if rows.is_empty() {
            return Err(DbError::ResourceGroupNotFound(resource_group_id));
        }
        self.known_resource_groups.insert(resource_group_id);
        Ok(())
    }
}

#[async_trait]
impl ResourceGroupManagement for MariaDbStorageConnector {
    async fn add(
        &self,
        credentials: ExternalResourceGroupCredentials,
    ) -> Result<ResourceGroupId, DbError> {
        const QUERY: &str = formatcp!(
            "INSERT INTO `{table}` (`external_id`, `password`) VALUES (?, ?);",
            table = RESOURCE_GROUPS_TABLE_NAME,
        );

        let resource_group_id = sqlx::query(QUERY)
            .bind(credentials.get_external_resource_group_id())
            .bind(credentials.get_password())
            .execute(&self.pool)
            .await
            .map_err(|e| match e {
                e if is_duplicate_entry(&e) => DbError::ResourceGroupAlreadyExists(
                    credentials.get_external_resource_group_id().to_owned(),
                ),
                e => e.into(),
            })?
            .last_insert_id();
        let resource_group_id = ResourceGroupId::from(resource_group_id);
        self.known_resource_groups.insert(resource_group_id);
        Ok(resource_group_id)
    }

    async fn add_or_verify(
        &self,
        credentials: ExternalResourceGroupCredentials,
    ) -> Result<ResourceGroupId, DbError> {
        const INSERT_QUERY: &str = formatcp!(
            "INSERT INTO `{table}` (`external_id`, `password`) VALUES (?, ?);",
            table = RESOURCE_GROUPS_TABLE_NAME,
        );
        const SELECT_QUERY: &str = formatcp!(
            "SELECT `id`, `password` FROM `{table}` WHERE `external_id` = ? LOCK IN SHARE MODE;",
            table = RESOURCE_GROUPS_TABLE_NAME,
        );

        let resource_group_id = run_read_committed_tx(self.pool.clone(), async move |connection| {
            let mut tx = connection.begin().await?;
            if let Some((resource_group_id, stored_password)) =
                sqlx::query_as::<_, (ResourceGroupId, Vec<u8>)>(SELECT_QUERY)
                    .bind(credentials.get_external_resource_group_id())
                    .fetch_optional(&mut *tx)
                    .await?
            {
                if !bool::from(stored_password.ct_eq(credentials.get_password())) {
                    return Err(DbError::InvalidPassword(resource_group_id));
                }
                tx.commit().await?;
                return Ok(resource_group_id);
            }

            let inserted_resource_group_id = match sqlx::query(INSERT_QUERY)
                .bind(credentials.get_external_resource_group_id())
                .bind(credentials.get_password())
                .execute(&mut *tx)
                .await
            {
                Ok(result) => Some(ResourceGroupId::from(result.last_insert_id())),
                Err(error) if is_duplicate_entry(&error) => None,
                Err(error) => return Err(error.into()),
            };

            if let Some(resource_group_id) = inserted_resource_group_id {
                tx.commit().await?;
                return Ok(resource_group_id);
            }

            let (resource_group_id, stored_password) =
                sqlx::query_as::<_, (ResourceGroupId, Vec<u8>)>(SELECT_QUERY)
                    .bind(credentials.get_external_resource_group_id())
                    .fetch_one(&mut *tx)
                    .await?;
            if !bool::from(stored_password.ct_eq(credentials.get_password())) {
                return Err(DbError::InvalidPassword(resource_group_id));
            }
            tx.commit().await?;
            Ok(resource_group_id)
        })
        .await?;
        self.known_resource_groups.insert(resource_group_id);
        Ok(resource_group_id)
    }

    async fn verify(
        &self,
        resource_group_id: ResourceGroupId,
        password: &[u8],
    ) -> Result<(), DbError> {
        const QUERY: &str = formatcp!(
            "SELECT `password` FROM `{table}` WHERE `id` = ?;",
            table = RESOURCE_GROUPS_TABLE_NAME,
        );

        let Some(stored_password) = sqlx::query_scalar::<_, Vec<u8>>(QUERY)
            .bind(resource_group_id)
            .fetch_optional(&self.pool)
            .await?
        else {
            return Err(DbError::ResourceGroupNotFound(resource_group_id));
        };

        if stored_password.ct_eq(password).into() {
            Ok(())
        } else {
            Err(DbError::InvalidPassword(resource_group_id))
        }
    }

    async fn delete(&self, _resource_group_id: ResourceGroupId) -> Result<(), DbError> {
        todo!("not implemented")
    }
}
