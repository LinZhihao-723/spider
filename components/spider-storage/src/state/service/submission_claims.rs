//! The in-process claims of the submission tokens whose job submissions are in flight, which admit
//! one submission per token at a time.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;
use std::sync::Mutex;

use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;
use tokio::sync::watch;

/// The claims of the submission tokens of the job submissions in flight in this process.
#[derive(Clone, Default)]
pub(super) struct SubmissionClaims {
    claims: Arc<Mutex<HashMap<SubmissionToken, Claimant>>>,
}

impl SubmissionClaims {
    /// Claims `token` for a submission in `resource_group_id`. While another submission holds the
    /// claim, waits for its outcome: a success is the outcome of this submission too, and any other
    /// outcome releases the claim, which this submission then takes.
    ///
    /// A claim taken after a failed submission may follow a creation whose outcome is unknown,
    /// which can still commit a job of `token`: the caller must check that the service is not
    /// shutting down before it reads `token`, as a failed creation shuts the service down before
    /// its claim is released.
    ///
    /// # Returns
    ///
    /// What the claim found.
    pub(super) async fn claim(
        &self,
        token: SubmissionToken,
        resource_group_id: ResourceGroupId,
    ) -> ClaimOutcome {
        loop {
            let (claimant_resource_group_id, mut claimant_outcome) = {
                let mut claims = self.lock();
                match claims.entry(token) {
                    Entry::Vacant(entry) => {
                        let (outcome, outcome_receiver) = watch::channel(None);
                        entry.insert(Claimant {
                            resource_group_id,
                            outcome: outcome_receiver,
                        });
                        return ClaimOutcome::Claimed(SubmissionClaim {
                            claims: self.clone(),
                            token,
                            outcome,
                        });
                    }
                    Entry::Occupied(entry) => {
                        let claimant = entry.get();
                        (claimant.resource_group_id, claimant.outcome.clone())
                    }
                }
            };
            let Ok(Some(job_id)) = claimant_outcome
                .wait_for(Option::is_some)
                .await
                .map(|outcome| *outcome)
            else {
                continue;
            };
            return if claimant_resource_group_id == resource_group_id {
                ClaimOutcome::Submitted(job_id)
            } else {
                ClaimOutcome::SubmittedInAnotherResourceGroup
            };
        }
    }

    /// Removes the claim of `token`.
    ///
    /// # Panics
    ///
    /// Panics in a debug build if `token` is not claimed.
    fn remove(&self, token: SubmissionToken) {
        let claimant = self.lock().remove(&token);
        debug_assert!(claimant.is_some(), "a released token should be claimed");
    }

    /// # Returns
    ///
    /// The guard of the claims.
    ///
    /// # Panics
    ///
    /// Panics if the claims' mutex is poisoned.
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<SubmissionToken, Claimant>> {
        self.claims
            .lock()
            .expect("the submission claims' mutex should not be poisoned")
    }
}

/// What a claim of a submission token found.
pub(super) enum ClaimOutcome {
    /// The submission holds the token's claim.
    Claimed(SubmissionClaim),

    /// Another submission of the token, in the same resource group, created the job.
    Submitted(JobId),

    /// Another submission of the token, in another resource group, created a job.
    SubmittedInAnotherResourceGroup,
}

/// A submission's claim of its token. Dropping it releases the claim without an outcome, so that a
/// waiting submission of the token takes the claim.
#[must_use]
pub(super) struct SubmissionClaim {
    claims: SubmissionClaims,
    token: SubmissionToken,
    outcome: watch::Sender<Option<JobId>>,
}

impl SubmissionClaim {
    /// Releases the claim with `job_id`, the job that the submission created, as the outcome of
    /// every submission of the token waiting for the claim.
    pub(super) fn succeed(self, job_id: JobId) {
        self.outcome.send_replace(Some(job_id));
    }
}

impl Drop for SubmissionClaim {
    fn drop(&mut self) {
        self.claims.remove(self.token);
    }
}

/// The submission that holds the claim of a token.
struct Claimant {
    resource_group_id: ResourceGroupId,

    /// The job that the submission created, once it has.
    outcome: watch::Receiver<Option<JobId>>,
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::state::test_utils::is_pending;

    /// How long a test waits for a claim that must not wait on anything the test holds.
    const TIMEOUT: Duration = Duration::from_secs(5);

    #[tokio::test]
    async fn a_claim_waits_for_the_claimant_and_shares_its_job_only_within_its_resource_group()
    -> anyhow::Result<()> {
        let claims = SubmissionClaims::default();
        let token = SubmissionToken::generate();
        let resource_group_id = ResourceGroupId::from(1);
        let job_id = JobId::from(7);
        let ClaimOutcome::Claimed(claim) = claims.claim(token, resource_group_id).await else {
            panic!("the first claim of a token should take it");
        };
        let mut same_group = Box::pin(claims.claim(token, resource_group_id));
        let mut other_group = Box::pin(claims.claim(token, ResourceGroupId::from(2)));
        assert!(is_pending(same_group.as_mut()).await);
        assert!(is_pending(other_group.as_mut()).await);

        claim.succeed(job_id);
        assert!(matches!(
            tokio::time::timeout(TIMEOUT, same_group).await?,
            ClaimOutcome::Submitted(submitted_job_id) if submitted_job_id == job_id
        ));
        assert!(matches!(
            tokio::time::timeout(TIMEOUT, other_group).await?,
            ClaimOutcome::SubmittedInAnotherResourceGroup
        ));
        assert!(
            matches!(
                claims.claim(token, resource_group_id).await,
                ClaimOutcome::Claimed(_)
            ),
            "a claim after the claimant's success should take the token"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_claim_released_without_a_job_passes_to_a_waiting_claim() -> anyhow::Result<()> {
        let claims = SubmissionClaims::default();
        let token = SubmissionToken::generate();
        let ClaimOutcome::Claimed(claim) = claims.claim(token, ResourceGroupId::from(1)).await
        else {
            panic!("the first claim of a token should take it");
        };
        let mut waiting = Box::pin(claims.claim(token, ResourceGroupId::from(2)));
        assert!(is_pending(waiting.as_mut()).await);
        assert!(
            matches!(
                claims
                    .claim(SubmissionToken::generate(), ResourceGroupId::from(1))
                    .await,
                ClaimOutcome::Claimed(_)
            ),
            "a claim of another token should not wait"
        );

        drop(claim);
        let ClaimOutcome::Claimed(waiting_claim) = tokio::time::timeout(TIMEOUT, waiting).await?
        else {
            panic!("a waiting claim should take a token released without a job");
        };
        let mut next = Box::pin(claims.claim(token, ResourceGroupId::from(1)));
        assert!(
            is_pending(next.as_mut()).await,
            "the token should be claimed again"
        );
        drop(waiting_claim);
        assert!(matches!(
            tokio::time::timeout(TIMEOUT, next).await?,
            ClaimOutcome::Claimed(_)
        ));
        Ok(())
    }
}
