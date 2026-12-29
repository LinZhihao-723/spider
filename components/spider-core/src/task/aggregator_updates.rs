//! The values that a task sets for aggregators while it runs, as they travel to storage.

use crate::job::submission::MAX_AGGREGATOR_UPDATES_SIZE;
use crate::task::AggregatorId;
use crate::task::AggregatorUpdateValue;

/// The values that one task instance contributes to aggregators: at most one per aggregator, in
/// ascending order of the IDs.
///
/// They are serialized as a msgpack list of pairs of an ID and a value.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AggregatorUpdates {
    updates: Vec<(AggregatorId, AggregatorUpdateValue)>,
}

impl AggregatorUpdates {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The updates that [`Self::to_bytes`] serialized into `bytes` on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`AggregatorUpdatesError::TooLarge`] if there are more than
    ///   [`MAX_AGGREGATOR_UPDATES_SIZE`] bytes.
    /// * [`AggregatorUpdatesError::TrailingBytes`] if bytes follow the list.
    /// * [`AggregatorUpdatesError::Unordered`] if the IDs aren't strictly ascending.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`rmp_serde::from_read`]'s errors, as [`AggregatorUpdatesError::Decode`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AggregatorUpdatesError> {
        if bytes.len() > MAX_AGGREGATOR_UPDATES_SIZE {
            return Err(AggregatorUpdatesError::TooLarge { size: bytes.len() });
        }
        let mut remaining = bytes;
        let updates: Vec<(AggregatorId, AggregatorUpdateValue)> =
            rmp_serde::from_read(&mut remaining)?;
        if !remaining.is_empty() {
            return Err(AggregatorUpdatesError::TrailingBytes {
                count: remaining.len(),
            });
        }
        if let Some(pair) = updates.windows(2).find(|pair| pair[0].0 >= pair[1].0) {
            return Err(AggregatorUpdatesError::Unordered {
                previous: pair[0].0,
                aggregator: pair[1].0,
            });
        }
        Ok(Self { updates })
    }

    /// # Returns
    ///
    /// The serialized updates.
    ///
    /// # Panics
    ///
    /// Panics if the serialization fails, which writing to memory rules out.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        rmp_serde::to_vec(&self.updates).expect("aggregator updates should serialize")
    }

    /// Sets the value for `aggregator`, in place of an earlier one.
    pub fn set(&mut self, aggregator: AggregatorId, value: AggregatorUpdateValue) {
        match self
            .updates
            .binary_search_by_key(&aggregator, |(aggregator, _)| *aggregator)
        {
            Ok(index) => self.updates[index].1 = value,
            Err(index) => self.updates.insert(index, (aggregator, value)),
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.updates.is_empty()
    }

    /// # Returns
    ///
    /// The ID and the value of each update, in ascending order of the IDs.
    #[must_use]
    pub fn as_slice(&self) -> &[(AggregatorId, AggregatorUpdateValue)] {
        &self.updates
    }
}

/// Reasons why serialized aggregator updates are invalid.
#[derive(Debug, thiserror::Error)]
pub enum AggregatorUpdatesError {
    #[error("{size} bytes exceed the limit of {MAX_AGGREGATOR_UPDATES_SIZE} bytes")]
    TooLarge { size: usize },

    #[error(transparent)]
    Decode(#[from] rmp_serde::decode::Error),

    #[error("{count} bytes follow the list")]
    TrailingBytes { count: usize },

    #[error("aggregator {} follows aggregator {}", aggregator.get(), previous.get())]
    Unordered {
        previous: AggregatorId,
        aggregator: AggregatorId,
    },
}

#[cfg(test)]
mod tests {
    use super::AggregatorUpdates;
    use super::AggregatorUpdatesError;
    use crate::job::submission::MAX_AGGREGATOR_UPDATES_SIZE;
    use crate::job::submission::MAX_AGGREGATORS_PER_JOB;
    use crate::task::AggregatorId;
    use crate::task::AggregatorUpdateValue;

    const fn update(
        raw_id: u32,
        value: AggregatorUpdateValue,
    ) -> (AggregatorId, AggregatorUpdateValue) {
        (AggregatorId::new(raw_id), value)
    }

    #[test]
    fn the_latest_value_per_aggregator_is_kept_in_ascending_order() -> anyhow::Result<()> {
        let mut updates = AggregatorUpdates::default();
        assert!(updates.is_empty());
        for (raw_id, value) in [
            (5, 1_i64.into()),
            (0, 0.5_f64.into()),
            (7, None::<i64>.into()),
            (5, 2_i64.into()),
            (3, Some(4_i64).into()),
            (0, None::<f64>.into()),
            (7, Some(1.5_f64).into()),
        ] {
            updates.set(AggregatorId::new(raw_id), value);
        }
        let expected = [
            update(0, AggregatorUpdateValue::Null),
            update(3, AggregatorUpdateValue::Int64(4)),
            update(5, AggregatorUpdateValue::Int64(2)),
            update(7, AggregatorUpdateValue::Float64(1.5)),
        ];
        assert_eq!(updates.as_slice(), expected);
        assert_eq!(AggregatorUpdates::from_bytes(&updates.to_bytes())?, updates);
        Ok(())
    }

    #[test]
    fn values_are_tagged_by_name() -> anyhow::Result<()> {
        let mut updates = AggregatorUpdates::default();
        updates.set(AggregatorId::new(0), AggregatorUpdateValue::Null);
        updates.set(AggregatorId::new(1), AggregatorUpdateValue::Int64(-7));
        let expected = [
            &[0x92, 0x92, 0, 0xa4][..],
            b"Null",
            &[0x92, 1, 0x81, 0xa5],
            b"Int64",
            &[0xf9],
        ]
        .concat();
        assert_eq!(updates.to_bytes(), expected);
        let unknown_variant = rmp_serde::to_vec(&[(0, "Decimal")])?;
        assert!(matches!(
            AggregatorUpdates::from_bytes(&unknown_variant),
            Err(AggregatorUpdatesError::Decode(_))
        ));
        Ok(())
    }

    #[test]
    fn updates_of_all_aggregators_of_a_job_are_within_the_limit() -> anyhow::Result<()> {
        let mut updates = AggregatorUpdates::default();
        for raw_id in 0..u32::try_from(MAX_AGGREGATORS_PER_JOB)? {
            updates.set(
                AggregatorId::new(raw_id),
                AggregatorUpdateValue::Float64(0.1),
            );
        }
        let bytes = updates.to_bytes();
        assert!(bytes.len() * 2 < MAX_AGGREGATOR_UPDATES_SIZE);
        assert_eq!(AggregatorUpdates::from_bytes(&bytes)?, updates);
        Ok(())
    }

    #[test]
    fn invalid_bytes_are_rejected() -> anyhow::Result<()> {
        // The header of a list with 2^32 - 1 entries.
        const HUGE_LIST: [u8; 5] = [0xdd, 0xff, 0xff, 0xff, 0xff];

        let value = AggregatorUpdateValue::Null;
        let valid = rmp_serde::to_vec(&[update(1, value), update(2, value)])?;
        assert!(AggregatorUpdates::from_bytes(&valid).is_ok());

        for undecodable in [&[][..], &valid[..valid.len() - 1], &HUGE_LIST, &[0xc1]] {
            assert!(matches!(
                AggregatorUpdates::from_bytes(undecodable),
                Err(AggregatorUpdatesError::Decode(_))
            ));
        }
        assert!(matches!(
            AggregatorUpdates::from_bytes(&[&valid[..], &[0]].concat()),
            Err(AggregatorUpdatesError::TrailingBytes { count: 1 })
        ));
        assert!(matches!(
            AggregatorUpdates::from_bytes(&vec![0; MAX_AGGREGATOR_UPDATES_SIZE + 1]),
            Err(AggregatorUpdatesError::TooLarge { .. })
        ));
        for raw_ids in [[2, 2], [2, 1]] {
            let unordered = rmp_serde::to_vec(&raw_ids.map(|raw_id| update(raw_id, value)))?;
            assert!(matches!(
                AggregatorUpdates::from_bytes(&unordered),
                Err(AggregatorUpdatesError::Unordered { .. })
            ));
        }
        Ok(())
    }
}
