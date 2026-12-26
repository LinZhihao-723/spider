//! Conversions between protobuf aggregator values and their Spider core representations.

use spider_core::task::AggregatorValue;

use crate::common;
use crate::error::Error;
use crate::storage;

impl From<AggregatorValue> for storage::AggregatorValue {
    fn from(value: AggregatorValue) -> Self {
        let value = match value {
            AggregatorValue::Null => storage::aggregator_value::Value::Null(common::Void {}),
            AggregatorValue::Int64(value) => storage::aggregator_value::Value::Int64Value(value),
            AggregatorValue::Float64(value) => {
                storage::aggregator_value::Value::Float64Value(value)
            }
            AggregatorValue::Overflow => {
                storage::aggregator_value::Value::Overflow(common::Void {})
            }
        };
        Self { value: Some(value) }
    }
}

impl TryFrom<storage::AggregatorValue> for AggregatorValue {
    type Error = Error;

    fn try_from(value: storage::AggregatorValue) -> Result<Self, Self::Error> {
        match value.value {
            Some(storage::aggregator_value::Value::Null(_)) => Ok(Self::Null),
            Some(storage::aggregator_value::Value::Int64Value(value)) => Ok(Self::Int64(value)),
            Some(storage::aggregator_value::Value::Float64Value(value)) => Ok(Self::Float64(value)),
            Some(storage::aggregator_value::Value::Overflow(_)) => Ok(Self::Overflow),
            None => Err(Error::AggregatorValueKindMissing),
        }
    }
}

#[cfg(test)]
mod tests {
    use prost::Message;
    use spider_core::task::AggregatorValue;

    use crate::error::Error;
    use crate::storage;

    #[test]
    fn aggregator_values_survive_protobuf_encoding() {
        for value in [
            AggregatorValue::Null,
            AggregatorValue::Int64(0),
            AggregatorValue::Int64(i64::MIN),
            AggregatorValue::Int64(i64::MAX),
            AggregatorValue::Float64(0.0),
            AggregatorValue::Float64(f64::NEG_INFINITY),
            AggregatorValue::Overflow,
        ] {
            let encoded = storage::AggregatorValue::from(value).encode_to_vec();
            let decoded = storage::AggregatorValue::decode(encoded.as_slice())
                .expect("encoded aggregator value should decode");
            assert_eq!(
                AggregatorValue::try_from(decoded)
                    .expect("protocol aggregator value conversion should succeed"),
                value
            );
        }
    }

    #[test]
    fn unknown_aggregator_value_kind_is_rejected() {
        // A `uint64` field with tag 5, which no `value` kind uses.
        const UNKNOWN_KIND: &[u8] = &[5 << 3, 1];

        let decoded = storage::AggregatorValue::decode(UNKNOWN_KIND)
            .expect("unknown fields should be skipped");
        assert!(matches!(
            AggregatorValue::try_from(decoded),
            Err(Error::AggregatorValueKindMissing)
        ));
    }
}
