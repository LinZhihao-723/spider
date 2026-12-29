//! Conversions between protobuf aggregator values and their Spider core representations.

use spider_core::task::AggregatorMapPage;
use spider_core::task::AggregatorValue;
use spider_core::task::PairOrder;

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

impl From<PairOrder> for storage::AggregatorPairOrder {
    fn from(order: PairOrder) -> Self {
        match order {
            PairOrder::KeyAscending => Self::Key,
            PairOrder::ValueDescending => Self::ValueDesc,
        }
    }
}

impl From<AggregatorMapPage> for storage::JobAggregatorMapResponse {
    fn from(page: AggregatorMapPage) -> Self {
        Self {
            pairs: page
                .pairs
                .into_iter()
                .map(|(key, value)| storage::AggregatorPair { key, value })
                .collect(),
            next_after_key: page.next_after_key,
            num_keys: page.num_keys,
        }
    }
}

impl From<storage::JobAggregatorMapResponse> for AggregatorMapPage {
    fn from(response: storage::JobAggregatorMapResponse) -> Self {
        Self {
            pairs: response
                .pairs
                .into_iter()
                .map(|pair| (pair.key, pair.value))
                .collect(),
            next_after_key: response.next_after_key,
            num_keys: response.num_keys,
        }
    }
}

#[cfg(test)]
mod tests {
    use prost::Message;
    use spider_core::task::AggregatorMapPage;
    use spider_core::task::AggregatorMapQuery;
    use spider_core::task::AggregatorValue;
    use spider_core::task::PairOrder;
    use spider_core::task::aggregator_map::MAX_KEY;
    use spider_core::task::aggregator_map::MAX_PAGE_SIZE;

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
    fn full_pages_survive_protobuf_encoding_and_stay_below_their_size_limit() {
        for key_size in [4, 100, MAX_KEY] {
            let pairs = (0_u32..).map(|index| {
                let mut key = index.to_be_bytes().to_vec();
                key.resize(key_size, 0xff);
                (key, i64::MIN + i64::from(index))
            });
            let query = AggregatorMapQuery {
                order: PairOrder::KeyAscending,
                limit: None,
                after_key: None,
                with_num_keys: true,
            };
            let page = AggregatorMapPage::collect(&query, pairs, Some(u64::MAX));
            assert!(page.next_after_key.is_some());
            let encoded = storage::JobAggregatorMapResponse::from(page.clone()).encode_to_vec();
            assert!(encoded.len() <= MAX_PAGE_SIZE, "{} bytes", encoded.len());
            let decoded = storage::JobAggregatorMapResponse::decode(encoded.as_slice())
                .expect("the encoded page should decode");
            assert_eq!(AggregatorMapPage::from(decoded), page);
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
