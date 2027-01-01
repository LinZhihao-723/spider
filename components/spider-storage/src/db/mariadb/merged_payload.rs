//! The merged payload of a job's row as a bound statement parameter, written straight from its
//! pieces.

use sqlx::Encode;
use sqlx::MySql;
use sqlx::Type;
use sqlx::encode::IsNull;
use sqlx::error::BoxDynError;
use sqlx::mysql::MySqlTypeInfo;

use crate::job_submission::ValidatedCompressedJobSubmission;

/// The merged payload of a submission (see [`ValidatedCompressedJobSubmission`]) as a binary
/// statement parameter, which writes the payload's pieces into the statement's arguments without
/// joining them first.
///
/// # Type Parameters
///
/// * `'submission_lifetime` - The lifetime of the submission, which the parameter borrows.
pub(super) struct MergedPayloadParameter<'submission_lifetime> {
    pub(super) submission: &'submission_lifetime ValidatedCompressedJobSubmission,
}

impl Type<MySql> for MergedPayloadParameter<'_> {
    fn type_info() -> MySqlTypeInfo {
        <[u8] as Type<MySql>>::type_info()
    }

    fn compatible(ty: &MySqlTypeInfo) -> bool {
        <[u8] as Type<MySql>>::compatible(ty)
    }
}

impl Encode<'_, MySql> for MergedPayloadParameter<'_> {
    fn encode_by_ref(&self, buf: &mut Vec<u8>) -> Result<IsNull, BoxDynError> {
        put_length_encoded_integer(buf, self.submission.merged_len());
        for piece in self.submission.merged_payload_pieces() {
            buf.extend_from_slice(piece);
        }
        Ok(IsNull::No)
    }

    fn size_hint(&self) -> usize {
        usize::try_from(self.submission.merged_len())
            .map_or(usize::MAX, |len| len.saturating_add(9))
    }
}

/// Appends `value` to `buf` as a length-encoded integer of the client/server protocol, which
/// precedes a string or byte parameter.
fn put_length_encoded_integer(buf: &mut Vec<u8>, value: u64) {
    let bytes = value.to_le_bytes();
    match value {
        0..=250 => buf.push(bytes[0]),
        251..=0xffff => {
            buf.push(0xfc);
            buf.extend_from_slice(&bytes[..2]);
        }
        0x1_0000..=0xff_ffff => {
            buf.push(0xfd);
            buf.extend_from_slice(&bytes[..3]);
        }
        _ => {
            buf.push(0xfe);
            buf.extend_from_slice(&bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use sqlx::Encode;
    use sqlx::MySql;

    use super::MergedPayloadParameter;
    use super::put_length_encoded_integer;
    use crate::state::test_utils::create_test_incompressible_prepared_child;

    #[tokio::test]
    async fn a_merged_payload_encodes_as_the_bytes_of_its_joined_pieces() -> anyhow::Result<()> {
        for num_input_bytes in [0, 300, 70_000] {
            let prepared = create_test_incompressible_prepared_child(num_input_bytes).await;
            let submission = prepared.submission();
            let joined = submission.merged_payload_pieces().concat();

            let mut parameter = Vec::new();
            let _ = Encode::<MySql>::encode_by_ref(
                &MergedPayloadParameter { submission },
                &mut parameter,
            )
            .expect("a merged payload should encode");
            let mut bytes = Vec::new();
            let _ = Encode::<MySql>::encode_by_ref(&joined.as_slice(), &mut bytes)
                .expect("bytes should encode");

            assert_eq!(parameter, bytes, "{num_input_bytes} input bytes");
            assert_eq!(u64::try_from(joined.len())?, submission.merged_len());
        }
        Ok(())
    }

    #[test]
    fn a_length_is_encoded_as_sqlx_encodes_the_length_of_a_byte_parameter() -> anyhow::Result<()> {
        for len in [0, 250, 251, 0xffff, 0x1_0000, 0xff_ffff, 0x100_0000] {
            let bytes = vec![0_u8; len];
            let mut expected = Vec::new();
            let _ = Encode::<MySql>::encode_by_ref(&bytes.as_slice(), &mut expected)
                .expect("bytes should encode");
            expected.truncate(expected.len() - len);

            let mut prefix = Vec::new();
            put_length_encoded_integer(&mut prefix, u64::try_from(len)?);

            assert_eq!(prefix, expected, "{len}");
        }
        Ok(())
    }
}
