//! Helpers for compressing and decompressing binary data.

use std::io::Read;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("failed to compress zstd bytes: {0}")]
    ZstdCompression(std::io::Error),

    #[error("failed to decompress zstd bytes: {0}")]
    ZstdDecompression(std::io::Error),

    #[error("zstd bytes decompress to more than {max_size} bytes")]
    ZstdDecompressedTooLarge { max_size: u64 },
}

/// Encodes bytes with zstd.
///
/// # Errors
///
/// Returns an error if:
///
/// * [`Error::ZstdCompression`] if zstd compression fails.
pub fn encode_zstd_bytes(raw: &[u8]) -> Result<Vec<u8>, Error> {
    const ZSTD_LEVEL: i32 = 0;
    zstd::stream::encode_all(raw, ZSTD_LEVEL).map_err(Error::ZstdCompression)
}

/// Decodes zstd-compressed bytes.
///
/// # Errors
///
/// Returns an error if:
///
/// * [`Error::ZstdDecompression`] if zstd decompression fails.
pub fn decode_zstd_bytes(compressed: &[u8]) -> Result<Vec<u8>, Error> {
    zstd::stream::decode_all(compressed).map_err(Error::ZstdDecompression)
}

/// Decodes zstd-compressed bytes that decompress to at most `max_size` bytes, without decompressing
/// more than one byte past `max_size`.
///
/// # Returns
///
/// The decompressed bytes on success.
///
/// # Errors
///
/// Returns an error if:
///
/// * [`Error::ZstdDecompression`] if zstd decompression fails.
/// * [`Error::ZstdDecompressedTooLarge`] if the bytes decompress to more than `max_size` bytes.
///
/// # Panics
///
/// Panics if the number of decompressed bytes doesn't fit in `u64`.
pub fn decode_bounded_zstd_bytes(compressed: &[u8], max_size: u64) -> Result<Vec<u8>, Error> {
    let decoder = zstd::stream::read::Decoder::new(compressed).map_err(Error::ZstdDecompression)?;
    let mut decompressed = Vec::new();
    decoder
        .take(max_size.saturating_add(1))
        .read_to_end(&mut decompressed)
        .map_err(Error::ZstdDecompression)?;
    if u64::try_from(decompressed.len()).expect("`usize` should fit in `u64`") > max_size {
        return Err(Error::ZstdDecompressedTooLarge { max_size });
    }
    Ok(decompressed)
}

#[cfg(test)]
mod tests {
    use super::decode_zstd_bytes;
    use super::encode_zstd_bytes;

    #[test]
    fn zstd_bytes_round_trip() {
        let raw = vec![42u8; 4096];

        let compressed = encode_zstd_bytes(&raw).expect("zstd compression should succeed");
        assert!(
            compressed.len() < raw.len(),
            "zstd payload should be smaller for repeated bytes"
        );

        let decoded = decode_zstd_bytes(&compressed).expect("zstd decompression should succeed");

        assert_eq!(decoded, raw);
    }

    #[test]
    fn invalid_zstd_bytes_are_rejected() {
        let error = decode_zstd_bytes(b"not a zstd payload")
            .expect_err("invalid zstd payload should fail to decompress");

        assert!(error.to_string().contains("zstd"));
    }
}
