//! Spider task-executor binary.
//!
//! Reads bincode-framed [`Request`](spider_task_executor::protocol::Request)s from `stdin`,
//! dispatches them through a [`TdlPackageManager`], and writes
//! [`Response`](spider_task_executor::protocol::Response)s to `stdout`. The execution manager
//! spawns this process per slot and supervises it.
//!
//! Package resolution: each `Execute` request names a TDL package; the executor looks for
//! `${SPIDER_TDL_PACKAGE_DIR}/${package}/${package}.so` and caches the loaded library by name.
//!
//! Execution model: requests are processed strictly sequentially on the main thread, which also
//! reads and writes the pipes, so that at most one task runs at a time.

use std::fs::File;
use std::io::BufReader;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use anyhow::anyhow;
use spider_task_executor::ExecutorError;
use spider_task_executor::TdlPackageManager;
use spider_task_executor::protocol::ExecutorOutcome;
use spider_task_executor::protocol::FRAME_HEADER_SIZE;
use spider_task_executor::protocol::MAX_FRAME_SIZE;
use spider_task_executor::protocol::MAX_REQUEST_FRAME_SIZE;
use spider_task_executor::protocol::Request;
use spider_task_executor::protocol::Response;
use spider_tdl::ExecutionSuccessOutcome;

/// Env var that points to the directory where compiled TDL packages live.
const SPIDER_TDL_PACKAGE_DIR: &str = "SPIDER_TDL_PACKAGE_DIR";

/// The size of the buffer for requests: what a pipe holds at once.
const READ_BUFFER_SIZE: usize = 64 * 1024;

/// Initializes tracing logging.
fn init_tracing() {
    // Send tracing output to stderr so it doesn't pollute the framed-stdout protocol channel.
    tracing_subscriber::fmt()
        .event_format(
            tracing_subscriber::fmt::format()
                .with_level(true)
                .with_target(false)
                .with_file(true)
                .with_line_number(true)
                .json(),
        )
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .init();
}

/// Runs a task from the given TDL context and inputs.
///
/// # Returns
///
/// Forwards [`spider_task_executor::TdlPackage::execute_task`]'s return values on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`TdlPackageManager::load`]'s errors.
/// * [`spider_task_executor::TdlPackage::execute_task`]'s errors.
fn run_task(
    manager: &mut TdlPackageManager,
    pkg_dir: &Path,
    package: &str,
    task_func: &str,
    raw_ctx: &[u8],
    raw_inputs: &[u8],
) -> Result<ExecutionSuccessOutcome, ExecutorError> {
    let pkg = if let Some(pkg) = manager.get(package) {
        pkg
    } else {
        let path = pkg_dir.join(package).join(format!("lib{package}.so"));
        manager.load(&path)?
    };
    pkg.execute_task(task_func, raw_ctx, raw_inputs)
}

/// Reads one length-delimited frame.
///
/// # Returns
///
/// The payload of the frame, or [`None`] if `reader` ends before a frame begins.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`std::io::Error`] if the frame exceeds the limit, or if `reader` ends inside of the frame.
///
/// ## Forwarded from calls
///
/// * [`Read::read_to_end`]'s errors.
fn read_frame(reader: &mut impl Read) -> std::io::Result<Option<Vec<u8>>> {
    let mut header = Vec::with_capacity(FRAME_HEADER_SIZE);
    reader
        .by_ref()
        .take(FRAME_HEADER_SIZE as u64)
        .read_to_end(&mut header)?;
    if header.is_empty() {
        return Ok(None);
    }
    let header: [u8; FRAME_HEADER_SIZE] = header
        .try_into()
        .map_err(|_| std::io::Error::from(ErrorKind::UnexpectedEof))?;
    let length = u32::from_be_bytes(header);
    if length as usize > MAX_REQUEST_FRAME_SIZE {
        return Err(std::io::Error::new(
            ErrorKind::InvalidData,
            format!("a request frame of {length} bytes exceeds the limit"),
        ));
    }
    let mut frame = Vec::with_capacity(length as usize);
    if reader
        .by_ref()
        .take(length.into())
        .read_to_end(&mut frame)?
        < length as usize
    {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    Ok(Some(frame))
}

/// Encodes the executor response as one length-delimited frame, reporting a failure if the response
/// exceeds the frame limit.
///
/// # Returns
///
/// The header and the serialized response on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`u64::try_from`]'s and [`u32::try_from`]'s errors.
/// * [`bincode::Options::serialize_into`]'s errors, when serializing the original response, except for
///   it exceeding the frame limit, or the replacement response that reports
///   [`ExecutorError::ResponseTooLarge`].
/// * [`rmp_serde::to_vec`]'s errors.
fn encode_response(outcome: ExecutorOutcome, elapsed_us: u64) -> Result<Vec<u8>> {
    use bincode::Options;

    let limit = u64::try_from(MAX_FRAME_SIZE)?;
    let options = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(limit);

    let response = Response::Result {
        outcome,
        elapsed_us,
    };
    let mut frame = vec![0; FRAME_HEADER_SIZE];
    match options.serialize_into(&mut frame, &response) {
        Ok(()) => {}
        Err(error) if matches!(*error, bincode::ErrorKind::SizeLimit) => {
            let error = rmp_serde::to_vec(&ExecutorError::ResponseTooLarge { limit })?;
            frame.truncate(FRAME_HEADER_SIZE);
            options.serialize_into(
                &mut frame,
                &Response::Result {
                    outcome: ExecutorOutcome::Failure { error },
                    elapsed_us,
                },
            )?;
        }
        Err(error) => return Err(error.into()),
    }
    let length = u32::try_from(frame.len() - FRAME_HEADER_SIZE)?;
    frame[..FRAME_HEADER_SIZE].copy_from_slice(&length.to_be_bytes());
    Ok(frame)
}

fn main() -> Result<()> {
    init_tracing();

    let pkg_dir: PathBuf = std::env::var_os(SPIDER_TDL_PACKAGE_DIR)
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("{SPIDER_TDL_PACKAGE_DIR} env var not set"))?;

    let mut requests = BufReader::with_capacity(
        READ_BUFFER_SIZE,
        File::from(std::io::stdin().as_fd().try_clone_to_owned()?),
    );
    let mut responses = File::from(std::io::stdout().as_fd().try_clone_to_owned()?);

    let mut manager = TdlPackageManager::new();

    tracing::info!("Executor starts.");

    while let Some(frame) = read_frame(&mut requests)
        .inspect_err(|e| tracing::error!(err = ? e, "Failed to receive request frame."))?
    {
        let req: Request = bincode::deserialize(&frame)
            .inspect_err(|e| tracing::error!(err = ? e, "Failed to deserialize request."))?;
        match req {
            Request::Execute {
                tdl_context,
                raw_ctx,
                raw_inputs,
            } => {
                let started = Instant::now();
                let outcome = match run_task(
                    &mut manager,
                    &pkg_dir,
                    &tdl_context.package,
                    &tdl_context.task_func,
                    &raw_ctx,
                    &raw_inputs,
                ) {
                    Ok(outcome) => {
                        let (outputs, children, aggregator_updates, aggregator_maps) =
                            outcome.into_parts();
                        ExecutorOutcome::Success {
                            outputs,
                            children,
                            aggregator_updates,
                            aggregator_maps,
                        }
                    }
                    Err(e) => ExecutorOutcome::Failure {
                        error: rmp_serde::to_vec(&e).inspect_err(
                            |e| tracing::error!(err = ? e, "Failed to serialize execution result."),
                        )?,
                    },
                };
                let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);

                let frame = encode_response(outcome, elapsed_us)
                    .inspect_err(|e| tracing::error!(err = ? e, "Failed to serialize response."))?;
                responses
                    .write_all(&frame)
                    .inspect_err(|e| tracing::error!(err = ? e, "Failed to send response."))?;
            }
            Request::Shutdown => {
                tracing::info!("Received shutdown request.");
                break;
            }
        }
    }

    tracing::info!("Executor exits.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use bincode::Options;

    use super::*;

    fn frame_of(payload: &[u8]) -> Vec<u8> {
        let length = u32::try_from(payload.len()).expect("a payload of a test should be small");
        [&length.to_be_bytes()[..], payload].concat()
    }

    /// Gives one byte per call, and an interruption before each.
    struct Trickle<'a> {
        bytes: &'a [u8],
        is_interrupted: bool,
    }

    impl Read for Trickle<'_> {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            self.is_interrupted = !self.is_interrupted;
            if self.is_interrupted {
                return Err(ErrorKind::Interrupted.into());
            }
            let length = self.bytes.len().min(buffer.len()).min(1);
            self.bytes.read(&mut buffer[..length])
        }
    }

    #[test]
    fn frames_are_read_one_after_the_other() -> Result<()> {
        let long = vec![7; 3 * READ_BUFFER_SIZE];
        let bytes = [frame_of(b"first"), frame_of(b""), frame_of(&long)].concat();
        let trickle = Trickle {
            bytes: &bytes,
            is_interrupted: false,
        };
        let readers: [Box<dyn Read + '_>; 2] = [
            Box::new(BufReader::with_capacity(READ_BUFFER_SIZE, &bytes[..])),
            Box::new(trickle),
        ];
        for mut reader in readers {
            assert_eq!(read_frame(&mut reader)?.as_deref(), Some(&b"first"[..]));
            assert_eq!(read_frame(&mut reader)?.as_deref(), Some(&b""[..]));
            assert_eq!(read_frame(&mut reader)?.as_deref(), Some(&long[..]));
            assert_eq!(read_frame(&mut reader)?, None);
        }
        Ok(())
    }

    #[test]
    fn a_frame_that_is_cut_or_too_long_is_an_error() {
        let frame = frame_of(b"request");
        for length in 1..frame.len() {
            let error = read_frame(&mut &frame[..length]).expect_err("the frame should be cut");
            assert_eq!(error.kind(), ErrorKind::UnexpectedEof, "{length} bytes");
        }
        let length = u32::try_from(MAX_REQUEST_FRAME_SIZE + 1).expect("the limit should fit");
        let error = read_frame(&mut &length.to_be_bytes()[..]).expect_err("it should be too long");
        assert_eq!(error.kind(), ErrorKind::InvalidData);
    }

    #[test]
    fn a_response_is_one_frame_also_if_it_is_too_large() -> Result<()> {
        for (num_bytes, is_too_large) in [(3, false), (MAX_FRAME_SIZE, true)] {
            let frame = encode_response(
                ExecutorOutcome::Success {
                    outputs: vec![1; num_bytes],
                    children: Vec::new(),
                    aggregator_updates: Vec::new(),
                    aggregator_maps: Vec::new(),
                },
                91,
            )?;
            let (header, payload) = frame.split_at(FRAME_HEADER_SIZE);
            assert_eq!(header, u32::try_from(payload.len())?.to_be_bytes());
            let Response::Result {
                outcome,
                elapsed_us,
            } = bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .reject_trailing_bytes()
                .deserialize(payload)?;
            assert_eq!(elapsed_us, 91);
            assert_eq!(
                matches!(outcome, ExecutorOutcome::Failure { .. }),
                is_too_large
            );
        }
        Ok(())
    }
}
