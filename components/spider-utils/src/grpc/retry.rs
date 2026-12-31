//! An async retry helper for transient gRPC call failures.

use std::error::Error;
use std::future::Future;
use std::time::Duration;

use rand::Rng;
use tonic::Code;
use tonic::ConnectError;
use tonic::Status;

/// Tunable retry policy for transient gRPC call failures.
#[derive(Clone, Copy, Debug)]
pub struct RetryConfig {
    /// The number of retries allowed after the initial attempt.
    pub max_retries: usize,
    /// The upper bound on the exponential backoff between attempts.
    pub max_backoff: Duration,
}

impl Default for RetryConfig {
    /// # Returns
    ///
    /// A [`RetryConfig`] with [`DEFAULT_MAX_RETRIES`] retries and a [`DEFAULT_MAX_BACKOFF`] backoff
    /// cap.
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            max_backoff: DEFAULT_MAX_BACKOFF,
        }
    }
}

/// Repeatedly invokes an async gRPC call until it succeeds, a non-retriable error occurs, or the
/// retry budget is exhausted.
///
/// Between attempts, the helper sleeps for an exponentially increasing backoff that doubles on each
/// retry, capped at `max_backoff`, plus a small random jitter, so the actual wait may slightly
/// exceed `max_backoff`.
///
/// `max_retries` counts the retries allowed *after* the initial attempt, so `grpc_call` is invoked
/// at most `max_retries + 1` times.
///
/// # Type Parameters
///
/// * `ResponseType` - The success value produced by `grpc_call`.
/// * `ErrorType` - The error produced by `grpc_call`.
/// * `GrpcCall` - The closure performing the gRPC call.
/// * `FutureType` - The `Send` future returned by `grpc_call`.
/// * `RetriableCheck` - Classifies an error as retriable or not.
///
/// # Returns
///
/// The first `Ok` value returned by `grpc_call`.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * `grpc_call`'s errors, if:
///   * The error is rejected by `is_retriable`.
///   * The retry budget is exhausted.
pub async fn execute_with_retry<
    ResponseType,
    ErrorType,
    GrpcCall: FnMut() -> FutureType,
    FutureType: Future<Output = Result<ResponseType, ErrorType>> + Send,
    RetriableCheck: Fn(&ErrorType) -> bool,
>(
    max_retries: usize,
    max_backoff: Duration,
    mut grpc_call: GrpcCall,
    is_retriable: RetriableCheck,
) -> Result<ResponseType, ErrorType> {
    let mut retry = 0usize;
    loop {
        let error = match grpc_call().await {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        if !is_retriable(&error) || retry >= max_retries {
            return Err(error);
        }
        tokio::time::sleep(backoff(retry, max_backoff)).await;
        retry += 1;
    }
}

/// Executes a gRPC call under the retry policy configured by `retry_config`, retrying only the
/// errors that [`is_retriable_status`] accepts.
///
/// # Type Parameters
///
/// * `ResponseType` - The success value produced by `grpc_call`.
/// * `GrpcCall` - The closure performing the gRPC round-trip.
/// * `FutureType` - The `Send` future returned by `grpc_call`.
///
/// # Returns
///
/// The first successful response returned by `grpc_call`.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`execute_with_retry`]'s errors.
pub async fn call_with_retry<
    ResponseType,
    GrpcCall: FnMut() -> FutureType,
    FutureType: Future<Output = Result<ResponseType, Status>> + Send,
>(
    retry_config: RetryConfig,
    grpc_call: GrpcCall,
) -> Result<ResponseType, Status> {
    execute_with_retry(
        retry_config.max_retries,
        retry_config.max_backoff,
        grpc_call,
        is_retriable_status,
    )
    .await
}

/// Like [`call_with_retry`], but for a gRPC call that can be made again without harm.
///
/// Such a call changes nothing on the server, or nothing more if it is made again, and so can also
/// be retried after any other failure on the client's side, such as a silent connection.
///
/// # Type Parameters
///
/// * `ResponseType` - The success value produced by `grpc_call`.
/// * `GrpcCall` - The closure performing the gRPC round-trip.
/// * `FutureType` - The `Send` future returned by `grpc_call`.
///
/// # Returns
///
/// The first successful response returned by `grpc_call`.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`execute_with_retry`]'s errors.
pub async fn read_with_retry<
    ResponseType,
    GrpcCall: FnMut() -> FutureType,
    FutureType: Future<Output = Result<ResponseType, Status>> + Send,
>(
    retry_config: RetryConfig,
    grpc_call: GrpcCall,
) -> Result<ResponseType, Status> {
    execute_with_retry(
        retry_config.max_retries,
        retry_config.max_backoff,
        grpc_call,
        |status| is_retriable_status(status) || is_client_failure(status),
    )
    .await
}

/// Like [`call_with_retry`], but for a gRPC call that the server must not get twice, and so is only
/// retried if it was never sent.
///
/// # Type Parameters
///
/// * `ResponseType` - The success value produced by `grpc_call`.
/// * `GrpcCall` - The closure performing the gRPC round-trip.
/// * `FutureType` - The `Send` future returned by `grpc_call`.
///
/// # Returns
///
/// The first successful response returned by `grpc_call`.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`execute_with_retry`]'s errors.
pub async fn send_once_with_retry<
    ResponseType,
    GrpcCall: FnMut() -> FutureType,
    FutureType: Future<Output = Result<ResponseType, Status>> + Send,
>(
    retry_config: RetryConfig,
    grpc_call: GrpcCall,
) -> Result<ResponseType, Status> {
    execute_with_retry(
        retry_config.max_retries,
        retry_config.max_backoff,
        grpc_call,
        was_never_sent,
    )
    .await
}

/// # Returns
///
/// Whether `status` was made for a request that was certainly never sent, since:
///
/// * the connection couldn't be established; or
/// * the connection was lost first, for which hyper has an error.
#[must_use]
pub fn was_never_sent(status: &Status) -> bool {
    let mut source = status.source();
    while let Some(error) = source {
        if error.is::<ConnectError>() {
            return true;
        }
        source = error.source();
    }
    status.code() == Code::Cancelled
        && is_client_failure(status)
        && status.message() == NEVER_SENT_MESSAGE
}

/// # Returns
///
/// Whether `status` was made on the client's side, since a status that comes from the server has no
/// source.
#[must_use]
pub fn is_client_failure(status: &Status) -> bool {
    status.source().is_some()
}

/// The default number of retries allowed after the initial attempt.
const DEFAULT_MAX_RETRIES: usize = 10;
/// The default upper bound on the exponential backoff between attempts.
const DEFAULT_MAX_BACKOFF: Duration = Duration::from_secs(3);

/// The message of hyper's error for a request that was never sent.
const NEVER_SENT_MESSAGE: &str = "operation was canceled";

/// Classifies a gRPC [`Status`] as retriable.
///
/// # Returns
///
/// Whether `status` is retriable, which holds if:
///
/// * the request was never sent;
/// * its code is [`Code::Unavailable`] and it comes from the server, which signals that the request
///   may be retried; or
/// * its code is [`Code::Unknown`] and it carries a [`tonic::transport::Error`] source, which is
///   how tonic surfaces a client-side transport failure (such as a dropped connection) that is
///   worth retrying.
///
/// A connection that was closed because the server didn't answer keep-alives also gives
/// [`Code::Unavailable`], but isn't retriable: the server may only be slow, and then gets the
/// request again each time.
fn is_retriable_status(status: &Status) -> bool {
    match status.code() {
        _ if was_never_sent(status) => true,
        Code::Unavailable => !is_client_failure(status),
        Code::Unknown => status
            .source()
            .is_some_and(|source| source.downcast_ref::<tonic::transport::Error>().is_some()),
        _ => false,
    }
}

/// Computes the delay before the `retry`-th retry.
///
/// # Returns
///
/// An exponentially increasing delay capped at `max_backoff`, plus a small random jitter; the
/// returned value may slightly exceed `max_backoff`.
#[must_use]
pub fn backoff(retry: usize, max_backoff: Duration) -> Duration {
    /// The backoff applied before the first retry, doubled on each subsequent retry.
    const INITIAL_BACKOFF: Duration = Duration::from_millis(100);
    /// The maximum random jitter, in milliseconds, added on top of the capped backoff.
    const MAX_JITTER_MILLIS: u64 = 20;

    let capped = u32::try_from(retry)
        .ok()
        .and_then(|shift| 1u32.checked_shl(shift))
        .and_then(|multiplier| INITIAL_BACKOFF.checked_mul(multiplier))
        .unwrap_or(max_backoff)
        .min(max_backoff);
    let jitter = Duration::from_millis(rand::rng().random_range(0..=MAX_JITTER_MILLIS));
    capped.saturating_add(jitter)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use tonic::Code;
    use tonic::ConnectError;
    use tonic::Status;

    use super::RetryConfig;
    use super::backoff;
    use super::call_with_retry;
    use super::execute_with_retry;
    use super::read_with_retry;
    use super::send_once_with_retry;

    /// A negligible cap so the tests never sleep for a meaningful amount of time.
    const TEST_MAX_BACKOFF: Duration = Duration::from_millis(1);

    #[tokio::test]
    async fn succeeds_on_first_attempt() {
        let calls = AtomicUsize::new(0);
        let result: Result<i32, i32> = execute_with_retry(
            3,
            TEST_MAX_BACKOFF,
            async || {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(42)
            },
            |_error| true,
        )
        .await;

        assert_eq!(result, Ok(42));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn succeeds_after_retriable_failures() {
        let calls = AtomicUsize::new(0);
        let result: Result<i32, i32> = execute_with_retry(
            5,
            TEST_MAX_BACKOFF,
            async || {
                let attempt = calls.fetch_add(1, Ordering::Relaxed);
                if attempt < 2 { Err(-1) } else { Ok(7) }
            },
            |_error| true,
        )
        .await;

        assert_eq!(result, Ok(7));
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }

    #[tokio::test]
    async fn non_retriable_error_returns_immediately() {
        let calls = AtomicUsize::new(0);
        let result: Result<i32, i32> = execute_with_retry(
            3,
            TEST_MAX_BACKOFF,
            async || {
                calls.fetch_add(1, Ordering::Relaxed);
                Err(99)
            },
            |error| *error != 99,
        )
        .await;

        assert_eq!(result, Err(99));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn retries_are_exhausted() {
        let max_retries = 4usize;
        let calls = AtomicUsize::new(0);
        let result: Result<i32, i32> = execute_with_retry(
            max_retries,
            TEST_MAX_BACKOFF,
            async || {
                calls.fetch_add(1, Ordering::Relaxed);
                Err(-7)
            },
            |_error| true,
        )
        .await;

        assert_eq!(result, Err(-7));
        assert_eq!(calls.load(Ordering::Relaxed), max_retries + 1);
    }

    #[tokio::test]
    async fn call_with_retry_retries_unavailable_then_succeeds() {
        let config = RetryConfig {
            max_retries: 5,
            max_backoff: TEST_MAX_BACKOFF,
        };
        let calls = AtomicUsize::new(0);
        let result: Result<i32, Status> = call_with_retry(config, async || {
            let attempt = calls.fetch_add(1, Ordering::Relaxed);
            if attempt < 2 {
                Err(Status::unavailable("connection lost"))
            } else {
                Ok(11)
            }
        })
        .await;

        assert_eq!(
            result.expect("call_with_retry should succeed after retriable failures"),
            11
        );
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }

    #[tokio::test]
    async fn call_with_retry_returns_immediately_on_non_retriable_status() {
        let config = RetryConfig {
            max_retries: 5,
            max_backoff: TEST_MAX_BACKOFF,
        };
        let calls = AtomicUsize::new(0);
        let result: Result<i32, Status> = call_with_retry(config, async || {
            calls.fetch_add(1, Ordering::Relaxed);
            Err(Status::not_found("missing"))
        })
        .await;

        assert_eq!(
            result
                .expect_err("call_with_retry should propagate a non-retriable status")
                .code(),
            Code::NotFound
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn calls_are_retried_as_far_as_they_may_be_sent_twice() {
        /// Who has made a status.
        #[derive(Clone, Copy, Debug)]
        enum Origin {
            Server,
            Client,
            Connect,
        }

        let config = RetryConfig {
            max_retries: 1,
            max_backoff: TEST_MAX_BACKOFF,
        };
        let failure = |code, message: &str, origin| {
            let mut status = Status::new(code, message);
            match origin {
                Origin::Server => {}
                Origin::Client => {
                    status.set_source(Arc::new(std::io::Error::other("broken pipe")));
                }
                Origin::Connect => {
                    status.set_source(Arc::new(ConnectError("refused".into())));
                }
            }
            status
        };
        let never_sent = "operation was canceled";
        for (code, message, origin, expected_num_calls) in [
            (Code::Cancelled, never_sent, Origin::Client, [2, 2, 2]),
            (Code::Cancelled, never_sent, Origin::Server, [1, 1, 1]),
            (Code::Unavailable, "refused", Origin::Connect, [2, 2, 2]),
            (Code::Unavailable, "stopping", Origin::Server, [2, 2, 1]),
            (Code::Unavailable, "http2 error", Origin::Client, [1, 2, 1]),
            (
                Code::Cancelled,
                "Timeout expired",
                Origin::Client,
                [1, 2, 1],
            ),
            (
                Code::Internal,
                "h2 protocol error",
                Origin::Client,
                [1, 2, 1],
            ),
            (
                Code::ResourceExhausted,
                "h2 protocol error",
                Origin::Client,
                [1, 2, 1],
            ),
            (Code::Unknown, "broken pipe", Origin::Client, [1, 2, 1]),
            (Code::Internal, "a server error", Origin::Server, [1, 1, 1]),
            (Code::OutOfRange, "too large", Origin::Server, [1, 1, 1]),
        ] {
            let num_calls = [const { AtomicUsize::new(0) }; 3];
            let call = |index: usize| {
                num_calls[index].fetch_add(1, Ordering::Relaxed);
                std::future::ready(Err::<(), _>(failure(code, message, origin)))
            };
            let results = [
                call_with_retry(config, || call(0)).await,
                read_with_retry(config, || call(1)).await,
                send_once_with_retry(config, || call(2)).await,
            ];
            for result in results {
                assert_eq!(result.expect_err("every call should fail").code(), code);
            }
            assert_eq!(
                num_calls.map(AtomicUsize::into_inner),
                expected_num_calls,
                "{code:?}, {message}, {origin:?}"
            );
        }
    }

    #[test]
    fn backoff_stays_within_jitter_bounds() {
        /// The expected initial backoff, mirroring the implementation's private constant.
        const EXPECTED_INITIAL_BACKOFF: Duration = Duration::from_millis(100);
        /// The expected maximum jitter, mirroring the implementation's private constant.
        const EXPECTED_MAX_JITTER: Duration = Duration::from_millis(20);

        for (retry, max_backoff) in [
            (0usize, Duration::from_millis(1000)),
            (3usize, Duration::from_millis(1000)),
            (5usize, Duration::from_millis(1000)),
        ] {
            let capped_expected = (EXPECTED_INITIAL_BACKOFF * (1u32 << retry)).min(max_backoff);
            for _ in 0..100 {
                let actual = backoff(retry, max_backoff);
                assert!(
                    actual >= capped_expected,
                    "backoff {actual:?} is below the expected floor {capped_expected:?}"
                );
                assert!(
                    actual <= capped_expected + EXPECTED_MAX_JITTER,
                    "backoff {actual:?} exceeds the expected ceiling {:?}",
                    capped_expected + EXPECTED_MAX_JITTER
                );
            }
        }
    }
}
