//! Process supervisor for `spider-task-executor` subprocesses.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;

use bincode::Options;
use bytes::Bytes;
use bytes::BytesMut;
use futures_util::Sink;
use futures_util::SinkExt;
use futures_util::Stream;
use futures_util::StreamExt;
use spider_core::job::submission::ChildJobSubmission;
use spider_core::task::TaskContext;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::ExecutionContext;
use spider_task_executor::protocol::ExecutorOutcome;
use spider_task_executor::protocol::MAX_FRAME_SIZE;
use spider_task_executor::protocol::Request;
use spider_task_executor::protocol::Response;
use spider_utils::wire::WireError;
use tokio::io::AsyncRead;
use tokio::process::Child;
use tokio::process::ChildStdin;
use tokio::process::ChildStdout;
use tokio::process::Command;
use tokio::sync::Semaphore;
use tokio::sync::SemaphorePermit;
use tokio_util::codec::FramedRead;
use tokio_util::codec::FramedWrite;
use tokio_util::codec::LengthDelimitedCodec;
use tokio_util::codec::LinesCodec;
use tokio_util::codec::LinesCodecError;

use crate::executor_log_collection::ExecutorLogHandle;

/// Pool configuration. Supplied once at construction time and never mutated.
#[derive(Debug, Clone)]
pub struct ProcessPoolConfig {
    /// Number of executor subprocesses the pool keeps running.
    pub num_executors: NonZeroUsize,

    /// Absolute path to the `spider-task-executor` binary the pool will spawn.
    pub executor_binary_path: PathBuf,

    /// Directory exposed to the child via `SPIDER_TDL_PACKAGE_DIR`. The executor resolves
    /// `${dir}/<package>/lib<package>.so` for each package it dispatches.
    pub package_dir: PathBuf,

    /// Maximum length, in bytes, of a single log line captured from an executor's stderr. A longer
    /// line is dropped with a warning, and capture resumes at the next line boundary.
    pub max_log_line_bytes: NonZeroUsize,

    /// Names of environment variables forwarded from the execution manager's process into each
    /// spawned executor. For each key, the value is read from this process's environment at spawn
    /// time and set on the child; a key that is unset (or non-Unicode) is skipped with a warning.
    pub inherited_env: Vec<String>,
}

/// Request to execute a task inside the spawned task executor.
#[derive(Debug)]
pub struct ExecuteRequest {
    pub job_id: JobId,
    pub task_id: TaskId,
    pub resource_group_id: ResourceGroupId,
    pub ctx: ExecutionContext,
}

/// Outcome of a single [`ProcessPool::execute`] call.
#[derive(Debug)]
pub enum Outcome {
    /// Task ran to completion. `outputs` is the wire-format
    /// [`spider_core::types::io::TaskOutputsSerializer`] buffer ready to forward to storage as
    /// `serialized_outputs`. `children` retains compressed job submissions in submission order.
    /// `aggregator_updates` is the serialized [`spider_core::task::AggregatorUpdates`], ready to
    /// forward to storage as `serialized_aggregator_updates`, and is empty if there are none.
    /// `aggregator_maps` is the serialized [`spider_core::task::AggregatorMaps`], ready to forward
    /// to storage as `serialized_aggregator_maps`, and is empty if there are none.
    /// `elapsed_us` is the in-FFI duration measured by the executor.
    Success {
        outputs: Vec<u8>,
        children: Vec<ChildJobSubmission>,
        aggregator_updates: Vec<u8>,
        aggregator_maps: Vec<u8>,
        elapsed_us: u64,
    },

    /// Task ran to completion but returned an error. `error` is the msgpack-encoded
    /// [`spider_task_executor::ExecutorError`].
    InTaskFailure { error: Vec<u8>, elapsed_us: u64 },

    /// The executor returned a malformed or oversized response.
    InvalidResponse { message: String },

    /// `hard_timeout` elapsed before the executor replied. The pool has `SIGKILL`-ed the process.
    Timeout { hard_timeout: Duration },

    /// The executor process exited (or closed stdout) before replying.
    ExecutorCrash { exit_status: Option<i32> },
}

impl Outcome {
    /// # Returns
    ///
    /// Whether the task ran to completion and added maps to aggregators.
    #[must_use]
    pub fn has_aggregator_maps(&self) -> bool {
        matches!(self, Self::Success { aggregator_maps, .. } if !aggregator_maps.is_empty())
    }

    /// Decodes one bounded executor response, retaining serialized payloads verbatim.
    ///
    /// # Returns
    ///
    /// The reported outcome, or [`Self::InvalidResponse`] if the frame is malformed or too large.
    fn decode_response(bytes: &[u8]) -> Self {
        match bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_FRAME_SIZE as u64)
            .reject_trailing_bytes()
            .deserialize::<Response>(bytes)
        {
            Ok(Response::Result {
                outcome,
                elapsed_us,
            }) => match outcome {
                ExecutorOutcome::Success {
                    outputs,
                    children,
                    aggregator_updates,
                    aggregator_maps,
                } => Self::Success {
                    outputs,
                    children,
                    aggregator_updates,
                    aggregator_maps,
                    elapsed_us,
                },
                ExecutorOutcome::Failure { error } => Self::InTaskFailure { error, elapsed_us },
            },
            Err(error) => Self::InvalidResponse {
                message: error.to_string(),
            },
        }
    }
}

/// Internal failure of the pool itself, distinct from a task-execution [`Outcome`]. These indicate
/// the pool can't serve the current request (and possibly any future request).
///
/// This error may indicate a non-recoverable failure. The upper-level caller may need to close the
/// entire process pool and restart the execution manager service from the ground.
#[derive(Debug, thiserror::Error)]
pub enum InternalError {
    /// An execution was admitted, but a failed respawn left no executor to run it.
    #[error("task executor process is not running")]
    NotRunning,

    /// Failed to spawn the executor on any I/O step during spawn.
    #[error("failed to create an executor process: {0}")]
    ExecutorCreationFailure(#[from] std::io::Error),

    /// Failed to msgpack-encode the [`TaskContext`] when building the executor request.
    #[error("failed to encode task context: {0}")]
    EncodeTaskContext(#[from] rmp_serde::encode::Error),

    /// Failed to wire-format-encode the task inputs when building the executor request.
    #[error("failed to encode task inputs: {0}")]
    EncodeTaskInputs(#[from] WireError),

    /// Failed to construct the [`TaskContext`] when building the executor request.
    #[error("failed to build task context: {0}")]
    BuildTaskContext(#[from] spider_core::task::Error),
}

/// The process pool of pre-forked task executor subprocesses ready for task execution.
pub struct ProcessPool {
    config: ProcessPoolConfig,
    next_executor_id: AtomicU64,
    log_handle: ExecutorLogHandle,
    /// Admits as many concurrent [`Self::execute`] callers as there are executors.
    execution_permits: Semaphore,
    idle_executors: Mutex<Vec<ExecutorHandle>>,
}

impl ProcessPool {
    /// Factory function.
    ///
    /// Spawns the initial executor processes and returns a ready-to-use pool.
    ///
    /// # Returns
    ///
    /// A pool that already holds [`ProcessPoolConfig::num_executors`] freshly spawned executors on
    /// success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::spawn_executor`]'s errors.
    pub fn new(
        config: ProcessPoolConfig,
        log_handle: ExecutorLogHandle,
    ) -> Result<Self, InternalError> {
        let num_executors = config.num_executors.get();
        let this = Self {
            config,
            next_executor_id: AtomicU64::new(0),
            log_handle,
            execution_permits: Semaphore::new(num_executors),
            idle_executors: Mutex::new(Vec::new()),
        };
        for _ in 0..num_executors {
            let handle = this.spawn_executor().inspect_err(|err| {
                tracing::error!(err = ? err, "Failed to spawn executor process on construction.");
            })?;
            this.lock_idle_executors().push(handle);
        }
        Ok(this)
    }

    /// # Returns
    ///
    /// The number of tasks the pool can execute concurrently.
    pub const fn get_num_executors(&self) -> NonZeroUsize {
        self.config.num_executors
    }

    /// Runs one task on an idle pooled executor.
    ///
    /// Callers queue while every executor is busy.
    ///
    /// # Returns
    ///
    /// Exactly one [`Outcome`] variant describing the dispatch result on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::lease`]'s errors.
    /// * [`ExecutorLease::send`]'s errors.
    /// * [`ExecutorLease::receive`]'s errors.
    pub async fn execute(
        &self,
        request: ExecuteRequest,
        hard_timeout: Duration,
    ) -> Result<Outcome, InternalError> {
        let mut executor = self.lease().await?;
        executor.send(request).await?;
        executor.receive(hard_timeout).await
    }

    /// Waits for an idle pooled executor.
    ///
    /// # Returns
    ///
    /// The executor, which goes back to the pool once dropped.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::NotRunning`] if the pool has no executor left for the admitted call —
    ///   meaning a prior respawn failed and the pool is unrecoverable. The pool should be
    ///   discarded.
    ///
    /// # Panics
    ///
    /// Panics if the semaphore that admits the callers is closed, which never happens.
    pub async fn lease(&self) -> Result<ExecutorLease<'_>, InternalError> {
        let permit = self
            .execution_permits
            .acquire()
            .await
            .expect("the execution semaphore should never be closed");
        let handle = self
            .lock_idle_executors()
            .pop()
            .ok_or(InternalError::NotRunning)?;
        Ok(ExecutorLease {
            pool: self,
            handle: Some(handle),
            sent_requests: VecDeque::new(),
            _permit: permit,
        })
    }

    /// Spawns the executor binary, allocates the next monotonic executor-id, starts the detached
    /// forwarder draining the child's stderr into the pool's log sink, and wraps the child's
    /// stdin/stdout in length-delimited codec frames.
    ///
    /// `RUST_LOG`, if set, is forwarded to the spawned task executor to make the child process' log
    /// level match the current execution manager.
    ///
    /// # Returns
    ///
    /// A fully wired [`ExecutorHandle`] on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`std::io::Error`] returned from [`std::io::Error::other`](std::io::Error#method.other),
    ///   converted into [`InternalError::ExecutorCreationFailure`], if the piped stdin, stdout, or
    ///   stderr handles cannot be claimed after spawn.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Command::spawn`]'s errors.
    fn spawn_executor(&self) -> Result<ExecutorHandle, InternalError> {
        let executor_id = self.next_executor_id.fetch_add(1, Ordering::Relaxed);

        let mut command = Command::new(&self.config.executor_binary_path);
        command
            .env("SPIDER_TDL_PACKAGE_DIR", &self.config.package_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        if let Ok(rust_log) = std::env::var("RUST_LOG") {
            command.env("RUST_LOG", rust_log);
        }

        for key in &self.config.inherited_env {
            match std::env::var(key) {
                Ok(value) => {
                    command.env(key, value);
                }
                Err(e) => {
                    tracing::warn!(
                        executor_id,
                        env_key = % key,
                        err = % e,
                        "Configured env key could not be read from the execution manager's \
                         environment; skipping."
                    );
                }
            }
        }

        let mut child = command.spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| std::io::Error::other("executor stdin not piped"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| std::io::Error::other("executor stdout not piped"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| std::io::Error::other("executor stderr not piped"))?;
        tokio::spawn(forward_executor_logs(
            executor_id,
            stderr,
            self.log_handle.clone(),
            self.config.max_log_line_bytes,
        ));
        tracing::info!(executor_id, "Executor spawned.");
        Ok(ExecutorHandle {
            executor_id,
            child,
            requests: FramedWrite::new(stdin, LengthDelimitedCodec::new()),
            responses: FramedRead::new(
                stdout,
                LengthDelimitedCodec::builder()
                    .max_frame_length(MAX_FRAME_SIZE)
                    .new_codec(),
            ),
            has_failed_request: false,
        })
    }

    /// # Returns
    ///
    /// A guard over the executors that are not running a task.
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    fn lock_idle_executors(&self) -> MutexGuard<'_, Vec<ExecutorHandle>> {
        self.idle_executors
            .lock()
            .expect("idle executors lock should not be poisoned")
    }
}

/// An executor of a [`ProcessPool`] that runs the requests of one caller, in the order in which they
/// are sent.
///
/// # Type Parameters
///
/// * `'pool_lifetime` - The lifetime of the pool.
pub struct ExecutorLease<'pool_lifetime> {
    pool: &'pool_lifetime ProcessPool,

    /// [`None`] only after a failed respawn.
    handle: Option<ExecutorHandle>,

    /// The requests without a received response.
    sent_requests: VecDeque<SentRequest>,
    _permit: SemaphorePermit<'pool_lifetime>,
}

impl ExecutorLease<'_> {
    /// Sends a request to the executor, which runs it after all requests that were sent before.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::NotRunning`] if a respawn of the executor has failed.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`build_request`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if [`bincode::serialize`] fails to encode the request — the protocol types are
    /// `derive(Serialize)` and serialize trivially, so an encoding failure indicates programmer
    /// error rather than a runtime condition.
    pub async fn send(&mut self, request: ExecuteRequest) -> Result<(), InternalError> {
        let handle = self.handle.as_mut().ok_or(InternalError::NotRunning)?;
        let (job_id, task_id) = (request.job_id, request.task_id);
        let task_instance_id = request.ctx.task_instance_id;
        let frame = bincode::serialize(&build_request(request)?)
            .expect("bincode encode Request")
            .into();
        let sent_request = SentRequest {
            job_id,
            task_id,
            task_instance_id,
            frame,
        };
        handle
            .send(&sent_request, !self.sent_requests.is_empty())
            .await;
        self.sent_requests.push_back(sent_request);
        Ok(())
    }

    /// Waits for the response to the oldest request without one, and races it against a deadline.
    /// On timeout, crash, or an invalid response, the process is killed and respawned before the
    /// call returns, and the new process gets the requests that were sent after this one; the other
    /// executors are not affected.
    ///
    /// # Returns
    ///
    /// Exactly one [`Outcome`] variant describing the dispatch result on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::NotRunning`] if a respawn of the executor has failed.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ProcessPool::spawn_executor`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if every request that was sent already has a response.
    pub async fn receive(&mut self, hard_timeout: Duration) -> Result<Outcome, InternalError> {
        let handle = self.handle.as_mut().ok_or(InternalError::NotRunning)?;
        let request = self
            .sent_requests
            .front()
            .expect("a request should be sent before its response is awaited");
        tracing::info!(
            job_id = ? request.job_id,
            task_id = ? request.task_id,
            task_instance_id = ? request.task_instance_id,
            executor_id = handle.executor_id,
            "Task executor acquired for execution."
        );
        let outcome = handle.receive(hard_timeout).await;
        self.sent_requests.pop_front();

        if matches!(
            outcome,
            Outcome::Timeout { .. }
                | Outcome::ExecutorCrash { .. }
                | Outcome::InvalidResponse { .. }
        ) {
            // Dropping the handle will automatically kill the child process.
            drop(self.handle.take());
            let mut handle = self.pool.spawn_executor().inspect_err(|err| {
                tracing::error!(
                    err = ? err,
                    "Failed to respawn the executor process after an unsuccessful response."
                );
            })?;
            tracing::info!(
                executor_id = handle.executor_id,
                "Executor respawned successfully."
            );
            for (index, request) in self.sent_requests.iter().enumerate() {
                handle.send(request, index > 0).await;
            }
            self.handle = Some(handle);
        }
        Ok(outcome)
    }
}

impl Drop for ExecutorLease<'_> {
    fn drop(&mut self) {
        // An executor that still runs a request is killed when its handle is dropped.
        if let Some(handle) = self.handle.take()
            && self.sent_requests.is_empty()
        {
            self.pool.lock_idle_executors().push(handle);
        }
    }
}

/// A request that an executor got, as it would be sent again to the executor's successor.
struct SentRequest {
    job_id: JobId,
    task_id: TaskId,
    task_instance_id: TaskInstanceId,
    frame: Bytes,
}

/// One running executor subprocess plus framed handles to its stdin / stdout.
struct ExecutorHandle {
    executor_id: u64,
    child: Child,
    requests: FramedWrite<ChildStdin, LengthDelimitedCodec>,
    responses: FramedRead<ChildStdout, LengthDelimitedCodec>,
    has_failed_request: bool,
}

impl ExecutorHandle {
    /// Sends `request`.
    ///
    /// If the executor `is_busy`, it may not read the request before its next response is read, so
    /// the rest of the request is written by [`Self::receive`].
    async fn send(&mut self, request: &SentRequest, is_busy: bool) {
        let frame = request.frame.clone();
        let result = if is_busy {
            self.requests.feed(frame).await
        } else {
            self.requests.send(frame).await
        };
        if let Err(err) = result {
            tracing::warn!(
                executor_id = self.executor_id,
                err = ? err,
                "Failed to send request to executor."
            );
            self.has_failed_request = true;
        }
    }

    /// Awaits exactly one reply, racing it against `hard_timeout` and against stdout EOF (process
    /// death).
    ///
    /// # Returns
    ///
    /// Exactly one [`Outcome`] variant:
    ///
    /// * [`Outcome::Success`] or [`Outcome::InTaskFailure`] from a well-formed reply.
    /// * [`Outcome::Timeout`] if `hard_timeout` fires.
    /// * [`Outcome::InvalidResponse`] on malformed or oversized responses.
    /// * [`Outcome::ExecutorCrash`] on other write/read failures.
    async fn receive(&mut self, hard_timeout: Duration) -> Outcome {
        if self.has_failed_request {
            return Outcome::ExecutorCrash {
                exit_status: self.poll_exit_code(),
            };
        }

        tokio::select! {
            biased;
            frame = self.next_response() => match frame {
                Some(Ok(bytes)) => Outcome::decode_response(&bytes),
                Some(Err(err)) => {
                    tracing::error!(
                        executor_id = self.executor_id,
                        err = ? err,
                        "Failed to receive executor's response."
                    );
                    if err.kind() == std::io::ErrorKind::InvalidData {
                        Outcome::InvalidResponse { message: err.to_string() }
                    } else {
                        Outcome::ExecutorCrash { exit_status: self.poll_exit_code() }
                    }
                }
                None => Outcome::ExecutorCrash { exit_status: self.poll_exit_code() },
            },
            () = tokio::time::sleep(hard_timeout) => {
                tracing::warn!(executor_id = self.executor_id, "Executor time out triggered.");
                Outcome::Timeout { hard_timeout }
            }
        }
    }

    /// Waits for the next response, and writes what the executor hasn't read of its requests
    /// meanwhile.
    ///
    /// # Returns
    ///
    /// The next item of the stream of responses.
    async fn next_response(&mut self) -> Option<std::io::Result<BytesMut>> {
        std::future::poll_fn(|context| {
            // A broken stdin belongs to a process that is ending, which closes stdout too.
            let _ = Sink::<Bytes>::poll_flush(Pin::new(&mut self.requests), context);
            Pin::new(&mut self.responses).poll_next(context)
        })
        .await
    }

    /// Non-blocking peek at the child's exit status.
    ///
    /// # Returns
    ///
    /// `Some(code)` if the child has already exited with a code; `None` if it is still running, was
    /// terminated by a signal, or `try_wait` itself errored.
    fn poll_exit_code(&mut self) -> Option<i32> {
        self.child
            .try_wait()
            .ok()
            .flatten()
            .and_then(|status| status.code())
    }
}

/// Builds the wire [`Request::Execute`] from caller inputs.
///
/// # Returns
///
/// A populated [`Request::Execute`] with `raw_ctx` set to the msgpack-encoded [`TaskContext`] on
/// success. For a commit task the serialized payload is routed into the [`TaskContext`]'s
/// task-graph outputs and `raw_inputs` is left empty; for any other task it is set as `raw_inputs`.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`TaskContext::new`]'s errors.
/// * [`TaskContext::with_num_aggregators`]'s errors.
/// * [`rmp_serde::to_vec`]'s errors.
fn build_request(request: ExecuteRequest) -> Result<Request, InternalError> {
    let ExecuteRequest {
        job_id,
        task_id,
        resource_group_id,
        ctx,
    } = request;
    let ExecutionContext {
        task_instance_id,
        tdl_context,
        timeout_policy: _,
        serialized_task_io,
        num_aggregators,
    } = ctx;
    // Commit and cleanup tasks take no value-params, but the executor still unframes `raw_inputs`
    // as a wire-format stream. Therefore, it must be a valid empty frame (a zero-count header), not
    // an empty byte buffer.
    let no_inputs = || spider_core::types::io::TaskInputsSerializer::new().release();
    let (raw_inputs, serialized_task_graph_outputs) = match task_id {
        TaskId::Index(_) => (serialized_task_io, None),
        TaskId::Commit => (no_inputs(), Some(serialized_task_io)),
        TaskId::Cleanup => (no_inputs(), None),
    };
    let ctx = TaskContext::new(
        job_id,
        task_id,
        task_instance_id,
        resource_group_id,
        serialized_task_graph_outputs,
    )?
    .with_num_aggregators(num_aggregators)?;
    let raw_ctx = rmp_serde::to_vec(&ctx)?;
    Ok(Request::Execute {
        tdl_context,
        raw_ctx,
        raw_inputs,
    })
}

/// Forwards every line read from one executor's stderr into `log_handle`.
///
/// Designed to run as a detached background task spawned by [`ProcessPool::spawn_executor`], which
/// keeps `kill_on_drop` set on the child: dropping the executor handle kills the child, closing the
/// pipe and ending this task.
///
/// # Type Parameters
///
/// * `ReaderType` - The executor's stderr stream.
async fn forward_executor_logs<ReaderType: AsyncRead + Unpin>(
    executor_id: u64,
    reader: ReaderType,
    log_handle: ExecutorLogHandle,
    max_line_bytes: NonZeroUsize,
) {
    let mut lines = FramedRead::new(
        reader,
        LinesCodec::new_with_max_length(max_line_bytes.get()),
    );

    // `FramedRead` yields one `None` after a decoding error before it resumes reading. Without this
    // flag, an oversized line would be indistinguishable from end-of-stream.
    let mut resuming_after_oversized_line = false;
    loop {
        match lines.next().await {
            Some(Ok(line)) => {
                log_handle.write_line(line).await;
            }
            Some(Err(LinesCodecError::MaxLineLengthExceeded)) => {
                tracing::warn!(
                    executor_id,
                    max_line_bytes = max_line_bytes.get(),
                    "Executor log line exceeded the maximum length. Dropping it."
                );
                resuming_after_oversized_line = true;
            }
            Some(Err(LinesCodecError::Io(e))) => {
                tracing::warn!(
                    executor_id,
                    err = % e,
                    "Failed to read the executor's log stream. Stopping the forwarder."
                );
                break;
            }
            None => {
                if resuming_after_oversized_line {
                    resuming_after_oversized_line = false;
                    continue;
                }
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use spider_core::job::submission::CompressedJobSubmission;
    use spider_core::task::TdlContext;
    use spider_core::task::TimeoutPolicy;
    use spider_core::types::io::SerializedTaskOutputs;
    use spider_core::types::io::TaskOutput;
    use spider_utils::shutdown::ShutdownHandle;

    use super::*;
    use crate::executor_log_collection;

    /// Buffer capacity of the in-memory stream standing in for the log actor's output.
    const DUPLEX_BUF_CAP: usize = 64;

    /// Runs [`forward_executor_logs`] to completion over `input`, with a real log actor behind an
    /// in-memory stream, and collects everything the actor wrote out.
    ///
    /// # Returns
    ///
    /// The forwarded lines, in the order the actor wrote them.
    ///
    /// # Panics
    ///
    /// Panics if `max_line_bytes` is zero, or if the log actor or the collector does not finish
    /// within one second.
    async fn forward_and_collect(input: &[u8], max_line_bytes: usize) -> Vec<String> {
        let (writer, reader) = tokio::io::duplex(DUPLEX_BUF_CAP);
        let collector = executor_log_collection::spawn_line_collector(reader);
        let (log_handle, log_join) = executor_log_collection::spawn(writer, ShutdownHandle::new());

        // `forward_executor_logs` owns `log_handle`, so returning here drops the last sender and
        // lets the actor drain and exit.
        forward_executor_logs(
            0,
            input,
            log_handle,
            NonZeroUsize::new(max_line_bytes).expect("max line bytes must be non-zero"),
        )
        .await;

        tokio::time::timeout(Duration::from_secs(1), log_join)
            .await
            .expect("log actor did not exit within 1s")
            .expect("log actor panicked");
        tokio::time::timeout(Duration::from_secs(1), collector)
            .await
            .expect("collector did not exit within 1s")
            .expect("collector panicked")
    }

    /// Builds an [`ExecutionContext`] with dummy TDL and timeout metadata wrapping the given task
    /// IO buffer.
    ///
    /// # Returns
    ///
    /// The constructed [`ExecutionContext`].
    fn make_execution_context(serialized_task_io: Vec<u8>) -> ExecutionContext {
        ExecutionContext {
            task_instance_id: 1,
            tdl_context: TdlContext {
                package: "test-package".to_owned(),
                task_func: "test-task".to_owned(),
            },
            timeout_policy: TimeoutPolicy {
                soft_timeout_ms: 1_000,
                hard_timeout_ms: 2_000,
            },
            serialized_task_io,
            num_aggregators: 0,
        }
    }

    #[test]
    fn decode_response_preserves_payloads_and_elapsed_time() -> anyhow::Result<()> {
        let outputs = vec![0, 255, 128, 7];
        let children = vec![
            ChildJobSubmission {
                job: CompressedJobSubmission {
                    compressed_serialized_task_graph: vec![0, 255, 10],
                    compressed_serialized_job_inputs: vec![128, 3],
                },
                is_continuation: false,
            },
            ChildJobSubmission {
                job: CompressedJobSubmission {
                    compressed_serialized_task_graph: vec![4, 0],
                    compressed_serialized_job_inputs: vec![255, 5, 6],
                },
                is_continuation: true,
            },
        ];
        for (children, aggregator_updates, aggregator_maps) in [
            (Vec::new(), Vec::new(), Vec::new()),
            (children, vec![0x90, 0, 255], vec![1, 0, 254]),
        ] {
            let response = Response::Result {
                outcome: ExecutorOutcome::Success {
                    outputs: outputs.clone(),
                    children: children.clone(),
                    aggregator_updates: aggregator_updates.clone(),
                    aggregator_maps: aggregator_maps.clone(),
                },
                elapsed_us: 91,
            };
            let Outcome::Success {
                outputs: actual_outputs,
                children: actual_children,
                aggregator_updates: actual_aggregator_updates,
                aggregator_maps: actual_aggregator_maps,
                elapsed_us,
            } = Outcome::decode_response(&bincode::serialize(&response)?)
            else {
                panic!("valid success response must decode as success");
            };
            assert_eq!(actual_outputs, outputs);
            assert_eq!(actual_children, children);
            assert_eq!(actual_aggregator_updates, aggregator_updates);
            assert_eq!(actual_aggregator_maps, aggregator_maps);
            assert_eq!(elapsed_us, 91);
        }
        Ok(())
    }

    #[test]
    fn decode_response_preserves_task_failures() -> anyhow::Result<()> {
        let error = vec![0, 128, 255];
        let response = Response::Result {
            outcome: ExecutorOutcome::Failure {
                error: error.clone(),
            },
            elapsed_us: 73,
        };
        let Outcome::InTaskFailure {
            error: actual_error,
            elapsed_us,
        } = Outcome::decode_response(&bincode::serialize(&response)?)
        else {
            panic!("failure response must decode as an in-task failure");
        };
        assert_eq!(actual_error, error);
        assert_eq!(elapsed_us, 73);
        Ok(())
    }

    #[test]
    fn decode_response_rejects_malformed_truncated_and_trailing_bytes() -> anyhow::Result<()> {
        let response = Response::Result {
            outcome: ExecutorOutcome::Success {
                outputs: vec![1, 2, 3],
                children: Vec::new(),
                aggregator_updates: vec![4, 5],
                aggregator_maps: vec![6, 7],
            },
            elapsed_us: 5,
        };
        let bytes = bincode::serialize(&response)?;
        for truncated_len in 0..bytes.len() {
            assert!(matches!(
                Outcome::decode_response(&bytes[..truncated_len]),
                Outcome::InvalidResponse { .. }
            ));
        }
        let mut trailing = bytes;
        trailing.push(0);
        for malformed in [trailing, vec![255; 32]] {
            assert!(matches!(
                Outcome::decode_response(&malformed),
                Outcome::InvalidResponse { .. }
            ));
        }
        Ok(())
    }

    #[test]
    fn build_request_routes_commit_outputs_into_context() -> anyhow::Result<()> {
        let outputs: Vec<TaskOutput> = vec![vec![1, 2, 3], vec![4, 5, 6]];
        let serialized = SerializedTaskOutputs::serialize_with_size_hint(&outputs)?.to_raw();
        let request = ExecuteRequest {
            job_id: JobId::random(),
            task_id: TaskId::Commit,
            resource_group_id: ResourceGroupId::random(),
            ctx: make_execution_context(serialized),
        };

        let Request::Execute {
            raw_ctx,
            raw_inputs,
            ..
        } = build_request(request)?
        else {
            panic!("build_request must produce a Request::Execute");
        };

        assert_eq!(
            raw_inputs,
            spider_core::types::io::TaskInputsSerializer::new().release()
        );
        let ctx: TaskContext = rmp_serde::from_slice(&raw_ctx)?;
        let serialized_outputs = ctx
            .serialized_task_graph_outputs()
            .expect("commit task context must carry task-graph outputs");
        assert_eq!(
            SerializedTaskOutputs::deserialize_from_raw(serialized_outputs)?,
            outputs
        );
        Ok(())
    }

    #[test]
    fn build_request_routes_empty_commit_outputs() -> anyhow::Result<()> {
        let outputs: Vec<TaskOutput> = Vec::new();
        let serialized = SerializedTaskOutputs::serialize_with_size_hint(&outputs)?.to_raw();
        let request = ExecuteRequest {
            job_id: JobId::random(),
            task_id: TaskId::Commit,
            resource_group_id: ResourceGroupId::random(),
            ctx: make_execution_context(serialized),
        };

        let Request::Execute {
            raw_ctx,
            raw_inputs,
            ..
        } = build_request(request)?
        else {
            panic!("build_request must produce a Request::Execute");
        };

        assert_eq!(
            raw_inputs,
            spider_core::types::io::TaskInputsSerializer::new().release()
        );
        let ctx: TaskContext = rmp_serde::from_slice(&raw_ctx)?;
        let serialized_outputs = ctx
            .serialized_task_graph_outputs()
            .expect("commit task context must carry task-graph outputs");
        assert_eq!(
            SerializedTaskOutputs::deserialize_from_raw(serialized_outputs)?,
            outputs
        );
        Ok(())
    }

    #[test]
    fn build_request_routes_the_number_of_aggregators_into_context() -> anyhow::Result<()> {
        let create_request = |task_id: TaskId| ExecuteRequest {
            job_id: JobId::random(),
            task_id,
            resource_group_id: ResourceGroupId::random(),
            ctx: ExecutionContext {
                num_aggregators: 5,
                ..make_execution_context(Vec::new())
            },
        };
        let Request::Execute { raw_ctx, .. } = build_request(create_request(TaskId::Index(0)))?
        else {
            panic!("build_request must produce a Request::Execute");
        };
        let ctx: TaskContext = rmp_serde::from_slice(&raw_ctx)?;
        assert_eq!(ctx.num_aggregators(), 5);
        assert!(build_request(create_request(TaskId::Cleanup)).is_err());
        Ok(())
    }

    #[test]
    fn build_request_gives_cleanup_tasks_an_empty_frame() -> anyhow::Result<()> {
        let request = ExecuteRequest {
            job_id: JobId::random(),
            task_id: TaskId::Cleanup,
            resource_group_id: ResourceGroupId::random(),
            ctx: make_execution_context(Vec::new()),
        };
        let Request::Execute { raw_inputs, .. } = build_request(request)? else {
            panic!("build_request must produce a Request::Execute");
        };
        assert_eq!(
            raw_inputs,
            spider_core::types::io::TaskInputsSerializer::new().release()
        );
        Ok(())
    }

    #[test]
    fn build_request_routes_regular_task_inputs() -> anyhow::Result<()> {
        let request = ExecuteRequest {
            job_id: JobId::random(),
            task_id: TaskId::Index(0),
            resource_group_id: ResourceGroupId::random(),
            ctx: make_execution_context(vec![10, 20, 30]),
        };

        let Request::Execute {
            raw_ctx,
            raw_inputs,
            ..
        } = build_request(request)?
        else {
            panic!("build_request must produce a Request::Execute");
        };

        assert_eq!(raw_inputs, vec![10, 20, 30]);
        let ctx: TaskContext = rmp_serde::from_slice(&raw_ctx)?;
        assert!(ctx.serialized_task_graph_outputs().is_none());
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn executor_ids_stay_unique_across_respawns() -> anyhow::Result<()> {
        const NUM_EXECUTORS: usize = 3;

        let (log_handle, _log_join) =
            executor_log_collection::spawn(tokio::io::sink(), ShutdownHandle::new());
        // `cat` echoes each request, which is not a valid response, so every execution replaces its
        // executor.
        let pool = ProcessPool::new(
            ProcessPoolConfig {
                num_executors: NonZeroUsize::new(NUM_EXECUTORS).expect("non-zero executor count"),
                executor_binary_path: PathBuf::from("/bin/cat"),
                package_dir: PathBuf::new(),
                max_log_line_bytes: NonZeroUsize::MIN,
                inherited_env: Vec::new(),
            },
            log_handle,
        )?;
        let executor_ids = || -> HashSet<u64> {
            pool.lock_idle_executors()
                .iter()
                .map(|e| e.executor_id)
                .collect()
        };

        let initial_ids = executor_ids();
        assert_eq!(initial_ids.len(), NUM_EXECUTORS);
        let executions = (0..NUM_EXECUTORS).map(|_| {
            let request = ExecuteRequest {
                job_id: JobId::random(),
                task_id: TaskId::Index(0),
                resource_group_id: ResourceGroupId::random(),
                ctx: make_execution_context(Vec::new()),
            };
            pool.execute(request, Duration::from_secs(5))
        });
        for outcome in futures_util::future::try_join_all(executions).await? {
            assert!(
                matches!(outcome, Outcome::InvalidResponse { .. }),
                "got {outcome:?}"
            );
        }
        let replacement_ids = executor_ids();
        assert_eq!(replacement_ids.len(), NUM_EXECUTORS);
        assert!(replacement_ids.is_disjoint(&initial_ids));
        Ok(())
    }

    #[tokio::test]
    async fn forward_executor_logs_preserves_line_order() {
        let forwarded = forward_and_collect(b"first\nsecond\nthird\n", 1_024).await;
        assert_eq!(forwarded, vec!["first", "second", "third"]);
    }

    #[tokio::test]
    async fn forward_executor_logs_recovers_after_an_oversized_line() {
        let forwarded = forward_and_collect(b"short\nfar-too-long-to-capture\nnext\n", 8).await;
        assert_eq!(forwarded, vec!["short", "next"]);
    }
}
