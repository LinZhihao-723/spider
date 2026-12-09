//! The shared end-to-end test driver that submits jobs to a live Spider deployment and drives them
//! to a terminal state.
//!
//! The driver is a lazily initialized process-wide singleton. It reads its Spider endpoint,
//! concurrency and submission mode from environment variables and serializes access to the
//! underlying client so that shared scenarios run concurrently up to a configured limit while
//! exclusive scenarios run in isolation.

use std::num::NonZeroUsize;
use std::time::Duration;

use anyhow::Context;
use spider_client::SpiderClient;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::SubmissionToken;
use tokio::sync::OnceCell;
use tokio::sync::RwLock;
use tokio::sync::Semaphore;
use tonic::transport::Endpoint;

use crate::types::JobSubmission;
use crate::types::TerminationResult;

/// A process-wide harness for running end-to-end Spider job scenarios.
pub struct SpiderTestDriver {
    client: RwLock<SpiderClient>,
    concurrency_limiter: Semaphore,
    submit_in_one_rpc: bool,
}

impl SpiderTestDriver {
    /// Runs a job scenario concurrently with other shared scenarios, up to the configured
    /// concurrency limit.
    ///
    /// # Type Parameters
    ///
    /// * `OutcomeAssertionType` - The callback for asserting the terminal outcome of the job.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::instance`]'s errors.
    /// * [`Semaphore::acquire`]'s errors, if the concurrency limiter has been closed.
    /// * [`run_scenario`]'s errors, which include `outcome_assertion`'s errors.
    pub async fn run<OutcomeAssertionType>(
        job_submission: JobSubmission,
        timeout: Duration,
        outcome_assertion: OutcomeAssertionType,
    ) -> anyhow::Result<()>
    where
        OutcomeAssertionType: AsyncFnOnce(JobId, TerminationResult) -> anyhow::Result<()>, {
        let driver = Self::instance().await?;
        let client_guard = driver.client.read().await;
        let _permit = driver
            .concurrency_limiter
            .acquire()
            .await
            .context("concurrency limiter closed")?;
        let client = client_guard.clone();
        let result = run_scenario(
            client,
            driver.submit_in_one_rpc,
            job_submission,
            timeout,
            async |_job_id: JobId| -> anyhow::Result<()> { Ok(()) },
            outcome_assertion,
        )
        .await;
        drop(client_guard);
        result
    }

    /// Runs a job scenario in exclusive isolation.
    ///
    /// # Type Parameters
    ///
    /// * `FailureInjectionType` - A background task for injecting a failure into the running job.
    /// * `OutcomeAssertionType` - The callback for asserting the terminal outcome of the job.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::instance`]'s errors.
    /// * [`run_scenario`]'s errors, which include `failure_injection`'s and `outcome_assertion`'s
    ///   errors.
    pub async fn run_exclusive<FailureInjectionType, OutcomeAssertionType>(
        job_submission: JobSubmission,
        timeout: Duration,
        failure_injection: FailureInjectionType,
        outcome_assertion: OutcomeAssertionType,
    ) -> anyhow::Result<()>
    where
        FailureInjectionType: AsyncFnOnce(JobId) -> anyhow::Result<()>,
        OutcomeAssertionType: AsyncFnOnce(JobId, TerminationResult) -> anyhow::Result<()>, {
        let driver = Self::instance().await?;
        let client_guard = driver.client.write().await;
        let client = client_guard.clone();
        let result = run_scenario(
            client,
            driver.submit_in_one_rpc,
            job_submission,
            timeout,
            failure_injection,
            outcome_assertion,
        )
        .await;
        drop(client_guard);
        result
    }

    /// Returns the process-wide driver instance, initializing it on first access.
    ///
    /// # Returns
    ///
    /// A reference to the process-wide driver instance on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`OnceCell::get_or_try_init`]'s errors, which are [`Self::init`]'s errors on first access.
    async fn instance() -> anyhow::Result<&'static Self> {
        static INSTANCE: OnceCell<SpiderTestDriver> = OnceCell::const_new();
        INSTANCE.get_or_try_init(Self::init).await
    }

    /// Initializes the driver with the configured Spider endpoint.
    ///
    /// # Returns
    ///
    /// A newly initialized driver on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`std::env::var`]'s errors, if the endpoint environment variable is unset or isn't valid
    ///   Unicode.
    /// * [`Endpoint::from_shared`]'s errors, if the endpoint value isn't a valid URI.
    /// * [`read_concurrency`]'s errors.
    /// * [`read_submit_in_one_rpc`]'s errors.
    /// * [`spider_client::SpiderClientBuilder::connect`]'s errors.
    async fn init() -> anyhow::Result<Self> {
        const ENDPOINT_ENV_VAR: &str = "SPIDER_ENDPOINT";
        let endpoint_string = std::env::var(ENDPOINT_ENV_VAR)
            .with_context(|| format!("{ENDPOINT_ENV_VAR} is not set"))?;
        let endpoint = Endpoint::from_shared(endpoint_string).context("invalid spider endpoint")?;
        let concurrency = read_concurrency()?;
        let submit_in_one_rpc = read_submit_in_one_rpc()?;
        let client = SpiderClient::builder(endpoint)
            .pool_size(concurrency)
            .connect()
            .await?;
        Ok(Self {
            client: RwLock::new(client),
            concurrency_limiter: Semaphore::new(concurrency.get()),
            submit_in_one_rpc,
        })
    }
}

/// Runs a single job scenario: submits and starts the job, drives it to a terminal state while
/// concurrently running the failure injection, and forwards the outcome to the assertion.
///
/// # Type Parameters
///
/// * `FailureInjectionType` - A background task for injecting a failure into the running job.
/// * `OutcomeAssertionType` - The callback for asserting the terminal outcome of the job.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`anyhow::Error`] if the job does not reach a terminal state within `timeout`.
///
/// ## Forwarded from calls
///
/// * [`submit_and_start_job`]'s errors.
/// * `failure_injection`'s errors.
/// * [`poll_until_terminal`]'s errors.
/// * `outcome_assertion`'s errors.
async fn run_scenario<FailureInjectionType, OutcomeAssertionType>(
    client: SpiderClient,
    submit_in_one_rpc: bool,
    job_submission: JobSubmission,
    timeout: Duration,
    failure_injection: FailureInjectionType,
    outcome_assertion: OutcomeAssertionType,
) -> anyhow::Result<()>
where
    FailureInjectionType: AsyncFnOnce(JobId) -> anyhow::Result<()>,
    OutcomeAssertionType: AsyncFnOnce(JobId, TerminationResult) -> anyhow::Result<()>, {
    let job_id = submit_and_start_job(&client, submit_in_one_rpc, job_submission).await?;
    let result = match tokio::time::timeout(timeout, async {
        let ((), termination) = tokio::try_join!(
            failure_injection(job_id),
            poll_until_terminal(&client, job_id),
        )?;
        anyhow::Result::<TerminationResult>::Ok(termination)
    })
    .await
    {
        Ok(termination) => termination?,
        Err(_elapsed) => anyhow::bail!("job did not reach a terminal state within {timeout:?}"),
    };
    outcome_assertion(job_id, result).await
}

/// Resolves the job's resource group, then submits and starts the described job, in one RPC if
/// `submit_in_one_rpc` is set, or in two otherwise.
///
/// # Returns
///
/// The id of the submitted job on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`SpiderClient::add_or_verify_resource_group`]'s errors.
/// * [`SpiderClient::submit_job`]'s errors, if `submit_in_one_rpc` is not set.
/// * [`SpiderClient::start_job`]'s errors, if `submit_in_one_rpc` is not set.
/// * [`SpiderClient::submit_and_start_job`]'s errors, if `submit_in_one_rpc` is set.
async fn submit_and_start_job(
    client: &SpiderClient,
    submit_in_one_rpc: bool,
    job_submission: JobSubmission,
) -> anyhow::Result<JobId> {
    let JobSubmission {
        task_graph,
        task_graph_input,
        resource_group_credentials,
    } = job_submission;
    let resource_group_id = client
        .add_or_verify_resource_group(resource_group_credentials)
        .await?;
    if submit_in_one_rpc {
        let submitted = client
            .submit_and_start_job(
                resource_group_id,
                &task_graph,
                &task_graph_input,
                SubmissionToken::generate(),
            )
            .await?;
        Ok(submitted.job_id)
    } else {
        let job_id = client
            .submit_job(resource_group_id, &task_graph, &task_graph_input)
            .await?;
        client.start_job(job_id).await?;
        Ok(job_id)
    }
}

/// Polls the job's state until it reaches a terminal state.
///
/// # Returns
///
/// The terminal outcome of the job on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`SpiderClient::get_job_state`]'s errors.
/// * [`SpiderClient::get_job_outputs`]'s errors.
/// * [`SpiderClient::get_job_error`]'s errors.
async fn poll_until_terminal(
    client: &SpiderClient,
    job_id: JobId,
) -> anyhow::Result<TerminationResult> {
    const POLL_INTERVAL: Duration = Duration::from_millis(10);

    loop {
        match client.get_job_state(job_id).await? {
            JobState::Succeeded => {
                let outputs = client.get_job_outputs(job_id).await?;
                return Ok(TerminationResult::Success(outputs));
            }
            JobState::Failed => {
                let error_message = client.get_job_error(job_id).await?;
                return Ok(TerminationResult::Failure(error_message));
            }
            JobState::Cancelled => return Ok(TerminationResult::Cancelled),
            _ => tokio::time::sleep(POLL_INTERVAL).await,
        }
    }
}

/// Reads the configured shared-scenario concurrency from the environment, falling back to a default
/// value when unset.
///
/// # Returns
///
/// The configured concurrency on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`std::env::var`]'s errors, except [`std::env::VarError::NotPresent`], which it handles by
///   falling back to the default value.
/// * [`str::parse`]'s errors, if the concurrency value is invalid.
///
/// # Panics
///
/// Panics if the default value is zero. This shouldn't be reachable at runtime: the default number
/// is a non-zero compile-time constant.
fn read_concurrency() -> anyhow::Result<NonZeroUsize> {
    const CONCURRENCY_ENV_VAR: &str = "SPIDER_CONCURRENCY";
    const DEFAULT_CONCURRENCY: usize = 8;

    match std::env::var(CONCURRENCY_ENV_VAR) {
        Ok(value) => value.parse::<NonZeroUsize>().with_context(|| {
            format!("{CONCURRENCY_ENV_VAR} must be a positive integer, got {value:?}")
        }),
        Err(std::env::VarError::NotPresent) => {
            Ok(NonZeroUsize::new(DEFAULT_CONCURRENCY).expect("default concurrency is non-zero"))
        }
        Err(error) => {
            Err(error).with_context(|| format!("{CONCURRENCY_ENV_VAR} is not valid unicode"))
        }
    }
}

/// Reads whether jobs are submitted in one RPC from the environment.
///
/// # Returns
///
/// `true` if `SPIDER_SUBMIT_AND_START` is `1` or `true`, and `false` if it is unset, `0` or
/// `false`, on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`anyhow::Error`] if the variable has any other value.
///
/// ## Forwarded from calls
///
/// * [`std::env::var`]'s errors, except [`std::env::VarError::NotPresent`], which it handles by
///   falling back to `false`.
fn read_submit_in_one_rpc() -> anyhow::Result<bool> {
    const SUBMIT_IN_ONE_RPC_ENV_VAR: &str = "SPIDER_SUBMIT_AND_START";

    match std::env::var(SUBMIT_IN_ONE_RPC_ENV_VAR) {
        Ok(value) => match value.as_str() {
            "1" | "true" => Ok(true),
            "0" | "false" => Ok(false),
            _ => anyhow::bail!(
                "{SUBMIT_IN_ONE_RPC_ENV_VAR} must be 0, 1, false or true, got {value:?}"
            ),
        },
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(error) => {
            Err(error).with_context(|| format!("{SUBMIT_IN_ONE_RPC_ENV_VAR} is not valid unicode"))
        }
    }
}
