//! How client job requests treat jobs whose creation is in flight, on `MariaDB`.

use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Instant;

use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_storage::db::DbError;
use spider_storage::state::JobCreationConfig;
use spider_storage::state::StorageServerError;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use tokio::task::JoinHandle;

use crate::runtime_infra::HOOK_TIMEOUT;
use crate::runtime_infra::JobShape;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestRuntimeConfig;
use crate::runtime_infra::TestService;
use crate::runtime_infra::join;
use crate::runtime_infra::reached;
use crate::task_graph_builder::compress_job_inputs;
use crate::task_graph_builder::compress_task_graph;

/// A client job request of the storage service.
#[derive(Clone, Copy, Debug)]
enum ClientRpc {
    StartJob,
    CancelJob,
    GetJobState,
    GetJobOutputs,
    GetJobError,
}

impl ClientRpc {
    const ALL: [Self; 5] = [
        Self::StartJob,
        Self::CancelJob,
        Self::GetJobState,
        Self::GetJobOutputs,
        Self::GetJobError,
    ];

    /// Sends the request about `job_id` to `service`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TestService::start_job`]'s errors.
    /// * [`TestService::cancel_job`]'s errors.
    /// * [`TestService::get_job_state`]'s errors.
    /// * [`TestService::get_job_outputs`]'s errors.
    /// * [`TestService::get_job_error`]'s errors.
    ///
    /// ## Forwarded from values
    ///
    /// * The request's errors, which are those of the request's call above.
    ///
    /// # Panics
    ///
    /// Panics if the request is not answered within [`HOOK_TIMEOUT`].
    async fn call(self, service: &TestService, job_id: JobId) -> Result<(), StorageServerError> {
        let answer = async {
            match self {
                Self::StartJob => service.start_job(job_id).await,
                Self::CancelJob => service.cancel_job(job_id).await.map(drop),
                Self::GetJobState => service.get_job_state(job_id).await.map(drop),
                Self::GetJobOutputs => service.get_job_outputs(job_id).await.map(drop),
                Self::GetJobError => service.get_job_error(job_id).await.map(drop),
            }
        };
        // yscope-linter: allow(errors-doc-opaque): the request's own result, documented under
        // `Forwarded from values`
        tokio::time::timeout(HOOK_TIMEOUT, answer)
            .await
            .expect("the request should be answered in time")
    }
}

/// One client job request that a guesser sent, and how it was answered.
struct Observation {
    rpc: ClientRpc,
    job_id: JobId,
    sent_at: Instant,
    answered_at: Instant,
    result: Result<(), StorageServerError>,
}

impl Observation {
    /// # Returns
    ///
    /// Whether the request was answered as if its job did not exist.
    const fn is_absent(&self) -> bool {
        matches!(
            self.result,
            Err(StorageServerError::JobNotFound(_)
                | StorageServerError::Db(DbError::JobNotFound(_)))
        )
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_registered_job_is_absent_to_client_rpcs_until_its_registration_returns() {
    let env = TestEnv::start().await;
    let pause = env.pause(HookPoint::RegisterJobAfterInsert, HookFilter::default());

    let registration = register_in_background(&env.service, &env);
    reached(&pause, 1).await;
    let job_id = pause
        .last_context()
        .and_then(|context| context.job_ids.first().copied())
        .expect("the hook should be about the registered job");
    assert_eq!(
        env.row_state(job_id).await,
        JobState::Ready,
        "the job's row should be committed"
    );
    for rpc in ClientRpc::ALL {
        let result = rpc.call(&env.service, job_id).await;
        assert!(
            matches!(result, Err(StorageServerError::JobNotFound(id)) if id == job_id),
            "{rpc:?} of a registered job before its registration returns gave {result:?}"
        );
    }
    assert!(!env.is_fatal());

    pause.release();
    let registered_job_id = join(registration)
        .await
        .expect("the registration should succeed");
    assert_eq!(registered_job_id, job_id);
    env.assert_job_state(job_id, JobState::Ready).await;
    env.service
        .start_job(job_id)
        .await
        .expect("the registered job should start");
    env.assert_job_state(job_id, JobState::Running).await;
    env.audit().await;
    env.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn client_rpcs_racing_registrations_never_hide_a_shown_job_nor_fail_fatally() {
    const NUM_JOBS: u64 = 40;
    const NUM_REGISTRARS: u64 = 2;
    const NUM_GUESSERS: usize = 4;

    for early_publication in [false, true] {
        let env = TestEnv::start_with_config(TestRuntimeConfig {
            job_creation: JobCreationConfig { early_publication },
            max_db_connections: Some(2),
            ..TestRuntimeConfig::default()
        })
        .await;
        let first_job_id = join(register_in_background(&env.service, &env))
            .await
            .expect("the first registration should succeed");
        let guessed_job_ids: Vec<JobId> = (1..=NUM_JOBS)
            .map(|offset| JobId::from(first_job_id.get() + offset))
            .collect();

        let is_done = Arc::new(AtomicBool::new(false));
        let guessers: Vec<_> = (0..NUM_GUESSERS)
            .map(|first_rpc| {
                tokio::spawn(guess(
                    env.service.clone(),
                    guessed_job_ids.clone(),
                    Arc::clone(&is_done),
                    first_rpc,
                ))
            })
            .collect();
        let registrars: Vec<_> = (0..NUM_REGISTRARS)
            .map(|_| {
                let service = env.service.clone();
                let resource_group_id = env.resource_group_id;
                tokio::spawn(async move {
                    let mut job_ids = Vec::new();
                    for _ in 0..NUM_JOBS / NUM_REGISTRARS {
                        let (compressed_graph, compressed_inputs) = compressed_one_task_job();
                        job_ids.push(
                            service
                                .register_job(
                                    resource_group_id,
                                    compressed_graph,
                                    compressed_inputs,
                                )
                                .await,
                        );
                    }
                    job_ids
                })
            })
            .collect();
        let mut registered_job_ids = HashSet::new();
        for registrar in registrars {
            for job_id in join(registrar).await {
                registered_job_ids.insert(job_id.expect("a registration should succeed"));
            }
        }
        is_done.store(true, Ordering::Release);
        let mut observations = Vec::new();
        for guesser in guessers {
            observations.extend(join(guesser).await);
        }
        let violations = find_violations(&observations);

        assert_eq!(
            registered_job_ids,
            guessed_job_ids.iter().copied().collect::<HashSet<_>>(),
            "early publication {early_publication}: the registered jobs should take the next IDs"
        );
        assert_eq!(
            violations,
            Vec::<String>::new(),
            "early publication {early_publication}"
        );
        env.audit().await;
        env.finish().await;
    }
}

/// Registers a one-task job in `env`'s resource group through `service`, in a spawned task.
///
/// # Returns
///
/// The handle of the registration's task, which yields the registration's result.
fn register_in_background(
    service: &TestService,
    env: &TestEnv,
) -> JoinHandle<Result<JobId, StorageServerError>> {
    let (compressed_graph, compressed_inputs) = compressed_one_task_job();
    let service = service.clone();
    let resource_group_id = env.resource_group_id;
    tokio::spawn(async move {
        service
            .register_job(resource_group_id, compressed_graph, compressed_inputs)
            .await
    })
}

/// # Returns
///
/// A tuple containing:
///
/// * The compressed task graph of a one-task job.
/// * The compressed inputs of the job.
///
/// # Panics
///
/// Panics if the job's submission fails to compress.
fn compressed_one_task_job() -> (Vec<u8>, Vec<u8>) {
    let (graph, inputs) = JobShape::ONE_TASK.build();
    (
        compress_task_graph(&graph).expect("task graph compression should succeed"),
        compress_job_inputs(&inputs).expect("input compression should succeed"),
    )
}

/// Sends client job requests about each job of `job_ids`, in passes over `job_ids` that rotate
/// through [`ClientRpc::ALL`] starting at `first_rpc`, until a pass ends after `is_done` is set.
///
/// # Returns
///
/// The requests sent, with their answers, in the order they were sent.
async fn guess(
    service: TestService,
    job_ids: Vec<JobId>,
    is_done: Arc<AtomicBool>,
    first_rpc: usize,
) -> Vec<Observation> {
    let mut observations = Vec::new();
    let mut rpc_index = first_rpc;
    loop {
        let is_last_pass = is_done.load(Ordering::Acquire);
        for &job_id in &job_ids {
            let rpc = ClientRpc::ALL[rpc_index % ClientRpc::ALL.len()];
            rpc_index += 1;
            let sent_at = Instant::now();
            let result = rpc.call(&service, job_id).await;
            observations.push(Observation {
                rpc,
                job_id,
                sent_at,
                answered_at: Instant::now(),
                result,
            });
        }
        if is_last_pass {
            return observations;
        }
    }
}

/// Finds the answers in `observations`, the requests of all guessers, that broke a rule:
///
/// * A fatal or stopping error.
/// * A job answered as absent to a request sent after an earlier request, of any guesser, was
///   answered showing the job.
///
/// # Returns
///
/// A description of each answer that broke a rule.
fn find_violations(observations: &[Observation]) -> Vec<String> {
    let mut first_shown_at: HashMap<JobId, Instant> = HashMap::new();
    for observation in observations
        .iter()
        .filter(|observation| !observation.is_absent())
    {
        first_shown_at
            .entry(observation.job_id)
            .and_modify(|shown_at| *shown_at = (*shown_at).min(observation.answered_at))
            .or_insert(observation.answered_at);
    }
    let mut violations = Vec::new();
    for observation in observations {
        let Observation {
            rpc,
            job_id,
            sent_at,
            result,
            ..
        } = observation;
        if matches!(result, Err(error) if error.is_fatal())
            || matches!(result, Err(StorageServerError::Stopping(_)))
        {
            violations.push(format!("{rpc:?} of {job_id} gave {result:?}"));
        }
        if observation.is_absent()
            && first_shown_at
                .get(job_id)
                .is_some_and(|shown_at| shown_at < sent_at)
        {
            violations.push(format!("{rpc:?} hid {job_id} after it was shown"));
        }
    }
    violations
}
