//! Clients, a scheduler and execution managers that talk to the storage service over gRPC and make
//! every kind of trouble.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use spider_core::task::MapResult;
use spider_core::task::PairOrder;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskId;
use spider_core::types::io::SerializedTaskOutputs;
use spider_core::types::io::TaskInputsSerializer;
use spider_core::types::io::TaskOutputsSerializer;
use spider_proto_rust::common;
use spider_proto_rust::storage;
use spider_proto_rust::storage::ExecutionManagerLivenessServiceClient;
use spider_proto_rust::storage::InboundQueueServiceClient;
use spider_proto_rust::storage::JobOrchestrationServiceClient;
use spider_proto_rust::storage::ResourceGroupManagementServiceClient;
use spider_proto_rust::storage::TaskInstanceManagementServiceClient;
use tokio::sync::watch;
use tokio::task::JoinSet;
use tonic::Code;
use tonic::Status;
use tonic::transport::Channel;
use tonic::transport::Endpoint;

use crate::service::HOST;
use crate::world::Ending;
use crate::world::Job;
use crate::world::JobSpec;
use crate::world::Pairs;
use crate::world::Random;
use crate::world::Shape;
use crate::world::World;
use crate::world::difference;
use crate::world::first_pairs;
use crate::world::mix;

/// How often things go wrong, in percent.
#[derive(Clone, Copy, Default)]
pub struct Trouble {
    pub fails: u64,
    pub second: u64,
    pub repeated: u64,
    pub dies: u64,
    pub slow_ms: u64,
}

pub const ALL: Trouble = Trouble {
    fails: 8,
    second: 15,
    repeated: 15,
    dies: 2,
    slow_ms: 4,
};

/// The way to the service that runs now.
#[derive(Clone)]
pub struct Link {
    pub port: u16,
    pub channel: Channel,
}

impl Link {
    pub fn new(port: u16) -> Self {
        let endpoint = Endpoint::from_shared(format!("http://{HOST}:{port}")).unwrap();
        Self {
            port,
            channel: endpoint.connect_lazy(),
        }
    }
}

#[derive(Clone, Copy)]
struct Task {
    session_id: u64,
    job_id: u64,
    task_id: TaskId,
}

/// What became of a report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Answer {
    Accepted,

    /// The task, the job or the session doesn't need the report any more.
    Stale,
    Refused,
}

pub struct Driver {
    pub world: Arc<World>,
    pub links: watch::Receiver<Option<Link>>,
    pub trouble: Trouble,

    /// Whether the service may answer with internal errors, since its database fails.
    pub is_lenient: bool,

    /// Whether clients submit and start a job in one call, instead of two.
    pub submits_at_once: bool,
    pub num_workers: u64,
    pub seed: u64,
}

/// An execution manager. It is alive as long as this value.
struct Manager {
    id: u64,
    is_dead: Arc<AtomicBool>,
    heartbeats: tokio::task::JoinHandle<()>,
}

impl Drop for Manager {
    fn drop(&mut self) {
        self.heartbeats.abort();
    }
}

fn is_lost(status: &Status) -> bool {
    matches!(
        status.code(),
        Code::Unavailable | Code::Unknown | Code::Cancelled | Code::DeadlineExceeded
    )
}

impl Driver {
    /// Runs until it is aborted.
    ///
    /// Without workers, others have to poll for the tasks.
    pub async fn run(self, with_clients: bool) {
        let driver = Arc::new(self);
        let (sender, tasks) = async_channel::unbounded();
        let mut set = JoinSet::new();
        for kind in 0..if driver.num_workers > 0 { 3 } else { 0 } {
            set.spawn(driver.clone().poll(kind, sender.clone()));
        }
        for number in 0..driver.num_workers {
            let random = Random(mix(driver.seed ^ number << 40));
            set.spawn(driver.clone().work(tasks.clone(), sender.clone(), random));
        }
        if with_clients {
            for (index, job) in driver.world.jobs.iter().enumerate() {
                if job.parent.is_none() {
                    set.spawn(driver.clone().submit(index));
                }
            }
        }
        while let Some(result) = set.join_next().await {
            if let Err(error) = result {
                driver.world.violated(format!("a part of the driver failed: {error}"));
            }
        }
    }

    async fn link(&self) -> Link {
        let mut links = self.links.clone();
        let link = links.wait_for(Option::is_some).await;
        match link.map(|link| link.clone()) {
            Ok(Some(link)) => link,
            _ => std::future::pending().await,
        }
    }

    /// Records an answer that the service must not give.
    fn unexpected(&self, what: &str, status: &Status) {
        if !self.is_lenient || status.code() != Code::Internal {
            self.world.violated(format!("{what}: {:?} {}", status.code(), status.message()));
        }
    }

    async fn submit(self: Arc<Self>, index: usize) {
        let job = &self.world.jobs[index];
        let (graph, inputs) = job.spec.submission(index);
        let mut token = self.submits_at_once.then(SubmissionToken::generate);
        let id = loop {
            let link = self.link().await;
            match register_job(&link, graph.clone(), inputs.clone(), token.as_mut()).await {
                Ok(id) => break id,
                Err(status) if is_lost(&status) => {}
                Err(status) => self.unexpected("registration", &status),
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        job.id.set(id).unwrap();
        let request = storage::JobIdRequest { job_id: id };
        while !self.submits_at_once {
            let link = self.link().await;
            match JobOrchestrationServiceClient::new(link.channel).start_job(request).await {
                // It was started before if the answer was lost.
                Ok(_) => break,
                Err(status) if status.code() == Code::FailedPrecondition => break,
                Err(status) if is_lost(&status) => {}
                Err(status) => self.unexpected("start", &status),
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        self.world.moved();
        let Ending::Cancel(after) = job.spec.ending else {
            return;
        };
        tokio::time::sleep(after).await;
        job.is_cancel_requested.store(true, SeqCst);
        while job.end.get().is_none() {
            let link = self.link().await;
            match JobOrchestrationServiceClient::new(link.channel).cancel_job(request).await {
                Ok(_) => break,
                Err(status) if status.code() == Code::FailedPrecondition => break,
                Err(status) if is_lost(&status) => {}
                Err(status) => self.unexpected("cancel", &status),
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    async fn poll(self: Arc<Self>, kind: u8, tasks: async_channel::Sender<Task>) {
        loop {
            let link = self.link().await;
            let mut client = InboundQueueServiceClient::new(link.channel);
            let request = storage::PollReadyTasksRequest {
                max_items: 64,
                wait_ms: 50,
            };
            let result = match kind {
                0 => client.poll_ready_tasks(request).await,
                1 => client.poll_ready_commit_tasks(request).await,
                _ => client.poll_ready_cleanup_tasks(request).await,
            };
            let ready = match result {
                Ok(response) => response.into_inner().tasks.unwrap(),
                Err(status) => {
                    if !is_lost(&status) {
                        self.unexpected("poll", &status);
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    continue;
                }
            };
            for task in ready.tasks {
                let _ = tasks
                    .send(Task {
                        session_id: ready.session_id,
                        job_id: task.job_id,
                        task_id: TaskId::try_from(task.task_id.unwrap()).unwrap(),
                    })
                    .await;
            }
        }
    }

    async fn manager(&self) -> Manager {
        let id = loop {
            let link = self.link().await;
            let request = storage::RegisterExecutionManagerRequest {
                ip_address: HOST.to_owned(),
                resource_group_credentials: None,
            };
            let mut client = ExecutionManagerLivenessServiceClient::new(link.channel);
            match client.register_execution_manager(request).await {
                Ok(response) => {
                    break response.into_inner().registration.unwrap().execution_manager_id;
                }
                Err(status) if is_lost(&status) => {}
                Err(status) => self.unexpected("registration of an execution manager", &status),
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        let is_dead = Arc::new(AtomicBool::new(false));
        let heartbeats = tokio::spawn({
            let (links, is_dead) = (self.links.clone(), is_dead.clone());
            async move {
                loop {
                    let link = links.borrow().clone();
                    if let Some(link) = link {
                        let request = storage::ExecutionManagerIdRequest {
                            execution_manager_id: id,
                        };
                        let mut client = ExecutionManagerLivenessServiceClient::new(link.channel);
                        let result = client.update_execution_manager_heartbeat(request).await;
                        if result.is_err_and(|status| status.code() == Code::FailedPrecondition) {
                            is_dead.store(true, SeqCst);
                            return;
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            }
        });
        Manager {
            id,
            is_dead,
            heartbeats,
        }
    }

    async fn work(
        self: Arc<Self>,
        tasks: async_channel::Receiver<Task>,
        again: async_channel::Sender<Task>,
        mut random: Random,
    ) {
        let mut manager = self.manager().await;
        while let Ok(task) = tasks.recv().await {
            if manager.is_dead.load(SeqCst) {
                manager = self.manager().await;
            }
            let trouble = self.trouble;
            if trouble.slow_ms > 0 {
                let slow = random.below(1000 * trouble.slow_ms);
                tokio::time::sleep(Duration::from_micros(slow)).await;
            }
            let link = self.link().await;
            let (instance_id, index) = match self.create_instance(&link, task, manager.id).await {
                Ok(Some(instance)) => instance,
                Ok(None) => continue,
                Err(()) => {
                    // The instance may exist, and nobody would report it.
                    manager = self.manager().await;
                    let _ = again.send(task).await;
                    continue;
                }
            };
            let job = &self.world.jobs[index];
            let task_index = match task.task_id {
                TaskId::Index(task_index) => task_index,
                TaskId::Commit | TaskId::Cleanup => {
                    let report =
                        success(task, instance_id, manager.id, Vec::new(), Vec::new(), Vec::new());
                    self.report(report).await;
                    continue;
                }
            };
            if job.spec.ending == Ending::Failure(task_index) || random.chance(trouble.fails) {
                self.fail(task, instance_id, manager.id).await;
                continue;
            }
            if random.chance(trouble.dies) {
                manager = self.manager().await;
                continue;
            }
            let outputs =
                TaskOutputsSerializer::from_tuple(&(JobSpec::output(index, task_index),)).unwrap();
            let maps = job.spec.frame(task_index);
            let children: Vec<_> = job
                .spec
                .children
                .iter()
                .zip(&job.children)
                .filter(|((index, _), _)| *index == task_index)
                .map(|((_, child), child_index)| {
                    let (graph, inputs) = child.submission(*child_index);
                    storage::ChildJobSubmission {
                        compressed_serialized_task_graph: graph,
                        compressed_serialized_task_graph_input: inputs,
                        is_continuation: child.is_continuation,
                    }
                })
                .collect();
            let report = |instance_id| {
                let (outputs, maps, children) = (outputs.clone(), maps.clone(), children.clone());
                success(task, instance_id, manager.id, outputs, maps, children)
            };
            let is_accepted = |answer| {
                if answer == Answer::Accepted {
                    self.world.accept(task.session_id, task.job_id, task_index as u64);
                }
                answer == Answer::Accepted
            };
            if random.chance(trouble.second) {
                if let Ok(Some((second, _))) = self.create_instance(&link, task, manager.id).await {
                    let (first, second) = tokio::join!(
                        self.report(report(instance_id)),
                        self.report(report(second))
                    );
                    is_accepted(first);
                    is_accepted(second);
                    continue;
                }
            }
            let answer = self.report(report(instance_id)).await;
            if job.spec.ending == Ending::Refusal {
                // The answer doesn't tell that the report was refused, but the job fails.
                self.world.moved();
                continue;
            }
            if answer == Answer::Refused {
                self.world.violated(format!("a report of job {} was refused", task.job_id));
            }
            if is_accepted(answer) && random.chance(trouble.repeated) {
                is_accepted(self.report(report(instance_id)).await);
            }
        }
    }

    /// # Returns
    ///
    /// The new instance and the place of its job in the world, or `None` if the task needs none, on
    /// success.
    async fn create_instance(
        &self,
        link: &Link,
        task: Task,
        manager_id: u64,
    ) -> Result<Option<(u64, usize)>, ()> {
        let request = storage::RegisterTaskInstanceRequest {
            job_id: task.job_id,
            task_id: Some(common::TaskId::from(task.task_id)),
            execution_manager_id: manager_id,
            session_id: task.session_id,
        };
        let mut client = TaskInstanceManagementServiceClient::new(link.channel.clone());
        match client.register_task_instance(request).await {
            Ok(response) => {
                self.world.moved();
                let context = response.into_inner().execution_context.unwrap();
                let index = context.tdl_context.and_then(|tdl| World::index_of(&tdl.package));
                let index = index.expect("a job of the world should run");
                if matches!(task.task_id, TaskId::Index(_))
                    && let Some(expected) = self.world.stage_result(index)
                {
                    let inputs: Result<StageInputs, _> =
                        TaskInputsSerializer::deserialize(&context.serialized_task_io);
                    match inputs {
                        Ok(inputs) if inputs.stage_result == expected => {
                            self.world.num_stage_results.fetch_add(1, SeqCst);
                        }
                        inputs => self.world.violated(format!(
                            "a task of job {} reads {inputs:?} instead of {expected:?}",
                            task.job_id
                        )),
                    }
                }
                Ok(Some((context.task_instance_id, index)))
            }
            Err(status) if [Code::NotFound, Code::FailedPrecondition].contains(&status.code()) => {
                Ok(None)
            }
            Err(status) => {
                if !is_lost(&status) {
                    self.unexpected("instance", &status);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
                Err(())
            }
        }
    }

    /// Sends a report until it gets a definite answer, also to the next lives of the service.
    async fn report(&self, report: storage::ReportTaskSuccessRequest) -> Answer {
        loop {
            let link = self.link().await;
            let mut client = TaskInstanceManagementServiceClient::new(link.channel);
            match client.report_task_success(report.clone()).await {
                Ok(_) => return Answer::Accepted,
                Err(status) if [Code::NotFound, Code::FailedPrecondition].contains(&status.code()) => {
                    return Answer::Stale;
                }
                Err(status) if status.code() == Code::InvalidArgument => {
                    self.world.num_refused.fetch_add(1, SeqCst);
                    return Answer::Refused;
                }
                Err(status) if status.code() == Code::ResourceExhausted => {
                    self.world.num_busy.fetch_add(1, SeqCst);
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                Err(status) => {
                    if !is_lost(&status) {
                        self.unexpected("report", &status);
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
        }
    }

    async fn fail(&self, task: Task, task_instance_id: u64, execution_manager_id: u64) {
        let request = storage::ReportTaskFailureRequest {
            job_id: task.job_id,
            task_id: Some(common::TaskId::from(task.task_id)),
            task_instance_id,
            execution_manager_id,
            session_id: task.session_id,
            error_message: "intentional failure".to_owned(),
        };
        loop {
            let link = self.link().await;
            let mut client = TaskInstanceManagementServiceClient::new(link.channel);
            match client.report_task_failure(request.clone()).await {
                Ok(_) => break,
                Err(status) if [Code::NotFound, Code::FailedPrecondition].contains(&status.code()) => {
                    break;
                }
                Err(status) if is_lost(&status) => {}
                Err(status) => self.unexpected("failure", &status),
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        self.world.moved();
    }
}

/// The inputs of a task that reads the stage result.
#[derive(Debug, serde::Deserialize)]
struct StageInputs {
    #[allow(dead_code)]
    value: [u8; 4],
    stage_result: Vec<Vec<Vec<u8>>>,
}

fn success(
    task: Task,
    task_instance_id: u64,
    execution_manager_id: u64,
    serialized_outputs: Vec<u8>,
    serialized_aggregator_maps: Vec<u8>,
    children: Vec<storage::ChildJobSubmission>,
) -> storage::ReportTaskSuccessRequest {
    storage::ReportTaskSuccessRequest {
        job_id: task.job_id,
        task_id: Some(common::TaskId::from(task.task_id)),
        task_instance_id,
        execution_manager_id,
        session_id: task.session_id,
        serialized_outputs,
        children,
        serialized_aggregator_updates: Vec::new(),
        serialized_aggregator_maps,
    }
}

/// Registers a job, and also starts it if there is a `token`.
pub async fn register_job(
    link: &Link,
    graph: Vec<u8>,
    inputs: Vec<u8>,
    token: Option<&mut SubmissionToken>,
) -> Result<u64, Status> {
    let credentials = storage::ExternalResourceGroupCredentials {
        external_resource_group_id: "crash".to_owned(),
        password: b"crash".to_vec(),
    };
    let resource_group_id = ResourceGroupManagementServiceClient::new(link.channel.clone())
        .add_or_verify_resource_group(storage::AddResourceGroupRequest {
            credentials: Some(credentials),
        })
        .await?
        .into_inner()
        .resource_group_id;
    if let Some(token) = token {
        let first_attempt = token.is_fresh();
        *token = token.repeated();
        let request = storage::SubmitJobRequest {
            resource_group_id,
            compressed_serialized_task_graph: graph,
            compressed_serialized_task_graph_input: inputs,
            submission_token: token.as_bytes().to_vec(),
            first_attempt,
        };
        let response = JobOrchestrationServiceClient::new(link.channel.clone())
            .submit_job(request)
            .await?;
        return Ok(response.into_inner().job_id);
    }
    let request = storage::RegisterJobRequest {
        resource_group_id,
        compressed_serialized_task_graph: graph,
        compressed_serialized_task_graph_input: inputs,
    };
    let response = JobOrchestrationServiceClient::new(link.channel.clone())
        .register_job(request)
        .await?;
    Ok(response.into_inner().job_id)
}

/// Reads all pairs of a map page by page, as clients do.
pub async fn read_map(link: &Link, job_id: u64, aggregator_id: u32) -> Result<Pairs, Status> {
    let mut client = JobOrchestrationServiceClient::new(link.channel.clone());
    let mut pairs = Pairs::new();
    let mut after_key = None;
    loop {
        let request = storage::JobAggregatorMapRequest {
            job_id,
            aggregator_id,
            order: storage::AggregatorPairOrder::Key as i32,
            limit: None,
            after_key,
            with_num_keys: false,
        };
        let page = client.get_job_aggregator_map(request).await?.into_inner();
        pairs.extend(page.pairs.into_iter().map(|pair| (pair.key, pair.value)));
        after_key = page.next_after_key;
        if after_key.is_none() {
            return Ok(pairs);
        }
    }
}

/// Reads what a map left behind for `result`: the number of its keys, or its first pairs.
async fn read_outcome(
    link: &Link,
    job_id: u64,
    aggregator_id: u32,
    result: MapResult,
) -> Result<(Option<u64>, Vec<(Vec<u8>, i64)>), Status> {
    let (order, limit) = match result {
        MapResult::Top { n, by: PairOrder::ValueDescending } => {
            (storage::AggregatorPairOrder::ValueDesc, n.get())
        }
        MapResult::Top { n, .. } => (storage::AggregatorPairOrder::Key, n.get()),
        _ => (storage::AggregatorPairOrder::Key, 0),
    };
    let request = storage::JobAggregatorMapRequest {
        job_id,
        aggregator_id,
        order: order as i32,
        limit: Some(limit),
        after_key: None,
        with_num_keys: result == MapResult::KeyCount,
    };
    let page = JobOrchestrationServiceClient::new(link.channel.clone())
        .get_job_aggregator_map(request)
        .await?
        .into_inner();
    let pairs = page.pairs.into_iter().map(|pair| (pair.key, pair.value)).collect();
    Ok((page.num_keys, pairs))
}

/// Reads the results of all root jobs as clients do, which are those of their last continuations.
pub async fn check_results(link: &Link, world: &World) -> Result<(), String> {
    let mut client = JobOrchestrationServiceClient::new(link.channel.clone());
    for (index, job) in world.jobs.iter().enumerate() {
        let Some(job_id) = job.id.get().copied().filter(|_| job.parent.is_none()) else {
            continue;
        };
        let request = storage::WaitJobRequest {
            job_id,
            wait_ms: 1000,
        };
        let waited = client.wait_job(request).await.map_err(|status| status.to_string())?;
        let waited = waited.into_inner().serialized_outputs;
        let read = client.get_job_outputs(storage::JobIdRequest { job_id }).await;
        if job.end.get().is_none_or(|end| end != "Succeeded") {
            if waited.is_some()
                || read.as_ref().err().map(Status::code) != Some(Code::FailedPrecondition)
            {
                return Err(format!("job {job_id} has a result: {:?}", job.end.get()));
            }
            continue;
        }
        let read = read.map_err(|status| status.to_string())?.into_inner().serialized_outputs;
        if waited.as_ref() != Some(&read) {
            return Err(format!("the results of job {job_id} differ between the calls"));
        }
        let result_index = world.result_job(index);
        let spec = &world.jobs[result_index].spec;
        let expected: Vec<_> = (0..spec.num_tasks)
            .filter(|_| !matches!(spec.shapes.first(), Some(Shape::Generated(..))))
            .map(|task_index| {
                rmp_serde::to_vec(&JobSpec::output(result_index, task_index)).unwrap()
            })
            .collect();
        if SerializedTaskOutputs::deserialize_from_raw(&read).map_err(|error| error.to_string())?
            != expected
        {
            return Err(format!("job {job_id} has a wrong result, not that of job {result_index}"));
        }
    }
    Ok(())
}

/// Reads the maps of all jobs as clients do. Only jobs that succeeded give an answer, and if their
/// tree ended badly, only for what they left behind instead of all pairs.
pub async fn check_answers(link: &Link, world: &World) -> Result<(), String> {
    for (index, job) in world.jobs.iter().enumerate() {
        let Some(id) = job.id.get().copied() else {
            continue;
        };
        let has_succeeded = |job: &Job| job.end.get().is_some_and(|end| end == "Succeeded");
        for (position, truth) in job.truth.iter().enumerate() {
            let result = job.spec.results[position];
            let aggregator_id = job.spec.aggregator(position);
            let (answer, is_expected) = match result {
                MapResult::AllPairs => (
                    read_map(link, id, aggregator_id)
                        .await
                        .map(|pairs| difference(truth, &pairs)),
                    has_succeeded(job) && has_succeeded(world.root(index)),
                ),
                MapResult::KeyCount => (
                    read_outcome(link, id, aggregator_id, result).await.map(|answer| {
                        (answer != (Some(truth.len() as u64), Vec::new()))
                            .then(|| format!("{:?} instead of {} keys", answer.0, truth.len()))
                    }),
                    has_succeeded(job),
                ),
                MapResult::Top { n, by } => (
                    read_outcome(link, id, aggregator_id, result).await.map(|(_, pairs)| {
                        (pairs != first_pairs(truth, n.get() as usize, by))
                            .then(|| format!("{} other pairs", pairs.len()))
                    }),
                    has_succeeded(job),
                ),
            };
            match answer {
                Ok(None) if is_expected || has_succeeded(job) && truth.is_empty() => {}
                Ok(Some(difference)) if is_expected => {
                    return Err(format!("answer for job {id}, map {position}: {difference}"));
                }
                Err(status) if !is_expected && status.code() == Code::FailedPrecondition => {}
                answer => {
                    return Err(format!(
                        "answer for job {id}, map {position}, {:?}: {answer:?}",
                        job.end.get()
                    ));
                }
            }
        }
    }
    Ok(())
}
