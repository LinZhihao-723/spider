//! Jobs whose tasks always add the same maps, and what must be left of them in the end.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;
use std::num::NonZeroU64;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorOperation;
use spider_core::task::AggregatorValueType;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::ExecutionPolicy;
use spider_core::task::MAX_CONTROL_TIMEOUT_MS;
use spider_core::task::MapResult;
use spider_core::task::PairOrder;
use spider_core::task::TaskClass;
use spider_core::task::TaskDescriptor;
use spider_core::task::TaskGraph;
use spider_core::task::TdlContext;
use spider_core::task::TimeoutPolicy;
use spider_core::task::TerminationTaskDescriptor;
use spider_core::task::ValueTypeDescriptor;
use spider_core::task::aggregator_map::FrameBuilder;
use spider_core::task::aggregator_map::shorten;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_map_aggregator::result::pairs_from_bytes;
use sqlx::MySqlConnection;
use sqlx::MySqlPool;
use sqlx::Row;

pub type Pairs = HashMap<Vec<u8>, i64>;

#[derive(Clone, Copy)]
pub struct Random(pub u64);

pub fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.0)
    }

    pub fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    pub fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

/// What the tasks of a job add to one of its maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// The same few keys.
    Same,

    /// Many keys that come back, and some new ones.
    Returning,

    /// New keys only, up to this number.
    New(u64),

    /// Long keys that differ at their ends, some of them shortened.
    Long,

    /// The empty key, keys with any byte, and values of both signs and zero.
    Odd,

    /// A map without pairs, or no map.
    Empty,

    /// Keys of 100 bytes in a report of exactly this number of bytes. A half of them comes back in
    /// the next task.
    Frame(usize),

    /// What the task `add_generated_map` adds in a real task executor: this number of keys of this
    /// size, half of which come back in the next task.
    Generated(usize, usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ending {
    Success,

    /// The job is cancelled after this time.
    Cancel(Duration),

    /// This task always fails.
    Failure(usize),

    /// The reports are refused.
    Refusal,

    /// What a map leaves behind is too large for the database.
    TooLarge,
}

#[derive(Clone, Debug)]
pub struct JobSpec {
    pub seed: u64,
    pub num_tasks: usize,
    pub shapes: Vec<Shape>,

    /// What the job leaves behind for each of its maps.
    pub results: Vec<MapResult>,
    pub ending: Ending,
    pub with_commit: bool,
    pub with_cleanup: bool,

    /// The number of aggregators of its ancestors.
    pub num_inherited: u32,

    /// What its tasks add to maps of its ancestors, in ascending order of the aggregators' IDs.
    pub inherited: Vec<(u32, Shape)>,

    /// Its children, each with the task that creates it, in ascending order of the tasks.
    pub children: Vec<(usize, JobSpec)>,

    /// Whether it is the continuation of its parent.
    pub is_continuation: bool,

    /// Whether its tasks read the stage result, which only a continuation can.
    pub reads_stage_result: bool,
}

const SHAPES: [Shape; 8] = [
    Shape::Same,
    Shape::Same,
    Shape::Returning,
    Shape::Returning,
    Shape::New(2000),
    Shape::Long,
    Shape::Odd,
    Shape::Empty,
];

pub fn random_shape(random: &mut Random) -> Shape {
    SHAPES[random.below(SHAPES.len() as u64) as usize]
}

pub fn random_outcome(random: &mut Random) -> MapResult {
    if random.chance(40) {
        return MapResult::KeyCount;
    }
    MapResult::Top {
        n: NonZeroU64::new([1, 3, 50, 1024][random.below(4) as usize]).unwrap(),
        by: [PairOrder::KeyAscending, PairOrder::ValueDescending][random.below(2) as usize],
    }
}

impl JobSpec {
    pub fn random(seed: u64) -> Self {
        let mut random = Random(mix(seed));
        let num_tasks = 1 + random.below(12) as usize;
        let shapes: Vec<_> = (0..=random.below(3)).map(|_| random_shape(&mut random)).collect();
        let mut job = Self {
            seed,
            num_tasks,
            results: vec![MapResult::AllPairs; shapes.len()],
            shapes,
            ending: match random.below(10) {
                0 | 1 => Ending::Cancel(Duration::from_millis(random.below(400))),
                2 => Ending::Failure(random.below(num_tasks as u64) as usize),
                _ => Ending::Success,
            },
            with_commit: random.chance(25),
            with_cleanup: random.chance(25),
            num_inherited: 0,
            inherited: Vec::new(),
            children: Vec::new(),
            is_continuation: false,
            reads_stage_result: false,
        };
        for result in &mut job.results {
            if random.chance(50) {
                *result = random_outcome(&mut random);
            }
        }
        if random.chance(30) {
            job.add_children(&mut random, true);
        }
        job
    }

    /// Adds children and their children, which add to the maps of all their ancestors. Some trees
    /// fail in one of the children.
    pub fn add_children(&mut self, random: &mut Random, may_fail: bool) {
        self.add_descendants(random, &[], 2);
        if may_fail && self.ending == Ending::Success && random.chance(20) {
            let index = random.below(self.children.len() as u64) as usize;
            let child = &mut self.children[index].1;
            child.ending = Ending::Failure(random.below(child.num_tasks as u64) as usize);
        }
    }

    fn add_descendants(&mut self, random: &mut Random, ancestors_maps: &[u32], num_levels: u32) {
        let own = (0..self.shapes.len()).map(|position| self.aggregator(position));
        let visible: Vec<u32> = ancestors_maps.iter().copied().chain(own).collect();
        let num_inherited = self.num_inherited + 1 + self.shapes.len() as u32;
        let mut tasks: Vec<_> = (0..1 + random.below(4))
            .map(|_| random.below(self.num_tasks as u64) as usize)
            .collect();
        tasks.sort_unstable();
        for task_index in tasks {
            let num_shapes = random.below(3) as usize;
            let mut child = Self::of(random.next(), 1 + random.below(5) as usize, &[]);
            child.shapes = (0..num_shapes).map(|_| random_shape(random)).collect();
            child.results = (0..num_shapes)
                .map(|_| if random.chance(50) { MapResult::AllPairs } else { random_outcome(random) })
                .collect();
            child.with_commit = random.chance(20);
            child.with_cleanup = random.chance(20);
            child.num_inherited = num_inherited;
            for aggregator in &visible {
                if random.chance(70) {
                    child.inherited.push((*aggregator, random_shape(random)));
                }
            }
            if num_levels > 1 && random.chance(25) {
                child.add_descendants(random, &visible, num_levels - 1);
            }
            self.children.push((task_index, child));
        }
    }

    pub fn of(seed: u64, num_tasks: usize, shapes: &[Shape]) -> Self {
        Self {
            seed,
            num_tasks,
            shapes: shapes.to_vec(),
            results: vec![MapResult::AllPairs; shapes.len()],
            ending: Ending::Success,
            with_commit: false,
            with_cleanup: false,
            num_inherited: 0,
            inherited: Vec::new(),
            children: Vec::new(),
            is_continuation: false,
            reads_stage_result: false,
        }
    }

    pub fn with_results(mut self, mut result: impl FnMut() -> MapResult) -> Self {
        self.results.fill_with(&mut result);
        self
    }

    /// The maps that `task_index` adds, in ascending order of the aggregators' IDs.
    pub fn maps(&self, task_index: usize) -> Vec<(u32, BTreeMap<Vec<u8>, i64>)> {
        let own = self.shapes.iter().enumerate();
        let own = own.map(|(position, shape)| (self.aggregator(position), *shape));
        self.inherited
            .iter()
            .copied()
            .chain(own)
            .filter_map(|(aggregator, shape)| {
                Some((aggregator, self.pairs(task_index, aggregator, shape)?))
            })
            .collect()
    }

    /// The pairs that `task_index` adds to `aggregator`, or `None` if it adds no map.
    fn pairs(
        &self,
        task_index: usize,
        aggregator: u32,
        shape: Shape,
    ) -> Option<BTreeMap<Vec<u8>, i64>> {
        let base = mix(self.seed ^ u64::from(aggregator) << 50);
        let mut random = Random(mix(base ^ (task_index as u64) << 32));
        let mut pairs = BTreeMap::new();
        let mut add = |key: &[u8], value: i64| *pairs.entry(shorten(key)).or_insert(0) += value;
        match shape {
            Shape::Same => {
                for index in 0..35 {
                    add(format!("message number {index}").as_bytes(), 1 + random.below(100) as i64);
                }
            }
            Shape::Returning => {
                for index in 0..400 {
                    let user = if index % 20 == 0 {
                        1 << 20 | random.below(1 << 20)
                    } else {
                        random.below(1000)
                    };
                    add(format!("user{user:x}").as_bytes(), 1);
                }
            }
            Shape::New(limit) => {
                for _ in 0..random.below(limit) {
                    add(format!("a new key {:016x}", random.next()).as_bytes(), 1);
                }
            }
            Shape::Long => {
                for _ in 0..60 {
                    let mut key = vec![b'x'; 900 + random.below(500) as usize];
                    key.extend_from_slice(&random.below(200).to_le_bytes());
                    add(&key, 3);
                }
            }
            Shape::Odd => {
                add(b"", 7);
                for _ in 0..200 {
                    let key: Vec<u8> = (0..random.below(4)).map(|_| random.next() as u8).collect();
                    add(&key, random.below(1 << 50) as i64 - (1 << 49));
                }
                add(b"zero", 0);
            }
            Shape::Empty => {
                if random.chance(50) {
                    return None;
                }
            }
            Shape::Frame(size) => {
                const PAIR: usize = 110;

                let all = size - 8;
                let num_keys = all / PAIR;
                let first = task_index * num_keys / 2;
                for index in first..first + num_keys - 1 {
                    add(format!("{base:020}{index:080}").as_bytes(), 1);
                }
                let last = all - (num_keys - 1) * PAIR - 10;
                add(format!("{task_index:0last$}").as_bytes(), 1);
            }
            Shape::Generated(num_keys, key_size) => {
                let first = task_index * num_keys / 2;
                for index in first..first + num_keys {
                    add(format!("{index:0key_size$}").as_bytes(), 1 + task_index as i64 % 7);
                }
            }
        }
        Some(pairs)
    }

    /// The maps of a report as they travel to storage.
    pub fn frame(&self, task_index: usize) -> Vec<u8> {
        let mut builder = FrameBuilder::default();
        let maps = self.maps(task_index);
        for (aggregator, pairs) in &maps {
            builder.map(
                *aggregator as u16,
                pairs.iter().map(|(key, value)| (key.as_slice(), *value)),
            );
        }
        if maps.is_empty() { Vec::new() } else { builder.finish() }
    }

    /// # Returns
    ///
    /// The output of `task_index` of the job at `index` in the world.
    pub fn output(index: usize, task_index: usize) -> Vec<u8> {
        format!("task {task_index} of job {index}").into_bytes()
    }

    /// The ID of the aggregator of a map. A sum comes first, so that IDs and positions differ.
    pub const fn aggregator(&self, position: usize) -> u32 {
        self.num_inherited + self.index(position) as u32
    }

    /// The place of a map among the aggregators that the job defines.
    pub const fn index(&self, position: usize) -> u16 {
        position as u16 + 1
    }

    /// The maps of the job with all that its descendants add.
    pub fn truth(&self) -> Vec<Pairs> {
        let mut all = HashMap::new();
        self.add_up(&mut all);
        (0..self.shapes.len())
            .map(|position| all.remove(&self.aggregator(position)).unwrap_or_default())
            .collect()
    }

    fn add_up(&self, all: &mut HashMap<u32, Pairs>) {
        for task_index in 0..self.num_tasks {
            for (aggregator, pairs) in self.maps(task_index) {
                let sums = all.entry(aggregator).or_default();
                for (key, value) in pairs {
                    *sums.entry(key).or_insert(0) += value;
                }
            }
        }
        for (_, child) in &self.children {
            let mut of_child = HashMap::new();
            child.add_up(&mut of_child);
            // The child's own aggregators have the same IDs as those of its siblings.
            for (aggregator, pairs) in of_child {
                if aggregator < child.num_inherited {
                    let sums = all.entry(aggregator).or_default();
                    for (key, value) in pairs {
                        *sums.entry(key).or_insert(0) += value;
                    }
                }
            }
        }
    }

    /// # Returns
    ///
    /// The compressed task graph and its compressed inputs. The job's tasks carry `index`, its place
    /// in the world.
    pub fn submission(&self, index: usize) -> (Vec<u8>, Vec<u8>) {
        let tdl_context = |task_func: &str| TdlContext {
            package: format!("{PACKAGE_PREFIX}{index}"),
            task_func: task_func.to_owned(),
        };
        let policy = |max_num_retry| {
            Some(ExecutionPolicy {
                max_num_retry,
                max_num_instances: 2,
                ..ExecutionPolicy::default()
            })
        };
        let termination = |task_func: &str| TerminationTaskDescriptor {
            tdl_context: tdl_context(task_func),
            execution_policy: policy(1000),
        };
        let mut graph = TaskGraph::new_child(
            AggregatorId::new(self.num_inherited),
            self.with_commit.then(|| termination("commit")),
            self.with_cleanup.then(|| termination("cleanup")),
        )
        .unwrap();
        graph
            .insert_aggregator(AggregatorDescriptor {
                operation: AggregatorOperation::Sum,
                value_type: AggregatorValueType::Int64,
            })
            .unwrap();
        for result in &self.results {
            graph.insert_aggregator(AggregatorDescriptor::map_sum(*result)).unwrap();
        }
        if let Some(Shape::Generated(num_keys, key_size)) = self.shapes.first().copied() {
            return self.generated_submission(graph, num_keys, key_size);
        }
        let bytes = vec![DataTypeDescriptor::Value(ValueTypeDescriptor::bytes())];
        let mut task_inputs = bytes.clone();
        if self.reads_stage_result {
            task_inputs.push(graph.stage_result());
        }
        let mut inputs = TaskGraphInputBuilder::new();
        for task_index in 0..self.num_tasks {
            let is_refused = self.ending == Ending::Refusal;
            let is_failing = is_refused || self.ending == Ending::Failure(task_index);
            let is_dependent = self.seed % 3 == 0 && task_index > 0 && task_index + 1 == self.num_tasks;
            graph
                .insert_task(TaskDescriptor {
                    tdl_context: tdl_context("task"),
                    execution_policy: policy(if is_failing { 1 } else { 1000 }),
                    inputs: task_inputs.clone(),
                    outputs: bytes.clone(),
                    input_sources: None,
                    wait_for: if is_dependent { vec![0] } else { Vec::new() },
                })
                .unwrap();
            inputs.append_task_input(&[0_u8; 4]).unwrap();
        }
        (
            graph.to_zstd_compressed_json().unwrap(),
            inputs.build().to_zstd_compressed_bytes().unwrap(),
        )
    }
}

impl JobSpec {
    fn has_failing_descendant(&self) -> bool {
        self.children.iter().any(|(_, child)| {
            matches!(child.ending, Ending::Failure(_)) || child.has_failing_descendant()
        })
    }

    fn generated_submission(
        &self,
        mut graph: TaskGraph,
        num_keys: usize,
        key_size: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        let int64 = DataTypeDescriptor::Value(ValueTypeDescriptor::int64());
        let bytes = DataTypeDescriptor::Value(ValueTypeDescriptor::bytes());
        let mut inputs = TaskGraphInputBuilder::new();
        for task_index in 0..self.num_tasks {
            graph
                .insert_task(TaskDescriptor {
                    tdl_context: TdlContext {
                        package: "integration_test_tasks".to_owned(),
                        task_func: "add_generated_map".to_owned(),
                    },
                    execution_policy: Some(ExecutionPolicy {
                        max_num_retry: if self.ending == Ending::Refusal { 1 } else { 1000 },
                        max_num_instances: 1,
                        ..if task_index % 3 == 1 { control_policy() } else { ExecutionPolicy::default() }
                    }),
                    inputs: [&[bytes.clone()][..], &vec![int64.clone(); 4]].concat(),
                    outputs: Vec::new(),
                    input_sources: None,
                    wait_for: Vec::new(),
                })
                .unwrap();
            inputs.append_task_input(&AggregatorId::new(self.aggregator(0))).unwrap();
            for number in [
                task_index * num_keys / 2,
                num_keys,
                key_size,
                1 + task_index % 7,
            ] {
                inputs.append_task_input(&(number as i64)).unwrap();
            }
        }
        (
            graph.to_zstd_compressed_json().unwrap(),
            inputs.build().to_zstd_compressed_bytes().unwrap(),
        )
    }
}

pub struct Job {
    pub spec: JobSpec,
    pub truth: Vec<Pairs>,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub id: OnceLock<u64>,
    pub is_cancel_requested: AtomicBool,
    pub end: OnceLock<String>,
}

/// The package of a job's tasks, up to the job's place in the world.
const PACKAGE_PREFIX: &str = "test-";

/// The end of a job whose parent ended before it created the job.
pub const UNBORN: &str = "Unborn";

/// `is_final`, `int_value` and `state` of each aggregator.
type Outcomes = HashMap<(u64, u16), (bool, Option<i64>, Option<Vec<u8>>)>;

/// What the errors of the comparisons have in common.
pub const WRONG_KEYS: &str = "keys wrong or missing";
pub const WRONG_OUTCOME: &str = "wrong outcome";
pub const LEFT_ROWS: &str = "that nobody needs are left";

/// The jobs of a test, and what the test has seen of them.
pub struct World {
    pub jobs: Vec<Job>,
    pub pool: MySqlPool,

    /// Counts everything that moves the jobs on.
    pub progress: AtomicU64,
    pub num_accepted: AtomicU64,

    /// How often a task got the right stage result.
    pub num_stage_results: AtomicU64,
    pub num_busy: AtomicU64,
    pub num_refused: AtomicU64,
    accepted: Mutex<HashSet<(u64, u64, u64)>>,

    /// Whether only the rows in the end are compared, not those just after a success.
    pub looks_late: bool,
    violation: OnceLock<String>,
}

impl World {
    pub fn new(specs: Vec<JobSpec>, pool: MySqlPool, looks_late: bool) -> Self {
        let mut jobs = Vec::new();
        for spec in specs {
            Self::add_job(&mut jobs, spec, None);
        }
        Self {
            looks_late,
            jobs,
            pool,
            progress: AtomicU64::new(0),
            num_accepted: AtomicU64::new(0),
            num_stage_results: AtomicU64::new(0),
            num_busy: AtomicU64::new(0),
            num_refused: AtomicU64::new(0),
            accepted: Mutex::default(),
            violation: OnceLock::new(),
        }
    }

    /// Adds a job, and all of its descendants behind it.
    fn add_job(jobs: &mut Vec<Job>, spec: JobSpec, parent: Option<usize>) -> usize {
        let index = jobs.len();
        let children = spec.children.clone();
        jobs.push(Job {
            truth: spec.truth(),
            spec,
            parent,
            children: Vec::new(),
            id: OnceLock::new(),
            is_cancel_requested: AtomicBool::new(false),
            end: OnceLock::new(),
        });
        for (_, child) in children {
            let child_index = Self::add_job(jobs, child, Some(index));
            jobs[index].children.push(child_index);
        }
        index
    }

    /// The job and its ancestors.
    fn lineage(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(Some(index), |index| self.jobs[*index].parent)
    }

    pub fn root(&self, index: usize) -> &Job {
        &self.jobs[self.lineage(index).last().unwrap()]
    }

    pub fn moved(&self) {
        self.progress.fetch_add(1, SeqCst);
    }

    pub fn violated(&self, what: String) {
        let _ = self.violation.set(what);
    }

    pub fn violation(&self) -> Option<String> {
        self.violation.get().cloned()
    }

    pub fn job(&self, id: u64) -> Option<&Job> {
        self.jobs.iter().find(|job| job.id.get() == Some(&id))
    }

    /// # Returns
    ///
    /// The place of the job in [`Self::jobs`] whose tasks are of `package`.
    pub fn index_of(package: &str) -> Option<usize> {
        package.strip_prefix(PACKAGE_PREFIX)?.parse().ok()
    }

    fn ids(&self) -> HashMap<u64, usize> {
        let ids = self.jobs.iter().enumerate();
        ids.filter_map(|(index, job)| Some((*job.id.get()?, index))).collect()
    }

    /// Finds the IDs of child jobs, which are created in ascending order of their tasks.
    async fn learn_children(&self) -> Result<(), sqlx::Error> {
        let rows: Vec<(u64, u64)> = sqlx::query_as(
            "SELECT id, parent_id FROM jobs WHERE parent_id IS NOT NULL ORDER BY id",
        )
        .fetch_all(&self.pool)
        .await?;
        let mut ids = self.ids();
        let mut num_children: HashMap<usize, usize> = HashMap::new();
        for (id, parent_id) in rows {
            let Some(parent) = ids.get(&parent_id).copied() else {
                continue;
            };
            let place = num_children.entry(parent).or_default();
            let Some(child) = self.jobs[parent].children.get(*place).copied() else {
                self.violated(format!("job {parent_id} has more children than it created"));
                continue;
            };
            *place += 1;
            if *self.jobs[child].id.get_or_init(|| id) != id {
                self.violated(format!("job {id} replaces another child of job {parent_id}"));
            }
            ids.insert(id, child);
        }
        Ok(())
    }

    /// # Returns
    ///
    /// The place of the job whose outputs are the result of the job at `index`.
    pub fn result_job(&self, mut index: usize) -> usize {
        while let Some(continuation) = self.continuation(index) {
            index = continuation;
        }
        index
    }

    fn continuation(&self, index: usize) -> Option<usize> {
        let mut children = self.jobs[index].children.iter().copied();
        children.find(|child| self.jobs[*child].spec.is_continuation)
    }

    /// # Returns
    ///
    /// The stage result that the tasks of the job at `index` must get, if they read it: the outputs
    /// of the jobs whose results are those of its siblings.
    pub fn stage_result(&self, index: usize) -> Option<Vec<Vec<Vec<u8>>>> {
        let job = &self.jobs[index];
        let siblings = self.jobs[job.parent?].children.iter().copied();
        job.spec.reads_stage_result.then(|| {
            siblings
                .filter(|sibling| *sibling != index)
                .map(|sibling| self.result_job(sibling))
                .map(|result| {
                    (0..self.jobs[result].spec.num_tasks)
                        .map(|task_index| JobSpec::output(result, task_index))
                        .collect()
                })
                .collect()
        })
    }

    /// Compares the continuations that the jobs' rows name with those that the jobs created.
    async fn check_continuations(&self) -> Result<(), String> {
        let rows: Vec<(u64, Option<u64>)> = sqlx::query_as("SELECT id, continuation_id FROM jobs")
            .fetch_all(&self.pool)
            .await
            .map_err(|error| error.to_string())?;
        let ids = self.ids();
        for (id, continuation_id) in rows {
            let Some(index) = ids.get(&id).copied() else {
                continue;
            };
            let continuation = self.continuation(index);
            let expected = continuation.and_then(|child| self.jobs[child].id.get().copied());
            if continuation_id != expected {
                return Err(format!(
                    "job {id} has the continuation {continuation_id:?} instead of {expected:?}"
                ));
            }
        }
        Ok(())
    }

    pub fn is_over(&self) -> bool {
        self.jobs.iter().all(|job| job.end.get().is_some())
    }

    /// Records that `session` accepted a task that succeeded.
    pub fn accept(&self, session: u64, job_id: u64, task_index: u64) {
        self.num_accepted.fetch_add(1, SeqCst);
        self.moved();
        if !self.accepted.lock().unwrap().insert((session, job_id, task_index)) {
            self.violated(format!(
                "session {session} accepted task {task_index} of job {job_id} twice"
            ));
        }
    }

    /// Looks for jobs that have ended. The maps of a job must be complete from the moment on that
    /// its success is visible, and of no other job may be final.
    pub async fn look(&self) -> Result<(), sqlx::Error> {
        let early: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM aggregators a JOIN jobs j ON j.id = a.job_id WHERE a.is_final \
             AND j.state <> 'Succeeded'",
        )
        .fetch_one(&self.pool)
        .await?;
        if early != 0 {
            self.violated(format!("{early} maps are final, but their jobs didn't succeed"));
        }
        let has_ended = |job: &Job| job.parent.is_some_and(|parent| self.jobs[parent].end.get().is_some());
        let may_be_unborn: Vec<_> = self
            .jobs
            .iter()
            .filter(|job| job.id.get().is_none() && has_ended(job))
            .collect();
        if self.jobs.iter().any(|job| job.parent.is_some() && job.id.get().is_none()) {
            self.learn_children().await?;
        }
        for job in may_be_unborn {
            if job.id.get().is_none() && job.end.set(UNBORN.to_owned()).is_ok() {
                self.moved();
            }
        }
        let open: Vec<_> = self
            .jobs
            .iter()
            .enumerate()
            .filter(|(_, job)| job.end.get().is_none())
            .filter_map(|(index, job)| job.id.get().map(|id| (*id, index, job)))
            .collect();
        let states: HashMap<u64, String> = sqlx::query("SELECT id, state FROM jobs")
            .fetch_all(&self.pool)
            .await?
            .iter()
            .map(|row| (row.get(0), row.get(1)))
            .collect();
        for (id, index, job) in open {
            let Some(state) = states.get(&id) else {
                self.violated(format!("job {id} is gone"));
                continue;
            };
            if !["Succeeded", "Failed", "Cancelled"].contains(&state.as_str()) {
                continue;
            }
            if state == "Succeeded" && !self.looks_late {
                self.look_at_success(index, id).await?;
            }
            let _ = job.end.set(state.clone());
            self.moved();
        }
        Ok(())
    }

    /// Compares what a job left behind with the truth. The pairs of its maps go again if its tree
    /// ends badly.
    async fn look_at_success(&self, index: usize, id: u64) -> Result<(), sqlx::Error> {
        const WHEN: &str = "just after its success";

        let mut tx = self.pool.begin().await?;
        let state: String = sqlx::query_scalar("SELECT state FROM jobs WHERE id = ?")
            .bind(self.root(index).id.get())
            .fetch_one(&mut *tx)
            .await?;
        let rows = self.stored_pairs(&mut tx, "final_unique_counts", Some(id)).await?;
        let outcomes = Self::stored_outcomes(&mut tx, Some(id)).await?;
        tx.commit().await?;
        let job = &self.jobs[index];
        if !["CleanupReady", "Cancelled", "Failed"].contains(&state.as_str()) {
            self.compare(job, id, &rows, WHEN);
        }
        self.compare_outcomes(job, id, &outcomes, WHEN);
        Ok(())
    }

    /// The columns of the aggregators that say what maps left behind.
    async fn stored_outcomes(
        connection: &mut MySqlConnection,
        job_id: Option<u64>,
    ) -> Result<Outcomes, sqlx::Error> {
        let filter = job_id.map_or_else(String::new, |id| format!(" WHERE job_id = {id}"));
        let sql = format!("SELECT job_id, idx, is_final, int_value, state FROM aggregators{filter}");
        let rows = sqlx::query(&sql).fetch_all(connection).await?;
        Ok(rows
            .iter()
            .map(|row| ((row.get(0), row.get(1)), (row.get(2), row.get(3), row.get(4))))
            .collect())
    }

    fn compare_outcomes(&self, job: &Job, id: u64, outcomes: &Outcomes, when: &str) {
        for (position, (result, truth)) in job.spec.results.iter().zip(&job.truth).enumerate() {
            let stored = outcomes.get(&(id, job.spec.index(position)));
            let is_right = match (result, stored) {
                (_, None) => false,
                // Whether it is final depends on the tree, and is checked elsewhere.
                (MapResult::AllPairs, Some((_, int_value, state))) => {
                    int_value.is_none() && state.is_none()
                }
                (_, Some((false, _, _))) => false,
                (MapResult::KeyCount, Some((_, int_value, state))) => {
                    *int_value == Some(truth.len() as i64) && state.is_none()
                }
                (MapResult::Top { n, by }, Some((_, int_value, state))) => {
                    let most = n.get() as usize + usize::from(*by == PairOrder::KeyAscending);
                    let expected = first_pairs(truth, most, *by).into_iter();
                    let expected = expected.map(|(key, value)| (key, i128::from(value))).collect();
                    int_value.is_none()
                        && state.as_ref().and_then(|state| pairs_from_bytes(state)) == Some(expected)
                }
            };
            if !is_right {
                self.violated(format!(
                    "job {id}, map {position}, {when}: {WRONG_OUTCOME} for {result:?}, {} keys: \
                     {:?}",
                    truth.len(),
                    stored.map(|(is_final, int_value, state)| {
                        (is_final, int_value, state.as_ref().map(Vec::len))
                    })
                ));
            }
        }
    }

    async fn stored_pairs(
        &self,
        connection: &mut MySqlConnection,
        table: &str,
        job_id: Option<u64>,
    ) -> Result<HashMap<(u64, u16), Pairs>, sqlx::Error> {
        let filter = job_id.map_or_else(String::new, |id| format!(" WHERE job_id = {id}"));
        let sql = format!("SELECT job_id, idx, k, contributor_id, n FROM {table}{filter}");
        let mut maps: HashMap<(u64, u16), Pairs> = HashMap::new();
        let ids = self.ids();
        for row in sqlx::query(&sql).fetch_all(connection).await? {
            let (job_id, contributor_id): (u64, u64) = (row.get(0), row.get(3));
            let is_ancestor = job_id == contributor_id
                || ids.get(&contributor_id).is_some_and(|index| {
                    self.lineage(*index).any(|index| self.jobs[index].id.get() == Some(&job_id))
                });
            if !is_ancestor {
                self.violated(format!("job {contributor_id} added to job {job_id}"));
            }
            let sums = maps.entry((job_id, row.get(1))).or_default();
            *sums.entry(row.get(2)).or_insert(0) += row.get::<i64, _>(4);
        }
        Ok(maps)
    }

    fn compare(&self, job: &Job, id: u64, rows: &HashMap<(u64, u16), Pairs>, when: &str) {
        let none = Pairs::new();
        for (position, truth) in job.truth.iter().enumerate() {
            if job.spec.results[position] != MapResult::AllPairs {
                continue;
            }
            let stored = rows.get(&(id, job.spec.index(position))).unwrap_or(&none);
            if let Some(difference) = difference(truth, stored) {
                self.violated(format!("job {id}, map {position}, {when}: {difference}"));
            }
        }
    }

    /// Compares everything that is stored with the truth, once all jobs have ended.
    pub async fn check(&self) -> Result<String, String> {
        /// The longest time in which the cleaner may delete nothing.
        const CLEANING: Duration = Duration::from_secs(10);

        let to_text = |error: sqlx::Error| error.to_string();
        let mut num_ends: BTreeMap<&str, usize> = BTreeMap::new();
        for (index, job) in self.jobs.iter().enumerate() {
            let end = job.end.get().ok_or("a job hasn't ended")?.as_str();
            *num_ends.entry(end).or_default() += 1;
            let root = self.root(index);
            let root_end = root.end.get().ok_or("a root hasn't ended")?.as_str();
            let is_failing = |spec: &JobSpec| {
                matches!(spec.ending, Ending::Failure(_) | Ending::Refusal | Ending::TooLarge)
            };
            let fails = is_failing(&root.spec) || root.spec.has_failing_descendant();
            let is_expected = if is_failing(&job.spec) {
                end == "Failed"
            } else if root_end == "Succeeded" {
                !fails && end == "Succeeded"
            } else if job.parent.is_some() {
                // The root tells whether the tree may end badly.
                true
            } else {
                fails && end == "Failed"
                    || matches!(job.spec.ending, Ending::Cancel(_)) && end == "Cancelled"
            };
            if !is_expected {
                return Err(format!("job {:?} is {end}: {:?}", job.id.get(), job.spec));
            }
        }
        self.check_continuations().await?;
        let failing = |ending| self.jobs.iter().filter(move |job| job.spec.ending == ending);
        for (job, reason) in failing(Ending::Refusal)
            .map(|job| (job, "maps"))
            .chain(failing(Ending::TooLarge).map(|job| (job, "exceed the limit")))
        {
            let message: Option<String> =
                sqlx::query_scalar("SELECT error_message FROM jobs WHERE id = ?")
                    .bind(job.id.get())
                    .fetch_one(&self.pool)
                    .await
                    .map_err(to_text)?;
            if !message.as_ref().is_some_and(|message| message.contains(reason)) {
                return Err(format!("a job failed with {message:?} instead of `{reason}`"));
            }
        }
        let mut last = (i64::MAX, std::time::Instant::now());
        loop {
            let num_left: i64 = sqlx::query_scalar(
                "SELECT COUNT(*) FROM unique_counts u LEFT JOIN jobs j ON j.id = u.job_id LEFT JOIN \
                 jobs r ON r.id = COALESCE(j.root_id, j.id) LEFT JOIN aggregators a ON a.job_id = \
                 u.job_id AND a.idx = u.idx WHERE a.job_id IS NULL OR j.id IS NULL OR j.state <> \
                 'Succeeded' OR r.state <> 'Succeeded' OR a.int_value IS NOT NULL OR a.state IS \
                 NOT NULL",
            )
            .fetch_one(&self.pool)
            .await
            .map_err(to_text)?;
            if num_left == 0 {
                break;
            }
            if num_left < last.0 {
                last = (num_left, std::time::Instant::now());
            }
            if last.1.elapsed() > CLEANING {
                return Err(format!("{num_left} rows {LEFT_ROWS}"));
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let mut connection = self.pool.acquire().await.map_err(to_text)?;
        let outcomes = Self::stored_outcomes(&mut connection, None).await.map_err(to_text)?;
        let ids = self.ids();
        for ((id, idx), (is_final, ..)) in &outcomes {
            let Some(index) = ids.get(id).copied() else {
                if *is_final {
                    return Err(format!("a map of the unknown job {id} is final"));
                }
                continue;
            };
            let job = &self.jobs[index];
            let position = usize::from(*idx) - 1;
            let has_succeeded = |job: &Job| job.end.get().is_some_and(|end| end == "Succeeded");
            let should_be_final = has_succeeded(job)
                && (job.spec.results[position] != MapResult::AllPairs
                    || has_succeeded(self.root(index)));
            // The cleaner has nothing to do for an empty map.
            let may_differ = has_succeeded(job) && job.truth[position].is_empty();
            if *is_final != should_be_final && !may_differ {
                return Err(format!("wrong `is_final` {is_final}: job {id}, {:?}", job.spec));
            }
        }
        let lost: Vec<(u64, String)> = sqlx::query_as("SELECT id, state FROM jobs")
            .fetch_all(&self.pool)
            .await
            .map_err(to_text)?;
        let lost: Vec<_> = lost.into_iter().filter(|(id, _)| self.job(*id).is_none()).collect();
        // The answer to their registration was lost, so nobody started them.
        if lost.iter().any(|(_, state)| state != "Ready") {
            return Err(format!("jobs that nobody started: {lost:?}"));
        }
        let rows = self
            .stored_pairs(&mut connection, "unique_counts", None)
            .await
            .map_err(to_text)?;
        for (index, job) in self.jobs.iter().enumerate() {
            if job.end.get().is_some_and(|end| end == "Succeeded") {
                let id = job.id.get().copied().unwrap_or_default();
                if self.root(index).end.get().is_some_and(|end| end == "Succeeded") {
                    self.compare(job, id, &rows, "in the end");
                }
                self.compare_outcomes(job, id, &outcomes, "in the end");
            }
        }
        let num_rows: usize = rows.values().map(HashMap::len).sum();
        self.violation()
            .map_or_else(|| Ok(format!("{num_ends:?}, {num_rows} rows")), Err)
    }
}

/// The first `most` pairs in `order`.
pub fn first_pairs(truth: &Pairs, most: usize, order: PairOrder) -> Vec<(Vec<u8>, i64)> {
    let mut pairs: Vec<_> = truth.iter().map(|(key, value)| (key.clone(), *value)).collect();
    pairs.sort_unstable_by(|left, right| {
        let by_value = match order {
            PairOrder::ValueDescending => right.1.cmp(&left.1),
            PairOrder::KeyAscending => std::cmp::Ordering::Equal,
        };
        by_value.then_with(|| left.0.cmp(&right.0))
    });
    pairs.truncate(most);
    pairs
}

/// The first differences between two maps.
pub fn difference(truth: &Pairs, stored: &Pairs) -> Option<String> {
    if truth == stored {
        return None;
    }
    let name = |key: &[u8]| String::from_utf8_lossy(&key[..key.len().min(40)]).into_owned();
    let wrong: Vec<_> = truth.iter().filter(|(key, value)| stored.get(*key) != Some(value)).collect();
    let extra: Vec<_> = stored.keys().filter(|key| !truth.contains_key(*key)).collect();
    let examples: Vec<_> = wrong
        .iter()
        .take(3)
        .map(|(key, value)| format!("{:?}: {value}, stored {:?}", name(key), stored.get(*key)))
        .chain(extra.iter().take(3).map(|key| format!("{:?} is too much", name(key))))
        .collect();
    Some(format!(
        "{} of {} {WRONG_KEYS}, {} too many: {}",
        wrong.len(),
        truth.len(),
        extra.len(),
        examples.join("; ")
    ))
}

fn control_policy() -> ExecutionPolicy {
    ExecutionPolicy {
        timeout_policy: TimeoutPolicy {
            soft_timeout_ms: MAX_CONTROL_TIMEOUT_MS - 1,
            hard_timeout_ms: MAX_CONTROL_TIMEOUT_MS,
        },
        class: TaskClass::Control,
        ..ExecutionPolicy::default()
    }
}
