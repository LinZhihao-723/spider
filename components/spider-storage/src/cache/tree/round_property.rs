//! Random rounds of events of random job trees, against a model of the rows that the rounds write.

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use spider_core::job::JobState;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::TaskDescriptor;
use spider_core::task::TaskGraph;
use spider_core::task::TdlContext;
use spider_core::task::TerminationTaskDescriptor;
use spider_core::types::id::JobId;
use spider_core::types::io::TaskOutput;
use spider_core::types::io::stage_result_size_of;

use crate::cache::task::PreparedChild;
use crate::cache::tree::Lane;
use crate::cache::tree::Publication;
use crate::cache::tree::ResultSizes;
use crate::cache::tree::RoundOutcome;
use crate::cache::tree::TreeEvent;
use crate::cache::tree::TreeEventKind;
use crate::cache::tree::TreeEventOutcome;
use crate::cache::tree::TreeNode;
use crate::cache::tree::TreeStructure;
use crate::cache::tree::recovery::RecoveredRow;
use crate::db::JobLineage;
use crate::job_submission::create_validated_submission;
use crate::limits::MAX_STAGE_RESULT_SIZE;
use crate::state::test_utils::create_test_task_graph_input;
use crate::state::test_utils::create_test_task_graph_input_with_num_inputs;

const ROOT_ID: u64 = 1;
const MAX_TREE_DEPTH: u32 = 4;
const MAX_TREE_JOBS: usize = 60;

/// A job's row, and what the model remembers of the job.
#[derive(Debug, Clone)]
struct Row {
    state: JobState,
    parent_id: Option<u64>,
    depth: u32,
    spec: Spec,
    continuation_id: Option<u64>,
    outputs_size: Option<u64>,

    /// Whether an event of the job waits to be planned or answered.
    is_busy: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct Spec {
    has_commit: bool,
    has_cleanup: bool,
    is_continuation: bool,
    reads_stage_result: bool,
}

impl Spec {
    fn random(rng: &mut StdRng, is_continuation: bool) -> Self {
        Self {
            has_commit: rng.random_bool(0.2),
            has_cleanup: rng.random_bool(0.3),
            is_continuation,
            reads_stage_result: is_continuation && rng.random_bool(0.7),
        }
    }

    async fn prepare(self) -> PreparedChild {
        let termination_task = || TerminationTaskDescriptor {
            tdl_context: tdl_context(),
            execution_policy: None,
        };
        let mut graph = TaskGraph::new(
            self.has_commit.then(termination_task),
            self.has_cleanup.then(termination_task),
        )
        .expect("the graph should be valid");
        let (inputs, graph_input) = if self.reads_stage_result {
            (vec![DataTypeDescriptor::StageResult], create_test_task_graph_input_with_num_inputs(0))
        } else {
            (
                vec![DataTypeDescriptor::Value(
                    spider_core::task::ValueTypeDescriptor::bytes(),
                )],
                create_test_task_graph_input(),
            )
        };
        graph
            .insert_task(TaskDescriptor {
                tdl_context: tdl_context(),
                execution_policy: None,
                inputs,
                outputs: Vec::new(),
                input_sources: None,
                wait_for: Vec::new(),
            })
            .expect("the task should be valid");
        PreparedChild::create(
            create_validated_submission(graph, graph_input),
            self.is_continuation,
        )
        .await
        .expect("the child should be prepared")
    }
}

fn tdl_context() -> TdlContext {
    TdlContext {
        package: "package".to_owned(),
        task_func: "task".to_owned(),
    }
}

/// How often the rounds reached what this test is about.
#[derive(Debug, Default)]
struct Coverage {
    rounds: usize,
    restarts: usize,
    only_continuations: usize,
    waiting_continuations: usize,
    started_continuations: usize,
    started_with_stage_result: usize,
    cancelled_waiting: usize,
    last_sibling_too_late: usize,
    over_stage_result: usize,
    deferred_aborts: usize,
    succeeded_roots: usize,
}

struct Model {
    rows: BTreeMap<u64, Row>,
    structure: TreeStructure,
    pending: Vec<TreeEvent>,

    /// The jobs whose success was deferred because it aborts the tree.
    deferred: BTreeSet<u64>,
    started: BTreeSet<u64>,
    has_large_outputs: bool,
}

impl Model {
    fn new(rng: &mut StdRng) -> Self {
        let root = Row {
            state: JobState::Ready,
            parent_id: None,
            depth: 0,
            spec: Spec::random(rng, false),
            continuation_id: None,
            outputs_size: None,
            is_busy: false,
        };
        let structure = TreeStructure::new_root(JobId::from(ROOT_ID), node_of(&root));
        Self {
            rows: BTreeMap::from([(ROOT_ID, root)]),
            structure,
            pending: Vec::new(),
            deferred: BTreeSet::new(),
            started: BTreeSet::new(),
            has_large_outputs: rng.random_bool(0.3),
        }
    }

    fn children(&self, id: u64) -> impl Iterator<Item = (u64, &Row)> {
        self.rows
            .iter()
            .filter(move |(_, row)| row.parent_id == Some(id))
            .map(|(id, row)| (*id, row))
    }

    /// # Returns
    ///
    /// The size of the result of the succeeded job `id`, or of what is known of it.
    fn result_size(&self, id: u64) -> u64 {
        let row = &self.rows[&id];
        match row.continuation_id {
            Some(continuation_id) if self.rows[&continuation_id].state == JobState::Succeeded => {
                self.result_size(continuation_id)
            }
            _ => row.outputs_size.unwrap_or_default(),
        }
    }

    fn stage_size(&self, id: u64) -> u64 {
        self.children(id)
            .filter(|(child_id, child)| {
                child.state == JobState::Succeeded
                    && self.rows[&id].continuation_id != Some(*child_id)
            })
            .map(|(child_id, _)| self.result_size(child_id))
            .sum()
    }

    /// # Returns
    ///
    /// The structure that a restart rebuilds from the rows.
    fn rebuild(&self) -> TreeStructure {
        let rows: Vec<RecoveredRow> = self
            .rows
            .iter()
            .filter(|(_, row)| !row.state.is_terminal())
            .map(|(id, row)| RecoveredRow {
                id: JobId::from(*id),
                lineage: row.parent_id.map(|parent_id| JobLineage {
                    parent_id: JobId::from(parent_id),
                    root_id: JobId::from(ROOT_ID),
                }),
                state: row.state,
                has_commit: row.spec.has_commit,
                has_cleanup: row.spec.has_cleanup,
                continuation_id: row.continuation_id.map(JobId::from),
                reads_stage_result: row.spec.reads_stage_result,
                outputs_size: row.outputs_size.unwrap_or_default(),
            })
            .collect();
        let mut structure = TreeStructure::from_rows(JobId::from(ROOT_ID), rows.into_iter());
        let sizes: Vec<(JobId, ResultSizes)> = structure
            .nodes()
            .map(|(job_id, node)| {
                let sizes = ResultSizes {
                    result: self.result_size(job_id.get()),
                    stage: node.result_sizes.stage.map(|_| self.stage_size(job_id.get())),
                };
                (job_id, sizes)
            })
            .collect();
        for (job_id, sizes) in sizes {
            structure
                .apply_result_sizes(job_id, sizes)
                .expect("the job should be in the structure");
        }
        structure
    }

    /// Raises an event of some jobs that have none yet.
    async fn raise_events(&mut self, rng: &mut StdRng) {
        let ids: Vec<u64> = self.rows.keys().copied().collect();
        let share = *[0.1, 0.5, 1.0].choose_by(rng);
        for id in ids {
            let row = &self.rows[&id];
            if row.is_busy || !rng.random_bool(share) {
                continue;
            }
            let fails = rng.random_bool(0.015);
            let lane = match row.state {
                JobState::Running => Lane::Regular,
                JobState::CommitReady => Lane::Commit,
                JobState::CleanupReady => Lane::Cleanup,
                JobState::Ready if id == ROOT_ID => {
                    self.raise(
                        id,
                        TreeEventKind::Start {
                            ready_task_indices: vec![0],
                        },
                    );
                    continue;
                }
                _ => continue,
            };
            let kind = match lane {
                _ if fails => TreeEventKind::TerminalFailure {
                    lane,
                    message: "broken".to_owned(),
                },
                Lane::Commit => TreeEventKind::CommitDone,
                Lane::Cleanup => TreeEventKind::CleanupDone,
                Lane::Regular => self.regular_tasks_done(id, rng).await,
            };
            self.raise(id, kind);
        }
        if rng.random_bool(0.01) {
            self.pending.push(TreeEvent {
                job_id: JobId::from(ROOT_ID),
                kind: TreeEventKind::CancelRoot,
            });
        }
    }

    fn raise(&mut self, id: u64, kind: TreeEventKind) {
        self.rows.get_mut(&id).expect("the job should exist").is_busy = true;
        self.pending.push(TreeEvent {
            job_id: JobId::from(id),
            kind,
        });
    }

    async fn regular_tasks_done(&self, id: u64, rng: &mut StdRng) -> TreeEventKind {
        let mut children = Vec::new();
        if self.rows[&id].depth < MAX_TREE_DEPTH
            && self.rows.len() < MAX_TREE_JOBS
            && rng.random_bool(0.6)
        {
            let num_siblings = rng.random_range(0..4_usize);
            let has_continuation = num_siblings == 0 || rng.random_bool(0.7);
            for _ in 0..num_siblings {
                children.push(Spec::random(rng, false).prepare().await);
            }
            if has_continuation {
                let index = rng.random_range(0..=num_siblings);
                children.insert(index, Spec::random(rng, true).prepare().await);
            }
        }
        let size = if self.has_large_outputs && rng.random_bool(0.6) {
            rng.random_range(0..3_000_000)
        } else {
            rng.random_range(0..100)
        };
        let outputs: Vec<TaskOutput> = vec![vec![0; size]];
        TreeEventKind::RegularTasksDone { outputs, children }
    }

    /// Plans some of the pending events as the committer does, and applies the plan to the rows and
    /// to the structure.
    fn run_round(&mut self, rng: &mut StdRng, coverage: &mut Coverage) {
        coverage.rounds += 1;
        // Cancels come first, then failures, then the rest, where deferred events come first.
        self.pending.sort_by_key(|event| match event.kind {
            TreeEventKind::CancelRoot => 0,
            TreeEventKind::TerminalFailure { .. } => 1,
            _ => 2,
        });
        let num_events = rng.random_range(1..=self.pending.len());
        let later = self.pending.split_off(num_events);
        let events = std::mem::replace(&mut self.pending, later);
        let plan = self
            .structure
            .plan_events(&events)
            .expect("no job should change twice in a round");
        assert_eq!(plan.outcomes.len(), events.len());

        // What each of these successes would do alone.
        let last_siblings: BTreeSet<u64> = events
            .iter()
            .filter(|event| is_success(&event.kind))
            .map(|event| event.job_id.get())
            .filter(|id| {
                let parent = self.rows[id].parent_id.and_then(|id| self.rows[&id].continuation_id);
                parent.is_some_and(|continuation_id| {
                    self.rows[&continuation_id].state == JobState::Ready
                })
            })
            .collect();

        let mut updated = BTreeSet::new();
        for update in &plan.updates {
            let id = update.job_id.get();
            assert!(updated.insert(id), "the job {id} changes twice: {plan:?}");
            let row = self.rows.get_mut(&id).expect("an updated job should exist");
            assert_eq!(row.state, update.from, "the guard of {update:?}");
            assert!(
                JobState::is_valid_transition(update.from, update.to),
                "{update:?}"
            );
            row.state = update.to;
            if let Some(outputs) = &update.outputs {
                assert_eq!(row.outputs_size, None);
                row.outputs_size = Some(stage_result_size_of(outputs));
            }
            if update.to == JobState::Failed {
                assert!(update.error_message.is_some(), "{update:?}");
            }
        }
        for (job_id, num_active_children) in &plan.num_active_children {
            self.structure
                .apply_num_active_children(*job_id, *num_active_children)
                .expect("the job should be in the tree");
        }
        for (job_id, sizes) in &plan.result_sizes {
            self.structure
                .apply_result_sizes(*job_id, *sizes)
                .expect("the job should be in the tree");
        }
        for update in &plan.updates {
            self.structure.apply_state(update.job_id, update.to);
        }
        self.check_starts(&plan.updates, &plan.publications, coverage);

        let mut deferred = Vec::new();
        for (event, outcome) in events.into_iter().zip(&plan.outcomes) {
            let id = event.job_id.get();
            match outcome {
                RoundOutcome::Deferred => {
                    if is_success(&event.kind) && self.is_over_stage_result(id, &event.kind) {
                        assert!(self.deferred.insert(id), "the job {id} is deferred twice");
                        coverage.deferred_aborts += 1;
                    }
                    deferred.push(event);
                }
                RoundOutcome::Planned {
                    outcome,
                    has_child_registration,
                } => {
                    self.deferred.remove(&id);
                    if !matches!(event.kind, TreeEventKind::CancelRoot) {
                        self.rows.get_mut(&id).expect("it should exist").is_busy = false;
                    }
                    match outcome {
                        TreeEventOutcome::Applied(state) => {
                            assert_eq!(self.rows[&id].state, *state, "the job {id}");
                        }
                        TreeEventOutcome::Stale(_) | TreeEventOutcome::Untracked => {
                            if last_siblings.contains(&id) {
                                coverage.last_sibling_too_late += 1;
                            }
                        }
                    }
                    if *has_child_registration {
                        let TreeEventKind::RegularTasksDone { children, .. } = event.kind else {
                            panic!("only done tasks register children");
                        };
                        self.register(id, &children, coverage);
                    }
                }
            }
        }
        deferred.append(&mut self.pending);
        self.pending = deferred;
    }

    /// Checks the continuations that a round of `updates` starts, and those that it doesn't.
    fn check_starts(
        &mut self,
        updates: &[crate::db::JobStateUpdate],
        publications: &[Publication],
        coverage: &mut Coverage,
    ) {
        let mut published: Vec<u64> = publications
            .iter()
            .filter_map(|publication| match publication {
                Publication::Continuation(job_id) => Some(job_id.get()),
                _ => None,
            })
            .collect();
        for update in updates {
            let id = update.job_id.get();
            let Some(parent_id) = self.rows[&id].parent_id else {
                coverage.succeeded_roots += usize::from(update.to == JobState::Succeeded);
                continue;
            };
            let has_failed_over_stage_result = update
                .error_message
                .as_ref()
                .is_some_and(|message| message.starts_with("the results of the job's children"));
            if has_failed_over_stage_result {
                assert!(self.stage_size(id) > MAX_STAGE_RESULT_SIZE, "the job {id}");
                coverage.over_stage_result += 1;
            }
            match (update.from, update.to) {
                (JobState::Ready, JobState::Running) => {
                    assert!(self.started.insert(id), "the job {id} starts twice");
                    assert_eq!(self.rows[&parent_id].continuation_id, Some(id));
                    assert_eq!(self.rows[&parent_id].state, JobState::BlockingOnChildren);
                    for (sibling_id, sibling) in self.children(parent_id) {
                        assert!(
                            sibling_id == id || sibling.state == JobState::Succeeded,
                            "the continuation {id} starts while {sibling_id} is {}",
                            sibling.state
                        );
                    }
                    let index = published.iter().position(|published| *published == id);
                    published.swap_remove(index.expect("its tasks should be published"));
                    coverage.started_continuations += 1;
                    if self.rows[&id].spec.reads_stage_result {
                        assert!(self.stage_size(parent_id) <= MAX_STAGE_RESULT_SIZE);
                        coverage.started_with_stage_result += 1;
                    }
                }
                (JobState::Ready, to) => {
                    assert_eq!(to, JobState::Cancelled, "the waiting job {id}");
                    coverage.cancelled_waiting += 1;
                }
                (_, JobState::Succeeded) => {
                    assert!(
                        self.children(id).all(|(_, child)| child.state == JobState::Succeeded),
                        "the job {id} succeeds before a child"
                    );
                }
                _ => {}
            }
        }
        assert_eq!(published, Vec::<u64>::new(), "published without a start");
    }

    /// # Returns
    ///
    /// Whether the success of `id` by `kind` brings the stage result of an ancestor over its limit.
    fn is_over_stage_result(&self, id: u64, kind: &TreeEventKind) -> bool {
        let mut size = match kind {
            TreeEventKind::RegularTasksDone { outputs, .. } => stage_result_size_of(outputs),
            _ => self.result_size(id),
        };
        let mut child_id = id;
        while let Some(parent_id) = self.rows[&child_id].parent_id {
            let parent = &self.rows[&parent_id];
            if parent.continuation_id != Some(child_id) {
                let waits = parent.continuation_id.is_some_and(|continuation_id| {
                    let continuation = &self.rows[&continuation_id];
                    continuation.state == JobState::Ready && continuation.spec.reads_stage_result
                });
                if waits && self.stage_size(parent_id) + size > MAX_STAGE_RESULT_SIZE {
                    return true;
                }
                size = parent.outputs_size.unwrap_or_default();
            }
            child_id = parent_id;
        }
        false
    }

    fn register(&mut self, parent_id: u64, children: &[PreparedChild], coverage: &mut Coverage) {
        let depth = self.rows[&parent_id].depth + 1;
        let mut nodes = Vec::new();
        let mut continuation_id = None;
        for child in children {
            let id = self.rows.len() as u64 + 1;
            let state = child.initial_state(children.len() - 1);
            let spec = spec_of(child);
            if child.is_continuation() {
                continuation_id = Some(id);
                if children.len() > 1 {
                    assert_eq!(state, JobState::Ready);
                    coverage.waiting_continuations += 1;
                } else {
                    assert_eq!(state, JobState::Running);
                    coverage.only_continuations += 1;
                }
            } else {
                assert_eq!(state, JobState::Running);
            }
            let row = Row {
                state,
                parent_id: Some(parent_id),
                depth,
                spec,
                continuation_id: None,
                outputs_size: None,
                is_busy: false,
            };
            nodes.push((JobId::from(id), node_of(&row)));
            self.rows.insert(id, row);
        }
        self.rows
            .get_mut(&parent_id)
            .expect("the parent should exist")
            .continuation_id = continuation_id;
        self.structure
            .insert_children(
                JobId::from(parent_id),
                nodes,
                continuation_id.map(JobId::from),
            )
            .expect("the children should be inserted");
    }

    /// Checks the invariants, and that a restart would rebuild the same structure.
    fn check(&self) {
        if self.structure.is_quiescent() {
            return;
        }
        self.structure
            .check_invariants()
            .unwrap_or_else(|violation| panic!("{violation}: {:?}", self.rows));
        let rebuilt = self.rebuild();
        rebuilt
            .check_invariants()
            .unwrap_or_else(|violation| panic!("rebuilt: {violation}: {:?}", self.rows));
        // The sizes of a job that can't succeed any more don't matter.
        let active = |structure: &TreeStructure| {
            structure
                .nodes()
                .map(|(job_id, node)| {
                    let sizes = (node.state != JobState::CleanupReady).then_some(node.result_sizes);
                    let num_active_children =
                        (node.state == JobState::BlockingOnChildren).then_some(node.num_active_children);
                    (
                        job_id,
                        node.state,
                        node.parent,
                        node.continuation_id,
                        num_active_children,
                        sizes,
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(active(&self.structure), active(&rebuilt), "{:?}", self.rows);
    }
}

fn is_success(kind: &TreeEventKind) -> bool {
    match kind {
        TreeEventKind::RegularTasksDone { children, .. } => children.is_empty(),
        TreeEventKind::CommitDone => true,
        _ => false,
    }
}

fn spec_of(child: &PreparedChild) -> Spec {
    let (has_commit, has_cleanup, reads_stage_result) = child.graph_flags();
    Spec {
        has_commit,
        has_cleanup,
        is_continuation: child.is_continuation(),
        reads_stage_result,
    }
}

fn node_of(row: &Row) -> TreeNode {
    TreeNode {
        state: row.state,
        parent: row.parent_id.map(JobId::from),
        has_commit: row.spec.has_commit,
        has_cleanup: row.spec.has_cleanup,
        num_active_children: 0,
        continuation_id: None,
        reads_stage_result: row.spec.reads_stage_result,
        result_sizes: ResultSizes::default(),
    }
}

/// Picks one element, as `IndexedRandom::choose` does for slices that aren't empty.
trait ChooseBy<ElementType> {
    fn choose_by(&self, rng: &mut StdRng) -> &ElementType;
}

impl<ElementType, const LEN: usize> ChooseBy<ElementType> for [ElementType; LEN] {
    fn choose_by(&self, rng: &mut StdRng) -> &ElementType {
        &self[rng.random_range(0..LEN)]
    }
}

async fn run_case(seed: u64, coverage: &mut Coverage) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut model = Model::new(&mut rng);
    let mut num_idle_steps = 0;
    while !model.structure.is_quiescent() {
        model.raise_events(&mut rng).await;
        if model.pending.is_empty() {
            num_idle_steps += 1;
            assert!(num_idle_steps < 1_000, "the tree of seed {seed} is stuck: {:?}", model.rows);
            continue;
        }
        num_idle_steps = 0;
        if rng.random_bool(0.3) {
            model.pending.shuffle(&mut rng);
            let deferred = std::mem::take(&mut model.deferred);
            model
                .pending
                .sort_by_key(|event| !deferred.contains(&event.job_id.get()));
            model.deferred = deferred;
        }
        model.run_round(&mut rng, coverage);
        model.check();
        if rng.random_bool(0.1) && !model.structure.is_quiescent() {
            coverage.restarts += 1;
            model.structure = model.rebuild();
            model.pending.clear();
            model.deferred.clear();
            for row in model.rows.values_mut() {
                row.is_busy = false;
            }
        }
    }
    for (id, row) in &model.rows {
        assert!(row.state.is_terminal(), "seed {seed}: the job {id} is {}", row.state);
    }
}

#[tokio::test]
async fn random_rounds_start_each_continuation_once_after_all_its_siblings() {
    const BASE_SEED: u64 = 0xc0;

    let num_cases = std::env::var("JOB_TREE_ROUND_CASES").map_or(
        if cfg!(debug_assertions) { 300 } else { 3_000 },
        |cases| cases.parse().expect("it should be a number"),
    );
    let base_seed = std::env::var("JOB_TREE_ROUND_BASE_SEED").map_or(BASE_SEED, |seed| {
        seed.parse().expect("it should be a number")
    });
    let mut coverage = Coverage::default();
    for case in 0..num_cases {
        let seed = base_seed + case;
        let reporter = SeedReporter(seed);
        run_case(seed, &mut coverage).await;
        drop(reporter);
    }
    println!("{num_cases} trees from the seed {base_seed}: {coverage:?}");
    for (what, count) in [
        ("restarts", coverage.restarts),
        ("only continuations", coverage.only_continuations),
        ("waiting continuations", coverage.waiting_continuations),
        ("started continuations", coverage.started_continuations),
        ("stage results", coverage.started_with_stage_result),
        ("cancelled waiting continuations", coverage.cancelled_waiting),
        ("last siblings beside a cancel or a failure", coverage.last_sibling_too_late),
        ("stage results over the limit", coverage.over_stage_result),
        ("deferred aborts", coverage.deferred_aborts),
        ("succeeded roots", coverage.succeeded_roots),
    ] {
        assert!(count > 0, "no case reached {what}: {coverage:?}");
    }
}

/// Prints the seed of a failing case.
struct SeedReporter(u64);

impl Drop for SeedReporter {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("The seed {} failed. Set JOB_TREE_ROUND_BASE_SEED to it.", self.0);
        }
    }
}
