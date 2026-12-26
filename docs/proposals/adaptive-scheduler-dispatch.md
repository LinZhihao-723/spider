# Proposal: adaptive dispatch for the Spider scheduler

Status: proposal with a working prototype. The prototype is on branch [`scheduler-adaptive-dispatch`](https://github.com/LinZhihao-723/spider/tree/scheduler-adaptive-dispatch); an alternative for the core of the design is on branch [`scheduler-single-lock-experiment`](https://github.com/LinZhihao-723/spider/tree/scheduler-single-lock-experiment). Both are based on `fc50d33a`.

Sections 1 to 4 are enough to take the decisions. Section 5 explains the design, and the appendices hold the details for implementers.

## 1. Summary

**Problem.** `resource_group_round_robin` is configured by constants: a dispatch queue of 32 assignments, a 5 ms tick, and 10 ms polls. No set of constants works for all fleets. The shipped values dispatch about 2,400 tasks/s for one resource group, whether 16 or 1024 execution managers (EMs) are connected. A larger queue removes that limit, but a newly submitted job then waits behind everything already queued, for up to 2.7 s in our tests with 20 ms tasks.

**Proposal.** Add an opt-in policy, `adaptive_round_robin`, with four changes:

1. The order across resource groups and jobs is chosen when an EM asks for a task, not when the task is queued.
2. The queue is sized from the number of connected executors, and refills are started by events instead of a tick.
3. Storage answers one long poll as soon as anything is ready. Each response is acknowledged, so a lost response is sent again.
4. Storage announces failed and cancelled jobs, and the scheduler drops their tasks.

**Headline numbers.** Medians from the final benchmark. "Best static" is the best of three tunings of the current scheduler *for that row*; no single tuning is best in all rows.

| | Shipped defaults | Best static | Proposed (prototype) |
|---|---|---|---|
| A lone task, ready to dispatched, p50 | 10.6 ms | 4.01 ms | **0.35 ms** |
| A chain of 5 ms tasks, time relative to ideal | 2.39x | 1.64x | **1.06x** |
| First dispatch of a late job, 256 EMs, 20 ms tasks, p50 | 14.1 ms | 14.1 ms | **3.6 ms** |
| Tasks dispatched after their job was cancelled, about 5,000 buffered | 4,968 | 4,930 | **0** |
| Empty answers when 1.5 calls per EM arrive at once, 1024 EMs | 97.7% | 0% | 0% |
| Throughput, 1024 EMs, 0 ms tasks | 2,401/s | 305,021/s | 319,527/s |
| `nn` end-to-end test with real services, 16 EMs | 61.8 s | 11.7 s | 11.6 s |

**Where it does not win:**

- **Throughput and the `nn` test.** Raising only `dispatch_queue_capacity` to 4096 gives nearly all of that gain. The proposal is 2 to 5% faster at 1024 EMs with 0 ms tasks and equal elsewhere, and uses 9% more scheduler CPU in `nn` than that setting.
- **CPU when single tasks trickle in.** At 20,000 single tasks/s without network delay, it uses 129 us of scheduler CPU per task, against 83 us for a queue of 4096.
- **1 s tasks in lockstep** (all executors start their tasks at the same moment). A late job waits 889 ms at 1024 EMs, because no executor is free earlier. The shipped defaults need 16 ms, but only because they leave part of the fleet idle.
- **More than 256 jobs with work in one group.** The 257th job still starves.
- **The queue does drop below 1.5 x executors at times**, although no simultaneous call was turned away ([section 6.3](#63-targets-that-were-missed)).

**The main open question** is how to build change 1. The prototype follows the requirement that requests must not be serialized on a shared lock. A much smaller version with one lock performed about as well in our tests ([decision 1](#decision-1-lanes-without-a-shared-request-lock-or-a-queue-behind-one-lock)).

### Terms

| Term | Meaning |
|---|---|
| Executor | One task slot. An EM has one today, and may have several later. An executor has at most one request open. `E` is the number of connected executors. |
| General, pinned | A general EM takes tasks of any resource group. A pinned EM takes only tasks of its own group. |
| Buffered, queued | A buffered task is known to the core but cannot be taken by a request yet. A queued task has been published to the dispatch queue. |
| Lane | The queued tasks of one job. |
| Claim | The right to take one queued task of a group, but not a particular one. It is either *shared* (any executor may use it) or *reserved*. |
| Reserve | The claims of a group that only executors pinned to that group may use. |
| Hint | A token that wakes one general request. It says that some group has a shared claim, but not which. |
| Floor | The depth the queue should not fall below: 1.5 x executors. |
| Trigger, target | A refill starts when the depth is below the trigger (2.5x) and fills up to the target (2.75x). |
| Pass | One run of the core loop: apply what arrived, then refill the queue. |
| Late job | A job that arrives while older work keeps every executor busy. |

## 2. Decisions needed

| | Decision | Recommendation |
|---|---|---|
| 1 | Lanes without a shared request lock, or one queue behind a lock | The single lock, **if** the no-lock requirement can be relaxed. Otherwise lanes, in reduced form |
| 2 | Long poll or stream between storage and scheduler | Long poll |
| 3 | 256 jobs per group that take turns | Accept 256 for lanes. The single lock needs no limit |
| 4 | Fallback to the three old polls | Drop it |
| 5 | Is "1.5x" a guarantee for the queue or for the callers | For the callers. Then the adaptive headroom can go too |

### Decision 1: lanes without a shared request lock, or a queue behind one lock

The brief for this work was that requests must not be locked and serialized. The prototype meets it with lanes that the core fills in advance. We also built the simplest structure with the same policy: groups, jobs, and tasks behind one `std::sync::Mutex`, where each request rotates to the next group and job itself. Transport and termination are the same in both.

| | Lanes ([`adaptive_round_robin`](https://github.com/LinZhihao-723/spider/tree/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin)) | Single lock ([`single_lock_round_robin`](https://github.com/LinZhihao-723/spider/blob/3b3f5ec88a11e5ae7d0f287488ae0546b747c834/components/spider-scheduler/src/core_impl/single_lock_round_robin/mod.rs)) |
|---|---|---|
| Requests | Never take an exclusive lock to pop a task. They share up to two read locks. Requests that have to wait take the short internal lock of a tokio semaphore | Each request holds one lock while it picks its task |
| Code, without tests, comments, and blank lines | 2,106 lines, plus 199 for executor counting. Includes statistics and experiment switches | 481 lines, plus 118 shared with the lanes version |
| Parts that need care | Claims, reserve, hints, levels, wakeup signal, refill limits; correctness depends on memory ordering | Lock hold times; growth of the job map |
| When a request gets no task | The core has not published yet, or nothing is buffered | Nothing is buffered for that request |
| The 1.5x floor | Kept by levels, with short dips | No queue to keep filled: every buffered task can be taken at once |
| Job limit per group | 256 | None |
| Closed job or ended session | Checked again when a request wakes up | **Not checked again**: a task already handed to a waiting request is still dispatched |

Measured differences. In the other cases of the comparison the two are close, mostly with overlapping ranges.

| 1024 EMs, 0 ms tasks, one-task jobs arriving over 1.5 s (n=5) | Lanes | Single lock | FIFO without policy |
|---|---|---|---|
| Backlog of 1M tasks + 300,000 jobs: tasks/s | 304,610 [299,670, 312,626] | **328,203** [325,917, 331,580] | 330,080 |
| p99 / p99.9 / max of `NextTask`, ms | 10.8 / 14.9 / 31.1 | **9.68 / 13.6 / 22.8** | 9.28 / 13.4 / 28.1 |
| Backlog of 500,000 tasks + 500,000 jobs: tasks/s | **290,186** [287,845, 300,170] | 261,177 [259,591, 263,516] | 328,788 |
| p99 / p99.9 / max of `NextTask`, ms | 12.5 / 21.8 / 42.2 | **9.66 / 13.3 / 24.5** | 9.31 / 12.8 / 26.6 |

| Other cases | Lanes | Single lock |
|---|---|---|
| 1024 EMs, 0 ms tasks, tasks/s | 319,527 | 322,515 |
| Same, scheduler on 4 CPUs, tasks/s | 123,159 | 123,956 |
| Standing backlog of 1M tasks, 256 EMs, tasks/s | 271,321 [267,933, 276,800] | 261,658 [252,728, 266,114] |
| Late job behind 256 older jobs of its group, p50 | starved (over 20 s) | 23.1 ms |
| Empty answers in all burst cases | 0% | 0% |

**For lanes:** they meet the requirement as written, they are 11% faster in the case with the most jobs, and they drop a task whose job closes while a request wakes up. Contention on many-core or multi-socket machines was not measured for either version, and lanes depend less on it.

**For the single lock:** about a quarter of the code, no job limit, no executor counting, no floor that can be missed, and lower tail latency in the workload we designed to hurt a lock.

**Recommendation.** If the project owner is willing to relax the no-lock requirement, implement the single lock, on three conditions: check the job and session again after a request wakes up (two prototype tests are marked `#[ignore]` for this), test it in the `nn` test, and measure how long the lock is held after very many jobs close, because closed jobs are skipped while the lock is held. If the requirement stands, implement the lanes in the reduced form of [section 9](#9-implementation-plan). The first four PRs are the same either way.

### Decision 2: long poll or stream

Both were built. The scheduler side of the stream works against the benchmark's mock storage; the real storage service returns `UNIMPLEMENTED`.

| Median (n=3) | Round trip | Long poll | Stream |
|---|---|---|---|
| Lone task, p50 | 0 / 1 / 5 ms | 0.372 / 1.04 / 3.06 ms | 0.379 / 0.996 / 3.04 ms |
| Chain, time relative to ideal | 0 / 1 / 5 ms | 1.07 / 1.17 / 1.50 | 1.07 / 1.17 / 1.50 |
| 20,000 single tasks/s, p50 | 0 / 1 / 5 ms | 0.414 / 1.94 / 6.47 ms | 0.277 / 1.56 / 5.08 ms |
| Same, storage CPU per task | 0 / 1 / 5 ms | 19.1 / 9.5 / 3.58 us | 78.2 / 36.9 / 30.1 us |

**Recommendation: long poll.** The stream only helps when tasks arrive one by one at a high rate, by 0.14 to 1.4 ms, and costs storage 4 to 8 times the CPU per task. The message format allows a stream later.

### Decision 3: a job limit of 256

At most `active_job_list_capacity` jobs with buffered tasks take turns in each group. The default is 16 today and 256 in the prototype. The limit bounds the time of a refill, which visits every active lane.

- With 16, a late job starves behind 16 older jobs. With 256, it starts after 2.8 ms behind 16 older jobs and 3.4 ms behind 32, but starves behind 256.
- With 512, it starts after 12.6 ms [3.65, 14.6] behind 256 older jobs. We measured nothing else at 512.
- A higher limit changes behavior: 17 to 256 jobs of a group now share the fleet. Each starts sooner, but may finish later. If 16 was chosen to finish jobs early, keep it.

**Recommendation:** 256 for lanes, configurable and documented. Not needed with the single lock.

### Decision 4: drop the legacy fallback

The prototype falls back to the three old polls if storage lacks the new RPC. It works, but loses most of the benefit: a lone task takes 5.71 instead of 0.37 ms, a chain 1.9x instead of 1.07x, and terminations do not arrive. It also keeps a second code path with weaker guarantees, since a lost response cannot be sent again.

**Recommendation: drop it** and fail at startup with an error that names the required storage version. This requires that storage is always upgraded before, or together with, the scheduler.

### Decision 5: what "1.5x" guarantees

In the burst tests, the queue was not always at 1.5x when a refill started, but every call got a task. The prototype has one mechanism only for the stricter reading, the *adaptive headroom* ([section 5.4](#54-keeping-refills-short)). Without it, throughput changes by less than 2% and still no call is turned away, but the queue ran empty at 1024 EMs with 0 ms tasks.

**Recommendation:** define the requirement by its effect, "all executors polling at once get a task while enough tasks are buffered", test exactly that, and drop the headroom.

## 3. What is wrong today

Numbers are medians for the unmodified scheduler at `fc50d33a`. `cap32` is the shipped configuration, `cap4096` changes only the queue capacity to 4096, and `tuned` uses a queue of 1024, 1 ms ticks, 1 ms polls, and 256 active jobs.

**1. Static parameters.** All limits are [constants in the configuration](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/resource_group_round_robin/mod.rs#L91-L108), and the [Helm chart ships them](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/tools/deployment/spider-helm/values.yaml#L78-L87). Each tuning fails somewhere:

| | `cap32` | `tuned` | `cap4096` |
|---|---|---|---|
| Throughput, 1024 EMs, 0 ms tasks | **2,401/s** | 254,984/s | 305,021/s |
| Late job, 16 EMs, 20 ms tasks | 34.5 ms | **688 ms** | **2,744 ms** |
| Idle storage polls | 208/s | **727/s** | 210/s |

**2. Queue size.** Tasks enter a FIFO queue in their final order. A deep queue therefore delays every later job, and a short one starves the fleet.

- Capacity is [shared by all groups](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/resource_group_round_robin/implementation.rs#L456-L461), and a group is [refused once its queue is as long as the free space](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/resource_group_round_robin/scheduling_state.rs#L192-L195). A single group can thus use only half: 16 entries at capacity 32.
- With `cap32`, 97% of the calls come back empty when 1024 EMs poll at once.
- With 64 groups and 64 EMs pinned to one of them, 56% of their calls come back empty even with `cap4096`. The capacity is split evenly between groups, however many EMs depend on one of them.

**3. Fixed tick.** The core [sleeps for the rest of each 5 ms tick](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/resource_group_round_robin/implementation.rs#L132-L158) even if the queue is empty and requests are waiting. With `cap32`, a single group gets at most 16 tasks per tick, or 3,200 per second. We measured about 2,400. With 5 ms tasks, 1024 EMs are 98.5% idle.

**4. Fixed poll interval.** Storage [collects entries until the full wait has passed](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-storage/src/inbound_queue.rs#L295-L320) unless the requested maximum is reached, and the scheduler [waits for all three polls](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/inbound_queue_reader.rs#L174-L211) before it uses any result. Each newly ready task pays for this. A lone task takes 10.6 ms (p50), and a chain of 5 ms tasks takes 2.39x its ideal time. An idle scheduler polls 208 times per second.

**5. Termination is not propagated.** When a job fails or is cancelled, the committer [updates the cache and nothing else](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-storage/src/state/tree_committer/round.rs#L220-L229). The scheduler learns about it only if the job has a cleanup task. Without one, 4,968 of about 5,000 buffered tasks were still dispatched. With one, only the queued tasks leak: 9 with `cap32` and 1,024 with `cap4096`.

**Also found:**

- **A backlog of 1M tasks stops the scheduler** (3 of 3 runs). It [requests up to 1,048,576 tasks in one response](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/resource_group_round_robin/implementation.rs#L598-L621), which exceeds the default gRPC decoding limit: `found 11983495 bytes, the limit is: 4194304 bytes`. The scheduler then exits.
- **`RUST_LOG=info`, the shipped level, limits dispatch to 47,137 tasks/s**, because [every dispatch is logged](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/service.rs#L111-L118).
- **A 17th job in a group starves** while 16 older ones have work, as in decision 3.

**What the measurements do not confirm: lock contention.** On 4 CPUs, `cap4096` reaches 123,470 tasks/s at 32.3 us of CPU per task. A FIFO queue without any policy behind the same gRPC service (`null`) reaches 121,938 at 32.8 us. With all 32 threads, `cap4096` reaches 93% of `null` at 1024 EMs (305,021 against 329,183 tasks/s). Contention could be part of that gap, but we took no lock profile, and all policies come close to the same limit, which is probably gRPC. Speed is therefore not a reason for a lock-free design.

## 4. Requirements

1. **The dispatch queue holds at least 1.5 x executors, so that all executors polling at once get something.** This applies as long as enough tasks are buffered, and separately to pinned EMs.
2. The queue follows the number of connected executors without tuning.
3. The core reacts to events, with no lost wakeup and no redundant ones.
4. A ready task reaches the scheduler without waiting for a poll interval, and a lost response loses no task.
5. The tasks of a terminated job leave the scheduler promptly.
6. Requests are not serialized on a shared lock ([decision 1](#decision-1-lanes-without-a-shared-request-lock-or-a-queue-behind-one-lock) asks whether to keep this).
7. Fair rotation over groups, then jobs, as today. A late job is served promptly however deep the queue is.
8. Each ready task is dispatched exactly once while the scheduler, storage, and EMs are healthy. Duplicates after a restart are tolerated, as today.
9. An EM may run several executors. The heartbeat therefore carries `num_executors`.

Not in scope: weights and priorities, preemption of running tasks, and several active schedulers.

## 5. Design

This section describes the prototype as built, with lanes. [Section 5.9](#59-what-changes-with-the-single-lock) lists what falls away with the single lock. Constants are in [appendix B](#appendix-b-configuration).

**Current flow.** Two fixed waits, and an order that is fixed when a task enters the queue:

```mermaid
flowchart LR
    ST[("Storage<br/>3 ready lanes")] -- "3 polls,<br/>each waits 10 ms" --> CORE["Core<br/>one tick every 5 ms"]
    CORE -- "order fixed here,<br/>32 assignments at most" --> Q["FIFO queues<br/>and hint channel"]
    Q --> EM["EMs"]
```

**Proposed flow.** Events instead of waits, and an order that is fixed when an EM asks:

```mermaid
flowchart LR
    ST[("Storage<br/>3 ready lanes,<br/>1 termination lane")] -- "one long poll,<br/>answered on the first entry" --> LINK["Inbound link"]
    LINK -- "acknowledged with<br/>the next poll" --> ST
    LINK --> CORE["Core<br/>buffers tasks, refills lanes"]
    CORE -- "2.5 to 2.75 x executors" --> LANES["One lane per job"]
    LANES -- "order chosen here:<br/>next group, next job" --> EM["EMs"]
    EM -- "depth below trigger,<br/>or request waiting" --> CORE
    EM -- "num_executors" --> FLEET["Executor count"]
    FLEET --> CORE
```

### 5.1 Ordering at dequeue

The core publishes tasks into one lane per job ([`JobLane`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/dispatch_queue.rs#L30-L34)). The request decides which lane is next:

1. A general request takes a hint, then a ticket from an atomic group counter. `ticket % number of groups` selects the group.
2. It takes one shared claim of that group. If the group has none, it draws a **new** ticket instead of moving to the neighbor, so the neighbor does not get a double share. After one round of tickets it scans all groups once ([`take_any`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/dispatch_queue.rs#L389-L404)).
3. Inside the group, commit and cleanup tasks go first. Otherwise, a second counter selects the lane in the same way ([`pop_from_lanes`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/dispatch_queue.rs#L456-L482)).
4. It checks that the job is still open and that the session is current. If not, it drops the task and starts again.

A pinned request goes directly to its own group and continues with step 3. The lists of groups and lanes are behind read locks, which the core locks for writing only to swap a list.

The lane of a late job joins the rotation in the pass that receives it. With `R` groups that have work and `J` such jobs in its group, the job is served after about `R x J` dispatches. **The depth of the queue does not appear in this bound.** Rotation is exact while the set of lanes is stable; adding or removing a lane shifts it once.

Turning only this off (one FIFO lane per group, n=3) shows what the floor would otherwise cost a late job:

| Late job in the same group, first dispatch p50 | Lanes | FIFO |
|---|---|---|
| 256 EMs, 20 ms tasks | 1.46 ms | 57.9 ms |
| 1024 EMs, 20 ms tasks | 1.35 ms | 59.1 ms |
| 256 EMs, 1 s tasks, spread | 7.04 ms | 2,729 ms |

### 5.2 Floor, trigger, and target

For `E` executors ([`levels.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/levels.rs#L24-L32)):

```text
floor   = ceil(1.5 * E)
trigger = floor + E                 # 2.5 E: a refill starts below this
target  = trigger + ceil(E / 4)     # 2.75 E: a refill stops here
```

```mermaid
flowchart TB
    T["Target 2.75 E = 2,816<br/>refills stop here"] --> G["Trigger 2.5 E = 2,560<br/>refills start below this"]
    G -- "E = 1,024 entries: covers one poll of the whole fleet during a refill" --> F["Floor 1.5 E = 1,536<br/>the queue should not fall below this"]
    F --> Z["Empty = 0"]
```

*Levels for 1024 executors.*

**Why refills start above the floor.** If they started at 1.5x, the queue would be below 1.5x during every refill. An executor has at most one request open, so one poll of the whole fleet removes at most `E` entries. Starting at `floor + E` leaves the full floor even if all executors poll just before the refill. The extra quarter means one refill per `E / 4` dispatches instead of one per dispatch.

A burst of 1.5 calls per executor removes more than `E`, so it can take the queue below the floor by up to 0.5 `E` by construction. The callers are still served.

### 5.3 Pinned executors

A pinned executor can only take tasks of its own group, and general executors could drain that group first. The levels are therefore computed separately for the general executors and for the pinned executors of each group, and claims are split accordingly:

| Claim | Who may use it | Depth |
|---|---|---|
| Reserved, per group | Executors pinned to the group | Levels for that group's pinned executors |
| Shared, per group | Everyone | All groups with work together hold the levels for the general executors |

- A pinned request uses the reserve first, then shared claims. A general request uses only shared claims.
- A claim is not tied to a task, so the core can [move capacity between the two](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L827-L845) without touching the lanes.
- If a group has too few tasks to fill its reserve, the [shortfall](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L811-L824) is added to the shared part. The total therefore still covers all executors.
- When nothing is buffered for a group, its reserve is [released to general executors](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L849-L860), except for pinned requests that already wait.

Without the reserve, 31 to 57% of the pinned calls come back empty with 64 groups (all pinned EMs in one of them). With 4 groups there is no difference.

### 5.4 Keeping refills short

A refill must not take so long that the queue runs dry meanwhile. These mechanisms are not visible to users, but they are most of the complexity of the [core](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs):

- **Lane share.** Each job keeps an equal share of its group's target queued, at least 2 tasks. A new job gets its share at once, even if that exceeds the target for a while.
- **Promotion limits.** Jobs that do not take turns yet are *pending*. A refill [promotes](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L673-L706) only some of them, and at most 16,384 small jobs (up to 64 tasks) take turns over all groups. The 256-job limit is not hard: if the active jobs cannot fill the queue, more are promoted.
- **Refills while an update is applied.** One batch can contain 8,192 one-task jobs. The core [refills between entries](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L575-L588) if needed, 0.2 to 1 ms apart, and yields after each such refill.
- **Adaptive headroom.** If refills start late compared to how fast the queue is emptied, [trigger and target rise](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/levels.rs#L81-L97) by up to 16 entries per executor and decay again. The floor does not move.

### 5.5 Wakeup without lost or redundant notifications

The core [waits](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L263-L303) for cancellation, an inbound update, a rescheduled task, or its [signal](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/fleet.rs#L23-L65). A request raises the signal when:

- it takes a claim and the depth is then below the trigger,
- it pops a task and the lane is then below half its share, or
- it has to wait and the core has work.

A change in the number of executors raises it as well.

The signal is a `tokio::sync::Notify` behind an *armed* flag:

- **No redundant wakeup.** The first request that needs a refill clears the flag and notifies. All others find it cleared and do nothing, until the core arms it again at the start of the next refill.
- **No lost wakeup.** A request changes the state first (takes a claim or counts itself as waiting), then reads the flag. The core sets the flag first, then reads the state. With sequentially consistent fences between the two steps, at least one side sees the other. If the flag is already cleared, a refill that has not sampled the state yet is still due.
- **Safety net.** The core runs after 100 ms even if nothing wakes it.

General requests wait on the hint semaphore, pinned ones on their group's reserve. A cancelled request returns its permit. [Appendix C](#appendix-c-correctness) has the full argument.

### 5.6 Counting executors

- `HeartbeatRequest` gets `optional uint32 num_executors`. An absent value counts as 1.
- The [`FleetTracker`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/fleet.rs#L69-L71) counts general executors and pinned executors per group. An EM is added by its first request or heartbeat, and removed when it shuts down or is declared dead.
- The heartbeat does not name the resource group. An EM counts as general until its first `NextTask`.
- A crashed EM is counted until it is declared dead, 30 s by default. The queue is only deeper during that time.

**Nothing sends `num_executors` in this prototype.** An execution manager that runs several executors is developed separately on branch [`em-process-pool`](https://github.com/LinZhihao-723/spider/tree/em-process-pool).

### 5.7 Transport from storage

**One long poll for everything.** `PollInbound` covers the cleanup, commit, and ready lanes and the new termination lane. Storage [answers as soon as one of them has an entry](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/state/service/state.rs#L866-L904), or with an empty batch after `wait_ms`. A batch holds at most 8,192 tasks and 4,096 terminated jobs, far below the gRPC limit. `max_ready` limits only regular tasks, so the other kinds arrive even if the scheduler's buffer is full.

**Acknowledgement.** Each non-empty batch has a sequence number. Storage keeps the last batch until a later poll acknowledges it with `acked_seq`, and otherwise sends the same batch again. Nothing is removed from the lanes while a poll waits.

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant T as Storage
    S->>T: PollInbound(acked_seq=6)
    Note over T: waits until an entry arrives
    T--xS: batch seq=7 (response lost)
    S->>T: PollInbound(acked_seq=6)
    T->>S: batch seq=7 (same content)
    S->>T: PollInbound(acked_seq=7)
    Note over T: drops batch 7, waits for the next entry
```

**Fencing.** Storage remembers in an [`InboundSlot`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/state/service/inbound_slot.rs) which scheduler owns the polls:

- A poll from an older scheduler ID fails with `FAILED_PRECONDITION`, which stops that scheduler.
- A newer poll of the same scheduler ends the older one with `ABORTED`, so an abandoned poll cannot take a batch.
- When the owner changes, by registration or by the first poll of a newer scheduler, storage sends all ready tasks again. This reuses the resend that `register_scheduler` has today.

**On the scheduler side**, the [`InboundLink`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/inbound_link.rs#L106-L149) runs in its own task and passes updates to the core. Transport errors are retried with a backoff of 10 ms to 1 s, and become fatal after 30 s without a response. The poll uses its own connection with a connect timeout and HTTP/2 keepalive, so a connection that has gone silent is replaced.

### 5.8 Termination

- The committer [announces](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/state/tree_committer/round.rs#L221-L236) each job that becomes `Failed` or `Cancelled`. `Succeeded` leaves nothing to drop.
- The termination lane holds 65,536 job IDs and drops the oldest when full, so it never blocks the committer. Terminations are only hints: a lost one costs dispatches that storage rejects.
- The core [closes the job](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L219-L253): it drops the buffered tasks, takes back the queued ones, and marks the lane closed. A request that already popped a task sees the mark and tries again.
- A *tombstone* remembers the job for 300 s after it was last needed, so that entries that arrive late do not bring it back. A commit or cleanup task closes the job in the same way, and is then dispatched itself.

Tasks that already run are not interrupted.

### 5.9 What changes with the single lock

Sections 5.1 to 5.6 are replaced by one structure: a ring of groups, a ring of jobs per group, a queue of tasks per job, and a list of waiting requests, all behind one mutex. A request takes the next task directly. If there is none, it registers itself, and the core hands it the next task that arrives. The core only applies updates. Transport, termination, and tombstones stay as described, without the closed mark on lanes. The scheduler then no longer needs `num_executors`.

### 5.10 Issues, fixes, and evidence

| Issue | Fix | Evidence: with the fix, against without it |
|---|---|---|
| 1. Static parameters | Levels follow the executor count | Fixed queue of 32: 69.9% empty answers at 1.5 calls per EM and 1024 EMs, 10% less throughput. Fixed at 1024: 3.03% empty. Following the fleet: 0% |
| 2. Queue size | Order chosen at dequeue, reserve for pinned EMs | Late job, 256 EMs: 1.46 against 57.9 ms (FIFO). Pinned calls, 64 groups: 0% against 30.7% empty (no reserve) |
| 3. Fixed tick | Event-driven refills | Against a 5 ms tick: lone task 0.37 against 3.44 ms, chain 1.07x against 1.64x, 256 EMs with 0 ms tasks 287,833 against 187,579 tasks/s. No difference in throughput at 1024 EMs |
| 4. Fixed poll | `PollInbound` | Against the old polls: lone task 0.37 against 5.71 ms, chain 1.07x against 1.90x, idle polls 1 against 259 per second |
| 5. Termination | Termination lane, `close_job` | 1 [0, 1] against 4,954 tasks dispatched after cancellation |
| Crash at 1M tasks | Batches of at most 8,192 tasks | Completes in 3 of 3 runs. The current scheduler exits in 3 of 3 |
| Logging | Per-request events at `debug` | Current policy at `info`: 316,522 against 47,137 tasks/s |

### 5.11 What goes beyond the original request

These parts were added to the original request:

| Addition | Why | Needed? |
|---|---|---|
| Order chosen at dequeue | Makes a 1.5x queue affordable for late jobs | Yes |
| Levels and reserve per group | "All executors get something" includes pinned ones | Yes, for lanes |
| Acknowledgement, fencing, retries, own connection | An early answer must not lose tasks | Yes |
| Core also wakes on inbound updates and reschedules | Otherwise an early answer waits for a tick | Yes |
| Bounded batches | Fixes the crash at 1M tasks | Yes |
| Per-request events at `debug` | The shipped log level was the next limit | Yes, as a separate PR |
| 256 instead of 16 jobs that take turns | A 17th job starved | [Decision 3](#decision-3-a-job-limit-of-256) |
| Promotion limits, refills during updates | One-task jobs in large numbers | Yes for lanes, but should be simplified |
| Adaptive headroom | Keeps the queue from running empty with 0 ms tasks | No ([decision 5](#decision-5-what-15x-guarantees)) |
| Legacy fallback, statistics, experiment switches | Comparison and measurement | No |

## 6. Results

**Method.** The harness starts a real scheduler binary and connects it over gRPC to mock storage and mock EMs. All variants of a case ran back to back in rotating order, one run at a time. Cells are medians, with `[min, max]` where the spread matters. n = 3, or 5 for the late-job and lone-task rows of 6.1, bursts, one-task jobs (decision 1), 4 CPUs, logging, and `nn`. Each harness run checks that every task is dispatched exactly once: this held in all of the 1,924 runs (417 million dispatches), except the 3 in which the current scheduler exits on the 1M backlog. Full tables: [`results/final`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler-bench/results/final/README.md).

**Caveats.**

- One machine: a Ryzen 9 9950X3D with 32 threads, WSL2, no real network. Harness and scheduler share the CPUs. With 0 ms tasks at 1024 EMs, the harness and gRPC are close to their limit.
- The clock of the VM ran at 0.90 to 1.05x real time during the main comparison. Throughput is corrected (except in the row with only pinned EMs), durations are not. Compare numbers within a table, not between tables. This is why the ablations in section 5 show slightly different values for the same prototype.
- `null` is a FIFO queue without any policy inside the harness. It shows roughly the limit of the setup, although some policies are faster at 256 EMs.

### 6.1 Against each static tuning

| | `cap32` (shipped) | `tuned` | `cap4096` | Lanes | Single lock |
|---|---|---|---|---|---|
| Lone task, p50 ms | 10.6 | 4.01 | 10.8 | 0.346 | 0.357 |
| Lone task, p99 ms | 20.1 | 6.59 | 18.7 | 0.605 | 0.629 |
| Chain of 5 ms tasks, relative to ideal | 2.39x | 1.64x | 2.44x | 1.06x | 1.06x |
| Rounds of 64 tasks, relative to ideal | 5.69x | 1.68x | 2.47x | 1.10x | 1.10x |
| Late job, 16 EMs, 20 ms tasks, p50 ms | 34.5 | 688 | 2,744 | 6.68 [5.64, 14.1] | 4.71 [2.59, 14] |
| Late job, 256 EMs, 20 ms tasks, p50 ms | 14.1 [4.78, 17.3] | 46.2 | 181 | 3.55 [2.29, 4.78] | 5.17 [2.28, 6.16] |
| Late job, 1024 EMs, 20 ms tasks, p50 ms | 12.8 | 13.8 | 51 | 1.46 [0.625, 6.8] | 1.63 [0.881, 3.32] |
| Late job, 256 EMs, 1 s tasks, spread, p50 ms | 63.2 | 2,007 | 8,017 | 4.94 [2.44, 21.7] | 9.96 [6.36, 10.4] |
| Late job, 256 EMs, 1 s tasks, lockstep, p50 ms | 843 | 2,891 | 8,902 | 889 | 894 |
| Late job, 1024 EMs, 1 s tasks, lockstep, p50 ms | **16.3** | 888 | 2,890 | 889 | 885 |
| Dispatched after cancellation, no cleanup task | 4,968 | 4,930 | 4,962 | 0 | 0 |
| Idle, 1024 EMs: scheduler CPU, ms/s | 142 | 230 | 140 | 110 | 110 |
| 20,000 single tasks/s: p50 ms | 9,814 | 3.96 | 13.1 | 0.373 | 0.383 |
| Same: scheduler CPU per task, us | not comparable | **74.8** | 83 | 129 | 129 |

*Spread* is the opposite of lockstep: executors start their tasks at different moments. `cap32` cannot keep up with 20,000 tasks/s, so its CPU per task is not comparable. With a 1 ms round trip to storage, the CPU per task of the lanes falls to 67.8 us, against 82.3 us for `cap4096`.

### 6.2 Throughput and simultaneous calls

| Tasks per second | `cap32` | `tuned` | `cap4096` | Lanes | Single lock | `null` |
|---|---|---|---|---|---|---|
| 16 EMs, 0 ms | 2,389 | 70,520 | 72,241 | 71,436 | 71,256 | 70,544 |
| 256 EMs, 0 ms | 2,390 | 231,879 | 275,747 | 276,656 | 272,288 | 251,033 |
| 1024 EMs, 0 ms | 2,401 | 254,984 | 305,021 | 319,527 | 322,515 | 329,183 |
| 1024 EMs, 5 ms | 2,383 | 132,373 | 132,423 | 132,085 | 132,425 | 132,452 |
| 1024 EMs, 0 ms, scheduler on 4 CPUs | - | - | 123,470 | 123,159 | 123,956 | 121,938 |
| 64 EMs, all pinned to one of 4 groups with work, 20 ms | 664 | 2,991 | 2,981 | 2,974 | 2,973 | - |

| Calls without a task when all call at once | `cap32` | `tuned` | `cap4096` | Lanes | Single lock |
|---|---|---|---|---|---|
| 1.0 per EM, 1024 EMs | 97% | 2.79% | 0% | 0% | 0% |
| 1.5 per EM, 1024 EMs | 97.7% | 10.7% | 0% | 0% | 0% |
| 1.5 per EM, 1024 EMs, one-task jobs | 97.6% | 10.1% | 0% | 0% | 0% |
| Pinned calls: 192 general EMs, 64 pinned to one of 64 groups | 99.8% | 79.4% | 56.2% | 0% | 0% |
| Pinned calls: 768 general EMs, 256 pinned to one of 64 groups | 99.9% | 90.9% | 86.1% | 0% | 0% |

For both new versions, the worst single round was also 0% in every run (200 rounds per run).

**`nn` end-to-end test** (real storage and EMs, MariaDB, 16 EMs):

| | `cap32` | `cap4096` | Lanes |
|---|---|---|---|
| Test duration | 61.8 s [61.7, 61.9] | 11.7 s [11.5, 11.8] | 11.6 s [11.6, 11.8] |
| Scheduler CPU | 25.3 s | 21.1 s | 22.9 s |

The single lock was not run in this test. **The gain comes from the queue size**, and `cap4096` gets all of it.

**The logging gain is separate from the policy** (1024 EMs, 0 ms tasks, `RUST_LOG=info`): 47,137 tasks/s for the current binary with `cap4096`, 316,522 for the *same policy* in the binary with quieter logging, and 325,258 for the lanes.

### 6.3 Targets that were missed

The targets were set before the final runs. The prototype missed these:

| Target | Measured |
|---|---|
| The queue never falls below 1.5 x executors with 0 ms tasks | Lowest margin -12 [-24, 2] entries at 16 EMs (floor 24) and -30 [-96, -17] at 64 EMs (floor 96). The queue was empty once in each case. At 256 and 1024 EMs it stayed above the floor |
| Late job starts within 5 ms at 16 EMs, 20 ms tasks | 6.68 ms in lockstep, 5.95 ms spread. The job is next in line and waits for an executor. The other fleet sizes pass |
| Late job starts within 50 ms, 256 EMs, 1 s tasks | 4.94 ms spread, but 889 ms in lockstep |
| Single-task jobs start within 5 ms at 16 EMs, before the fleet grows to 1024 | 7.51 ms [3.95, 7.64]. After shrinking back to 16: 3.41 ms |

The queue also fell below the floor, by up to 16% of it, in bursts of 1.5 calls per EM. It was found empty once more while hundreds of thousands of one-task jobs arrived. No call was turned away in any burst run.

### 6.4 Not covered

Several machines or a real network; real services with more than 16 EMs or with pinned EMs; multi-socket hosts; CPUs other than x86, which matters for the memory ordering of the lanes; the single lock in `nn`. We did not profile the core, so two causes remain open: why passes become slow while many jobs arrive, and why the queue ran empty at 16 and 64 EMs.

## 7. Known limitations

**Accepted by the project owner for now: fairness counts dispatches, not executor time.** Two jobs that take turns get the same number of dispatches. If one has 10 ms tasks and the other 1 s tasks, the first holds only `10 / (10 + 1000)`, about 1%, of the executors. This is arithmetic, not a measurement. The current policy behaves the same way. A possible later improvement is to prefer the group, and then the job, with the fewest outstanding assignments.

Pinned dispatches show the same effect between groups: they are not charged to their group. With 64 EMs pinned to one of four groups and 192 general EMs, that group gets 43.7% of all dispatches instead of 25%. The current policy with a deep queue gives 43.3%.

| Limitation | Measured | Applies to |
|---|---|---|
| At most 256 jobs per group take turns | A late job behind 256 older ones starves in every run | Lanes |
| Passes become slow while many jobs arrive | 2 to 5 passes per 100 ms instead of about 100, with refills in between. Maximum `NextTask` latency 42.2 ms with 500,000 one-task jobs, against 24.5 ms for the single lock | Lanes |
| The queue can fall below the floor | See [section 6.3](#63-targets-that-were-missed) | Lanes |
| More CPU for a trickle of single tasks, since each poll returns only a few | 129 against 83 us per task and about 4,000 polls/s, without network delay | Both |
| More scheduler CPU than a deep static queue in `nn` | 22.9 against 21.1 s | Lanes; single lock not run |
| A task handed to a waiting request is dispatched even if its job closes first | 0 [0, 7] tasks after a cancellation with a cleanup task. Lanes showed 0 [0, 0], and 3 [1, 10] in another block | Single lock |
| No preemption | A late job waits for the first executor to finish: 889 ms with 1 s tasks in lockstep | Both |
| Storage's ready lane is one FIFO for all jobs | Not measured. A job behind more than 1,048,576 undispatched tasks waits in storage | Both, as today |
| If an EM disconnects between dequeue and `assign`, the assignment is not tracked | Not measured. [Same window as today](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/service.rs#L96-L121) | Both, as today |
| One active scheduler | The newest wins and the older one exits. If the older one is restarted, it registers again and replaces the newer one | Both |

## 8. Alternatives considered

| Alternative | Why not |
|---|---|
| **Only change the configuration** (queue of 4096) | Gets all of the `nn` gain today and is a reasonable stopgap where late jobs do not matter. Late jobs wait 48 to 2,746 ms with 20 ms tasks, polls and terminations are unchanged, and a 1M backlog still stops the scheduler |
| **Queue behind one lock** | Open: [decision 1](#decision-1-lanes-without-a-shared-request-lock-or-a-queue-behind-one-lock) |
| **FIFO queue that follows the fleet** | Simplest way to keep the floor, but a late job waits about 60 ms with 20 ms tasks and 2.7 to 2.9 s with 1 s tasks ([section 5.1](#51-ordering-at-dequeue)) |
| **Faster ticks** | `tuned` uses 1 ms ticks and polls: 727 idle polls/s and 4.01 ms for a lone task |
| **Shorter waits after an empty poll** | Not needed once storage answers on the first entry. A longer wait then only reduces idle load |
| **Stream from storage** | [Decision 2](#decision-2-long-poll-or-stream) |
| **Several cores that decide in parallel** | Not built. No measurement shows that making decisions is the bottleneck |

Related systems support the main choices:

- **Queue depth.** Dask sends `ceil(factor x threads)` root tasks to a worker, with a default factor of 1.1, and says that values above 2.0 usually have little benefit ([scheduling policies](https://distributed.dask.org/en/stable/scheduling-policies.html)). Ray limits pending lease requests by the number of nodes ([source](https://raw.githubusercontent.com/ray-project/ray/master/src/ray/common/ray_config_def.h)).
- **Late decisions.** Sparrow assigns a task only when a worker is ready, because queue length predicts waiting time poorly ([paper](https://people.eecs.berkeley.edu/~matei/papers/2013/sosp_sparrow.pdf)).
- **Long poll.** Kafka ([configuration](https://kafka.apache.org/31/configuration/consumer-configs/)) and SQS ([long polling](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-short-and-long-polling.html)) answer a long poll as soon as data is available. The gRPC guide advises streams only for a substantial benefit ([performance](https://grpc.io/docs/guides/performance/)).
- **Wakeup.** io_uring's kernel poller uses the same pattern: it sets a flag when it sleeps, and producers notify only then ([manual](https://man7.org/linux/man-pages/man2/io_uring_setup.2.html)).

## 9. Implementation plan

Each PR is useful, or at least harmless, on its own. The current policies stay the default until PR 7.

| # | PR | Scope | Tests | Value alone |
|---|---|---|---|---|
| 1 | fix(spider-scheduler): Limit the entries of one inbound poll so that its response fits the gRPC decoding limit. | Cap `max_items` at 65,536 in the shared inbound reader. Not in the prototype, which only caps its own polls | A backlog above the cap arrives over several polls; the largest response stays below 4 MiB | Fixes the crash at 1M tasks for the current policies |
| 2 | refactor(spider-scheduler): Log per-request events at the debug level. | Five log calls | Existing suite | 47,137 to 316,522 tasks/s at `info`, once the queue is deep enough. Operators lose per-request lines at `info` |
| 3 | feat(spider-storage): Add `PollInbound`, an acknowledged long poll over all inbound lanes. | RPC, `InboundSlot`, resend when the owner changes. No stream. Field 3 of `InboundBatch` stays reserved until PR 6 | [`inbound_tests.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/state/service/inbound_tests.rs) without the termination cases, and the gRPC test | Additive; no effect until PR 5 |
| 4 | feat(spider-scheduler): Add the inbound link over `PollInbound`. | Client method, own connection, retries. No legacy fallback: a missing RPC is a fatal error | Tests in [`inbound_link.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/inbound_link.rs) and [`storage_client/grpc.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/storage_client/grpc.rs), plus one against the real storage service | Error handling is reviewed by itself |
| 5 | feat(spider-scheduler): Add the `adaptive_round_robin` policy. | Opt-in. Depends on decision 1, see below | [Appendix D](#appendix-d-tests-to-carry-over) | No tuning, late jobs and lone tasks served in milliseconds. Rollback by configuration |
| 6 | feat(spider-scheduler,spider-storage): Stop dispatching tasks of failed and cancelled jobs. | Termination lane, announcement in the committer, `terminated_job_ids`, closing jobs in the policy | Only `Failed` and `Cancelled` announce, once; a full lane does not block; a full buffer still receives terminations | 4,954 to 1 wasted dispatches in our test |
| 7 | feat(deployment)!: Make `adaptive_round_robin` the default scheduler policy. | Helm, Compose, and configuration docs, after a trial with real workloads | End-to-end jobs on the new default, including a restart of storage and of the scheduler | Everyone gets it; old policies stay selectable |
| 8 | refactor(spider-scheduler,spider-storage)!: Remove the old policies and the three polls. | One release later | Remaining suites | One inbound path to maintain |

PRs 1 and 2 do not depend on any decision and can start now. The benchmark harness is optional. If it is merged, keep the workloads and the exactly-once check, and drop the stream mock, the experiment variants, and the raw results.

**PR 5 with the single lock** is one PR: the queue, tombstones, and a small event loop. It must also check the job and session after a request wakes up. A name that does not mention "adaptive" would fit better.

**PR 5 with lanes** should be split:

- 5a: `CoreSignal`, the executor count, and the dispatch queue with claims and hints, not yet used.
- 5b: the core with levels, reserve, lane share, and promotion limits, as an opt-in policy.
- 5c: the `num_executors` field, together with the EM change that sends it.

### What to keep from the prototype

| Part | Lanes | Single lock | Reason |
|---|---|---|---|
| `PollInbound`, acknowledgement, fencing, own connection | Keep | Keep | Lone tasks and chains; no lost batches |
| Termination lane, tombstones | Keep | Keep | 4,954 to 1 wasted dispatches |
| Bitmap set for buffered task indices | Keep | Keep | Small and isolated; avoids growing a large hash set |
| Lanes, claims, hints | Keep | Drop | Late jobs |
| Levels, reserve, executor count | Keep | Drop | Empty answers |
| Wakeup signal | Simplify | Drop | `Notify` already merges wakeups. Measure whether the armed flag is worth it |
| Promotion limits | Simplify | Drop | The cause is that a refill visits every active lane. A list of only the lanes that need tasks would remove most of the rules |
| Refills while an update is applied | Simplify | Drop | Try smaller batches first, for example 1,024 entries |
| Fencing of schedulers that never registered here | Simplify | Simplify | Rejecting them and registering again would remove one of two resend paths. Not prototyped |
| Statistics | Simplify | Drop | Keep depth and executor count at `debug` |
| Adaptive headroom | Drop | Drop | No effect that a caller notices |
| Publishing claims in steps of 256, reuse of lanes, sharded job maps, preallocated job table | Drop | Drop, but keep the preallocated job map | No test or benchmark shows a benefit for the lanes. With one lock, growing the map would block all requests; the memory use of the preallocated map was not measured |
| Stream, legacy fallback, experiment switches, ticking core | Drop | Drop | Served the comparison |

The combination of simplifications has not been built or measured. Repeat the burst, late-job, and one-task-job cases after them.

---

## Appendix A: Protocol messages

[`storage.proto`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-proto/storage/storage.proto), in `InboundQueueService`. The prototype also defines `StreamInbound` and `InboundControl`, which are not part of the proposal.

```proto
rpc PollInbound(PollInboundRequest) returns (InboundBatch);

message PollInboundRequest {
  uint64 scheduler_id = 1;
  uint64 session_id = 2;
  uint64 acked_seq = 3;
  uint64 max_ready = 4;
  uint64 wait_ms = 5;
}

message InboundBatch {
  uint64 session_id = 1;
  uint64 seq = 2;
  repeated uint64 terminated_job_ids = 3;
  repeated ReadyTask tasks = 4;
}
```

| Field | Meaning |
|---|---|
| `session_id` (request) | The last session the scheduler saw, 0 at first. If it is not the current one, storage returns an empty batch at once, which announces the session |
| `acked_seq` | The last batch received in that session, 0 for none |
| `max_ready` | Room for regular tasks. Commit and cleanup tasks and terminations are not limited by it |
| `seq` | 0 for an empty batch, which needs no acknowledgement |
| `tasks` | All kinds, told apart by `task_id`. Cleanup tasks come first, then commit tasks, then regular ones |

| Status | Cause | Scheduler |
|---|---|---|
| `FAILED_PRECONDITION` | A newer scheduler owns the polls | Exits |
| `ABORTED` | A newer poll of the same scheduler has begun | Retries |
| `UNAVAILABLE`, `DEADLINE_EXCEEDED`, `CANCELLED`, or a local transport failure | Connection or deadline | Retries, fatal after 30 s without a response |
| `UNIMPLEMENTED` | Old storage | Falls back in the prototype. Proposed: exits |
| Other | Defect | Exits |

[`scheduler.proto`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-proto/scheduler/scheduler.proto):

```proto
message HeartbeatRequest {
  uint64 execution_manager_id = 1;
  optional uint32 num_executors = 2;
}
```

## Appendix B: Configuration

`policy: "adaptive_round_robin"` ([`AdaptiveRoundRobinConfig`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/mod.rs#L44-L71)). All fields are optional.

| Key | Default | Single lock | Meaning |
|---|---|---|---|
| `dispatch_queue_floor_factor` | 1.5 | - | Floor per executor. Values below 1.0 count as 1.0 |
| `active_job_list_capacity` | 256 | - | Jobs per group that take turns |
| `ready_task_capacity` | 1,048,576 | Same | Regular tasks buffered before the scheduler stops asking for more. Can be exceeded by the batches in flight, at most 3 x 8,192 |
| `storage_poll_timeout_ms` | 1,000 | Same | Longest wait of an idle poll. Adds no latency |
| `finalizing_job_expiration_timeout_sec` | 300 | Same | Lifetime of a tombstone since it was last needed |
| `inbound_transport` | `auto` | Same | Drop with decisions 2 and 4 |
| `stats_interval_ms` | 0 | - | Drop, or replace by gauges |
| `ablation.*` | off | - | Drop |

No longer needed: `dispatch_queue_capacity`, `tick_interval_ms`, `commit_ready_task_capacity`, and `cleanup_ready_task_capacity`.

| Constant | Value |
|---|---|
| Target above trigger | `ceil(E / 4)` |
| Smallest lane share | 2 tasks |
| Core safety tick | 100 ms |
| Time between refills during an update | Duration of the last refill, 0.2 to 1 ms |
| Largest batch | 8,192 tasks and 4,096 terminations |
| Termination lane | 65,536 job IDs |
| Poll wait while the buffer is full | 10 ms |
| Smallest time between two empty polls | 10 ms |
| Retry delay | 10 ms, doubling to 1 s |
| Client deadline of a poll | Its wait + 5 s |
| Connect timeout; keepalive interval and timeout of the poll connection | 1 s; 2 s each |

## Appendix C: Correctness

This applies to lanes. It has been reasoned through and tested, but not model-checked. x86 cannot disprove the memory-ordering argument, so add a `loom` test for hints and the wakeup signal.

**Invariants**

1. **A claim always has a task.** Per group: queued tasks = free claims + claims held by requests that have not popped yet. The core [pushes tasks and publishes lanes before it adds claims](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L1314-L1337). A request takes a claim before it pops. `close_job` takes one claim for each task that it removes. `pop_item` can therefore scan again until it finds a task: if another request took "its" task, that request's own task is still there.
2. **Every shared claim is covered by a hint.** After each refill, `living hints >= shared claims`. The core [reads the claims first, then the hints](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/dispatch_queue.rs#L215-L227), and adds the difference. A request first lowers the hint count, then looks for claims. Either the core sees the lowered count, or the request sees the claim. A surplus hint costs one empty scan.
3. **The total number of shared claims never drops below zero.** It is raised before the group's count, and lowered after it.
4. **Phases only rise.** A job goes from open to commit, cleanup, or terminated, and never back. An entry of a lower phase than the job's tombstone is dropped.
5. **Only the core publishes tasks and advances the session.**

**No lost wakeup.** The order on both sides, with a sequentially consistent fence between the two steps:

| Request | Core |
|---|---|
| 1. Take a claim, or count itself as waiting | 1. Write the trigger levels, then arm the flag |
| 2. Read the flag, and notify if it is armed | 2. Read claims, waiting requests, and hints |

If the request misses the armed flag, its change comes before the core's read, so the refill sees it. `Notify` keeps one permit, so a notification during a pass causes one more pass. A request may take a claim before a level is raised and compare with the old level. The core therefore [checks the shared level again](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L591-L641) at the end of a refill and signals itself if needed.

**No request waits while work is available to it.**

- Pinned request, and only shared claims exist: the refill moves claims to the reserve.
- General request, and only reserved claims exist: if tasks are buffered, the refill publishes more. If not, it releases the reserve.
- A pinned request is cancelled after it was assigned a permit: the permit returns to the reserve, where general requests do not look, so the request [wakes the core](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/dispatch_queue.rs#L509-L515).

**Cancellation.** Nothing is awaited between taking a claim and returning the assignment. A dropped request returns its permit, and its waiting count is lowered by a guard.

**Session change.** The core advances the session, empties the group list, closes the reserves, and takes all shared claims and hints back. Waiting pinned requests return without a task, as today, and waiting general requests stay. A request that already holds a claim finds a task with an old session ID and drops it.

**Transport.** Storage keeps a batch until it is acknowledged, so losing a poll or a response loses nothing. The scheduler acknowledges a batch when it receives it, not when it has dispatched it. If the scheduler dies, the registration of the next one sends all ready tasks again. Duplicates that are still buffered are ignored, and storage tolerates others as it does today.

**The single lock** needs only this: every change to groups, jobs, waiting requests, and the session happens under the lock, and a task handed to a request that is cancelled goes back through the core, which drops it if its job has closed or its session has ended.

## Appendix D: Tests to carry over

A random stress test alone does not find lost wakeups, because any arriving update wakes the core and hides them. Keep the directed tests, and run them without the 100 ms safety tick.

| Property | Prototype test |
|---|---|
| Whole fleet served at once, large and one-task jobs | `whole_fleet_is_served_at_once_from_the_queue`, `whole_fleet_is_served_at_once_from_small_jobs`, `bursts_against_small_jobs_find_a_running_core_ready` |
| Late job within one rotation | `late_job_is_served_within_one_rotation_of_a_full_queue`, `late_job_among_small_jobs_is_served_within_one_rotation` |
| Pinned requests against greedy general ones | `general_requests_never_starve_pinned_ones` |
| Every waiting request is served | `parked_request_of_an_unknown_fleet_is_served`, `parked_general_request_gets_a_single_arriving_task`, `parked_pinned_request_gets_a_shared_assignment`, `general_request_gets_what_is_reserved_for_busy_pinned_executors`, `cancelled_pinned_request_leaves_its_task_to_a_general_one` |
| Wakeups | `fleet_growth_alone_wakes_the_core`, `dequeues_alone_wake_the_core_below_the_trigger`, `a_lane_running_low_wakes_the_core` |
| Requests are served while a large update is applied | `queue_is_refilled_while_an_update_is_applied`, `parked_requests_are_served_while_an_update_is_applied` |
| Termination and finalization | `terminated_job_leaves_the_queue_which_is_refilled_at_once`, `assignment_popped_while_its_job_closes_is_dropped`, `finalization_closes_the_job_and_goes_first` |
| Session change, reschedule, duplicates | `session_bump_discards_the_queue_but_not_general_requests`, `rescheduled_assignments_are_dispatched_again`, `buffered_duplicates_are_ignored` |
| Fleet changes | `queue_follows_the_fleet`, `departed_pinned_executors_leave_no_reserve` |
| Everything at once | `every_live_task_is_delivered_exactly_once_under_stress` |

These are in [`adaptive_round_robin/tests.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/tests.rs). The single lock has [its own version](https://github.com/LinZhihao-723/spider/blob/3b3f5ec88a11e5ae7d0f287488ae0546b747c834/components/spider-scheduler/src/core_impl/single_lock_round_robin/tests.rs) of those that apply, including two ignored tests for the missing check after a wakeup. `dequeues_alone_wake_the_core_below_the_trigger` uses an experiment switch and must be rewritten. Transport tests are listed with PRs 3 and 4 in [section 9](#9-implementation-plan).

**Missing tests:**

- Lanes: raising the signal *before* counting the waiting request is a bug that no current test finds.
- Lanes: a `loom` test for hints and signal.
- Single lock: latency of other requests while the lock is held after very many jobs close.
- Both: a burst with 64 groups and pinned executors. With 4 groups, a missing reserve goes unnoticed.

## Appendix E: Reproducing the benchmark

The workloads are described in the [harness README](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler-bench/README.md), the final method and all commands in [`results/final/README.md`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler-bench/results/final/README.md).

| Build | Commit |
|---|---|
| Current scheduler | `fc50d33a` |
| Prototype and harness | `7fb2aed1`, whose scheduler code equals `55d85afb` |
| Single lock | `3b3f5ec8` |

```bash
# In the prototype and in the branch scheduler-single-lock-experiment.
# OLD is the scheduler built at fc50d33a.
cargo build --release -p spider-scheduler -p spider-scheduler-bench

cd components/spider-scheduler-bench
# A call stops after about a minute with exit status 3. Repeat it until it returns 0.
scripts/compare.py --harness $HARNESS --old $OLD --new $NEW --single-lock $SINGLE_LOCK \
  --out-dir results/my-run
scripts/summary.py results/my-run
```

Runs that are already in the output directory are skipped, so use an empty one. The machine must be idle: at 1024 EMs, a run uses all of it.

| Case in this document | Workload ID |
|---|---|
| Throughput; 1M backlog; one-task jobs arriving | W1; X-backlog-1m; W13 |
| Late job; behind many older jobs | W2; W11 |
| Lone task; chain and rounds of 64 | W3; W4 |
| Dispatched after cancellation | W5 |
| Fleet growing and shrinking | W6 |
| Group shares; all EMs pinned to one group | W7; W12 |
| Idle | W8 |
| Simultaneous calls | W9 |
| 20,000 single tasks/s | W10 |

## Appendix F: File map

| Path | Content |
|---|---|
| [`adaptive_round_robin/core.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs) | Core loop, refill, applying updates |
| [`adaptive_round_robin/dispatch_queue.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/dispatch_queue.rs) | Lanes, claims, hints, dequeue |
| [`adaptive_round_robin/job_table.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/job_table.rs) | Buffered jobs and groups, tombstones, bitmap set |
| [`adaptive_round_robin/levels.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/levels.rs) | Floor, trigger, target, headroom |
| [`adaptive_round_robin/mod.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/mod.rs), [`stats.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/stats.rs) | Configuration, setup, experiment switches; statistics |
| [`fleet.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/fleet.rs) | Executor count, wakeup signal |
| [`inbound_link.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/inbound_link.rs) | Polling, acknowledgement, retries |
| [`storage_client/grpc.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/storage_client/grpc.rs) | Client side of `PollInbound` |
| [`service.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/service.rs), [`execution_manager_registry.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/execution_manager_registry.rs) | Where executors are counted and removed |
| [`inbound_queue.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/inbound_queue.rs) | Storage lanes, termination lane, draining a batch |
| [`state/service/inbound_slot.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/state/service/inbound_slot.rs), [`state.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/state/service/state.rs) | Owner, unacknowledged batch, resend |
| [`tree_committer/round.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/state/tree_committer/round.rs) | Termination announcements |
| [`single_lock_round_robin/mod.rs`](https://github.com/LinZhihao-723/spider/blob/3b3f5ec88a11e5ae7d0f287488ae0546b747c834/components/spider-scheduler/src/core_impl/single_lock_round_robin/mod.rs) | The single-lock version |
| [`spider-scheduler-bench`](https://github.com/LinZhihao-723/spider/tree/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler-bench) | Harness, scripts, results |
