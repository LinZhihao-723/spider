# Adaptive dispatch for the Spider scheduler: design walkthrough

Status: proposal with two working prototypes, both based on `fc50d33a`:

- **Lanes**, on branch [`scheduler-adaptive-dispatch`](https://github.com/LinZhihao-723/spider/tree/scheduler-adaptive-dispatch). Requests take tasks from queues that are prepared in advance, without waiting for each other. This version is built to meet all requirements as they were given.
- **Single lock**, on branch [`scheduler-single-lock-experiment`](https://github.com/LinZhihao-723/spider/tree/scheduler-single-lock-experiment). Requests pick their task directly from the buffer, one after the other behind a lock. This version is much simpler, but breaks one requirement.

A third change lets an EM run several executors ([section 6.14](#614-an-execution-manager-with-several-executors)). It is on branch [`em-process-pool`](https://github.com/LinZhihao-723/spider/tree/em-process-pool), and works with either version.

Both versions give out tasks in the same order and get their tasks from storage in the same way. This document explains the lanes first, because most of the design is there, and then what the single lock changes. Which one to implement is the one decision that is still open.

**How to read this.** The document explains the design from the ground up, and each section only uses terms that were introduced before it:

| Sections | Question |
|---|---|
| [2](#2-background) and [3](#3-how-the-scheduler-works-today) | What does the scheduler do, how does it work today, and what goes wrong? |
| [4](#4-requirements) and [5](#5-the-new-design-at-a-glance) | What should the new design achieve, and what is the idea? |
| [6](#6-the-design-step-by-step) | How does each part work? One small example runs through most of it |
| [7](#7-complete-examples) | How do the parts work together? |
| [8](#8-the-single-lock-version) | What does the single lock change? |
| [9](#9-results) | What did we measure? |
| [10](#10-open-decision-lanes-or-a-single-lock) | What has to be decided? **Best read after sections 5 to 8** |
| [11](#11-known-limitations) to [14](#14-future-work), appendices | Limits, alternatives, how to split this into PRs, future work, reference material |

## 1. Summary

Today, the scheduler moves tasks through a fixed-size FIFO queue on fixed timers. A short queue starves a large fleet. A long queue makes every new job wait behind everything that is already queued. The timers add several milliseconds to every step.

The new design changes four things:

1. **Each job has its own queue, and jobs take turns.** Which job is next is decided when an executor asks for a task, not when the task is queued. A new job is served after about one turn of the other jobs that have work, however many tasks are queued.
2. **No queue size has to be tuned.** With lanes, the size follows the number of executors. With the single lock, there is no such queue.
3. **Nothing waits for a timer.** Storage answers as soon as a task is ready, and the scheduler reacts at once.
4. **Failed and cancelled jobs are announced to the scheduler**, which then drops their tasks.

In our benchmark, the lanes dispatch a lone task in 0.35 ms instead of 10.6 ms. A late job on 256 busy execution managers starts after 3.6 ms instead of 14.1 ms. 1024 execution managers get 319,527 tasks/s instead of 2,401, but most of that comes from having a larger queue at all: today's scheduler reaches 305,021 with a queue of 4096. [Section 9](#9-results) has all results, including the cases where the new design does not win.

## 2. Background

### What the scheduler does

```mermaid
flowchart LR
    ST[("Storage<br/>knows all jobs and<br/>which tasks are ready")] -- "ready tasks" --> SC["Scheduler<br/>decides the order"]
    SC -- "one task per request" --> EM["Execution managers<br/>run the tasks"]
    EM -- "results" --> ST
```

- **Storage** holds the state of all jobs. When the inputs of a task are complete, the task becomes *ready*, and storage puts it into its inbound queue.
- The **scheduler** fetches ready tasks from storage and hands them out. It decides which task goes next.
- An **execution manager** (EM) asks the scheduler for a task (`NextTask`), runs it, reports the result to storage, and asks again. If there is no task, the request waits in the scheduler for a limited time.

### Terms

| Term | Meaning |
|---|---|
| Resource group, or *group* | A tenant. Every job belongs to one group. Groups with work take turns |
| Regular task | One of the numbered tasks of a job |
| Commit task, cleanup task | Optional special tasks at the end of a job: commit after its regular tasks have succeeded, cleanup after it was cancelled. A job that fails itself gets no cleanup task. No regular task of the job needs to run after them |
| Executor | One task slot. An EM has one today, and can have several with this proposal. An executor has at most one request open |
| `E` | The number of connected executors |
| General EM | Takes tasks of any group |
| Pinned EM | Takes only tasks of its own group |
| Session | Storage's restart counter. When storage restarts, all older tasks in the scheduler are invalid |
| Assignment | A task that the scheduler has given an ID, ready to be handed to an EM |
| Late job | A job that arrives while older work keeps every executor busy |

Terms of the new design are introduced where they are needed. [Appendix G](#appendix-g-glossary) lists the main ones.

## 3. How the scheduler works today

### The path of one task

```mermaid
flowchart LR
    ST[("Storage")] -- "3 polls,<br/>each waits 10 ms" --> CORE["Core<br/>one tick every 5 ms"]
    CORE -- "order is fixed here,<br/>at most 32 queued" --> Q["FIFO queue<br/>per group"]
    Q --> EM["Execution managers"]
```

The policy is called `resource_group_round_robin`. Its *core* is a single loop. With the shipped configuration, a task takes this path:

1. **Poll.** The scheduler sends three polls to storage: one for regular tasks, one for commit tasks, and one for cleanup tasks. Each of them [collects entries for its full 10 ms](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-storage/src/inbound_queue.rs#L295-L320), even if a task is ready after 1 ms, unless it reaches its maximum number of entries first. The scheduler [waits for all three](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/inbound_queue_reader.rs#L274-L279).
2. **Tick.** The core [runs once every 5 ms](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/resource_group_round_robin/implementation.rs#L132-L158). It takes the result of the polls, if there is one, and buffers the tasks by group and job.
3. **Queue.** In the same tick, the core goes over the groups in turn, and over the jobs of each group in turn, and moves one task at a time from the buffer to the FIFO queue of its group. It stops at the latest when 32 tasks are queued over all groups.
4. **Dispatch.** A request takes the first task of a queue. If there is none, it waits.

So the core is fair *when it queues tasks*. From then on, the order is fixed.

### What goes wrong

Numbers are medians for the unmodified scheduler at `fc50d33a`, measured at `RUST_LOG=warn` unless stated. `cap32` is the shipped configuration. `cap4096` changes only the queue capacity to 4096. `tuned` uses a queue of 1024, 1 ms ticks, 1 ms polls, and lets 256 instead of 16 jobs per group take turns.

**Problem 1: no queue size is right.** A task that is queued behind 64 others must wait until those 64 have been dispatched. With 16 executors, that is four rounds of the older tasks. So a long queue hurts every job that arrives later. It also hurts a job whose tasks become ready one after another, because *each* of its steps joins the back of the queue. But a short queue starves a large fleet: 32 queued tasks cannot serve 1024 executors.

| | `cap32` | `tuned` | `cap4096` |
|---|---|---|---|
| Throughput, 1024 EMs, 0 ms tasks | **2,401/s** | 254,984/s | 305,021/s |
| Calls without a task when 1024 EMs ask at once, one group | **97%** | 2.79% | 0% |
| First dispatch of a late job, 16 EMs, 20 ms tasks | 34.5 ms | **688 ms** | **2,744 ms** |

The capacity is [a constant](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/resource_group_round_robin/mod.rs#L91-L108) that is [shared by all groups](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/resource_group_round_robin/implementation.rs#L456-L461), which adds two effects:

- A group is [refused once its queue is as long as the free space](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/resource_group_round_robin/scheduling_state.rs#L192-L195). A single group can therefore use only half: 16 entries at capacity 32, and 64 at capacity 128.
- The space is split evenly between groups, however many EMs depend on one of them. With 64 groups, 64 EMs pinned to one of them, and 192 general EMs that also take tasks of that group, 56% of the calls of the pinned EMs come back empty even with `cap4096`.

**Problem 2: the fixed tick.** The core sleeps until the next tick even if the queue is empty and requests are waiting. With `cap32`, a single group gets at most 16 tasks per 5 ms tick, or 3,200 per second. We measured about 2,400. With 5 ms tasks, 1024 EMs are more than 98% idle.

**Problem 3: the fixed poll interval.** Every newly ready task pays for the poll and then for the tick. A lone task takes 10.6 ms (p50) from ready to dispatched. A chain of 5 ms tasks, where each one needs the result of the previous one, takes 2.39x its ideal time. And an idle scheduler still sends 208 polls per second: three polls about every 14 ms, because a new round only starts with a tick.

**Problem 4: the scheduler is not told when a job fails or is cancelled.** Storage [updates its own state and schedules the cleanup](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-storage/src/state/tree_committer/round.rs#L220-L229). The scheduler never hears of a job that failed. It only finds out about a cancelled job if that job has a cleanup task. Without one, 4,968 of about 5,000 ready tasks of a cancelled job were still dispatched, and storage then rejected them. With a cleanup task, only the tasks already in the queue leak: 9 with `cap32`, 1,024 with `cap4096`.

**Problem 5: all of this must be tuned by hand**, and as the table shows, each tuning fails somewhere. A new fleet size needs a new tuning.

**Also found:**

- **A backlog of 1M tasks stops the scheduler** (3 of 3 runs). It [requests up to 1,048,576 tasks in one response](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/core_impl/resource_group_round_robin/implementation.rs#L598-L621), which exceeds the default gRPC decoding limit: `found 11983495 bytes, the limit is: 4194304 bytes`. The scheduler then exits.
- **Logging is the next limit.** With a queue of 4096, `RUST_LOG=info` (the shipped level) limits dispatch to 47,137 tasks/s instead of 321,270 at `warn`, because [every dispatch is logged](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/service.rs#L111-L118). The shipped queue of 32 stays far below that limit.
- **A 17th job in a group starves** while 16 older ones have work, because only 16 jobs per group take turns.

## 4. Requirements

1. **All executors polling at once get a task while enough tasks are buffered.** This applies separately to the pinned EMs of each group.
2. The queue follows the number of connected executors without tuning.
3. The scheduler reacts to events instead of timers. It never sleeps while there is work for it, and many requests cause only one wakeup.
4. A ready task reaches the scheduler without waiting for a poll interval, and a lost response loses no task.
5. The tasks of a terminated job leave the scheduler promptly.
6. Requests are not serialized on a shared lock. The project owner asked for this, so that up to 1024 requests in parallel do not have to wait for each other. It is the reason for most of the complexity in section 6, and [section 10](#10-open-decision-lanes-or-a-single-lock) asks whether to keep it.
7. Fair rotation over groups, then jobs, as today. A late job is served promptly, however deep the queue is.
8. Each ready task is dispatched exactly once while the scheduler, storage, and EMs are healthy. Duplicates after a restart are tolerated, as today.
9. An EM may run several executors ([section 6.14](#614-an-execution-manager-with-several-executors)). The heartbeat therefore carries `num_executors`.

Not in scope: weights and priorities, preemption of running tasks, and several active schedulers.

## 5. The new design at a glance

```mermaid
flowchart LR
    ST[("Storage")] -- "1. one long poll, answered<br/>as soon as something is ready" --> LINK["Inbound link"]
    LINK -- "acknowledges with<br/>the next poll" --> ST
    LINK --> CORE["2. Core<br/>buffers tasks by job"]
    CORE -- "3. refill: keeps about<br/>2.5 x executors queued" --> LANES["Lanes<br/>one queue per job"]
    LANES -- "4. order is chosen here:<br/>next group, next job" --> EM["Execution managers"]
    EM -- "5. wakes the core when<br/>the queue runs low" --> CORE
    EM -- "number of executors" --> CORE
```

This is the version with lanes. The policy is called `adaptive_round_robin`. A task now takes this path:

1. **Long poll.** The *inbound link* keeps one poll open at storage. Storage answers it as soon as anything is ready.
2. **Buffer.** The answer wakes the core, which buffers the tasks by group and job.
3. **Refill.** In the same run, the core moves tasks from the buffer into the *lanes*. A lane is the queue of one job. The core queues only as many tasks as the fleet needs.
4. **Dispatch.** A request picks the next group and then the next lane of that group, and takes its first task.
5. **Wake up.** If that leaves too few tasks queued, the request wakes the core, which refills the lanes.

There are two storage places for tasks in the scheduler, and the difference matters for everything that follows:

| | Buffered | Queued |
|---|---|---|
| Where | In the core, by job | In a lane of the dispatch queue |
| How many | Everything that storage has sent, up to about 1M tasks | About 2.5 x executors, more if there are many jobs |
| Who can touch it | Only the core | Requests take tasks out, the core puts them in |

**Why this solves the conflict of problem 1.** Today, the queue has two jobs: it keeps tasks at hand for the fleet, *and* it fixes their order. The first needs a deep queue, the second a short one. The new design separates them: the order is decided when a request asks. For that, the request must be able to choose between jobs, so each job needs a queue of its own. The queue can then be as deep as the fleet needs, and a new job still gets its turn soon.

| Problem of today | Part of the new design |
|---|---|
| 1. No queue size is right | Lanes ([6.3](#63-queueing-lanes-claims-and-hints), [6.4](#64-answering-a-request)) |
| 2. Fixed tick | The core runs when something happens ([6.7](#67-waking-the-core)) |
| 3. Fixed poll interval | Long poll ([6.1](#61-receiving-tasks-from-storage)) |
| 4. No news about failed and cancelled jobs | Storage announces them ([6.10](#610-when-a-job-ends)) |
| 5. Manual tuning | Queue size follows the executors ([6.5](#65-how-many-tasks-to-queue-floor-trigger-and-target), [6.9](#69-counting-executors)) |

## 6. The design step by step

This section describes the version with lanes. Receiving tasks from storage ([6.1](#61-receiving-tasks-from-storage)) and ending a job ([6.10](#610-when-a-job-ends)) work the same way in both versions.

**The running example.** A fleet of 4 general EMs with one executor each, so `E = 4`. All of them are idle and wait for work. One resource group has *job A* with 100 ready tasks. Later, *job B* of the same group arrives with 3 tasks.

### 6.1 Receiving tasks from storage

**One poll for everything.** A new RPC, `PollInbound`, replaces the three polls. It covers regular, commit, and cleanup tasks, and terminated jobs ([6.10](#610-when-a-job-ends)). Storage [answers as soon as there is any entry](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/state/service/state.rs#L866-L904). This is a *long poll*: a waiting poll costs nothing, and a ready task does not wait for a timer. Only if nothing at all becomes ready for 1 s does storage send an empty answer, and the scheduler polls again.

*Example:* the poll is already open when the 100 tasks of job A become ready. Storage answers at once with whatever is there. If the first answer has only 30 of the tasks, the next one brings the others.

One answer holds at most 8,192 tasks and 4,096 terminated jobs, far below the gRPC limit that stops the scheduler today. The scheduler also says how many regular tasks it has room for, so its buffer stays bounded. Commit tasks, cleanup tasks, and terminated jobs always get through.

**What is in a batch?** Everything that became ready since storage put together the last one. Storage never waits to fill a batch:

- If something is ready when a poll arrives, storage answers at once with all of it.
- If nothing is ready, the poll waits, and the first entry answers it.

Only one poll is open at a time. So while a batch is on its way to the scheduler and the next poll is on its way back, new entries collect in storage's queue, and the next batch takes all of them. The busier the system is, the larger the batches get, and there is never more than about one poll per round trip.

**No task is lost with a lost answer.** Once storage has taken tasks out of its queue and sent them, a broken connection must not lose them. So storage works with two buffers:

| Buffer | Content | Size |
|---|---|---|
| Inbound queue | Entries that became ready and have not been sent | Not limited, as today |
| Unacknowledged batch | The last batch that was sent, kept in case it must be sent again | One batch |

Each non-empty batch has a sequence number. The scheduler acknowledges it with its next poll, which it sends **as soon as it has received the batch** and handed it to the core. So the acknowledgement costs no extra call, and storage normally keeps a batch for about one round trip, not for the 1 s of an idle poll:

| Time (example) | What happens |
|---|---|
| 0 ms | The scheduler polls. Nothing is ready, so the poll waits in storage |
| 300 ms | 30 tasks become ready. Storage answers at once with batch 7 and keeps a copy |
| 300.5 ms | The scheduler receives batch 7, hands it to the core, and polls again with `acked_seq=7` |
| 301 ms | Storage receives this poll, drops its copy of batch 7, and waits for the next entry |

The acknowledgement means that the scheduler has *received* the batch, not that it has dispatched the tasks. If the scheduler crashes afterwards, the tasks are not lost either: storage knows the state of every job, and sends all ready tasks to the next scheduler. If the core is busy, up to two batches wait for it. Then the scheduler polls again only when there is room, so storage cannot send faster than the scheduler can work.

If an answer is lost, the scheduler repeats its poll with the old number, and storage sends the same batch again:

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant T as Storage
    S->>T: PollInbound(acked_seq=6)
    Note over T: waits until an entry arrives
    T--xS: batch seq=7 (answer is lost)
    S->>T: PollInbound(acked_seq=6)
    T->>S: batch seq=7 (same content)
    S->>T: PollInbound(acked_seq=7)
    Note over T: drops batch 7, waits for the next entry
```

**Only one scheduler, with one poll at a time.** Two polls at the same time could each take a part of the tasks, and one of the two might be abandoned. Storage therefore remembers in an [`InboundSlot`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/state/service/inbound_slot.rs) who may poll:

- A newer poll of the same scheduler ends the older one with `ABORTED`.
- Every scheduler gets an ID when it registers, and a higher ID is newer. A poll from an older scheduler fails with `FAILED_PRECONDITION`, and that scheduler exits.
- When a newer scheduler takes over, storage sends all ready tasks again, because it cannot know which ones the older scheduler has dispatched. Storage already does this today when a new scheduler replaces an older one.

**On the scheduler side**, the [`InboundLink`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/inbound_link.rs#L106-L149) runs in its own task and passes each batch to the core. If the connection fails, it retries after 10 ms, then after longer pauses of up to 1 s. After 30 s without an answer, the scheduler exits. The poll has its own connection with keepalive messages, so a connection that has gone silent is noticed and replaced.

**What if storage and the scheduler are far apart?** The network delay itself remains: storage has to tell the scheduler about a new task. The design only avoids adding timers to it. When the system is idle, the poll already waits in storage, so a new task needs one trip, half a round trip. In a steady stream, a task may just miss a poll and wait for the next one. We added an artificial delay between the scheduler and storage to measure this (medians from ready to dispatched, n=3):

| | Round trip | Today, queue of 4096 | Long poll |
|---|---|---|---|
| A lone task | 0 / 1 / 5 ms | 11.1 / 14.8 / 13.3 ms | 0.37 / 1.04 / 3.06 ms |
| 20,000 single tasks/s | 0 / 1 / 5 ms | 13.8 / 15.9 / 16.8 ms | 0.41 / 1.94 / 6.47 ms |
| Chain of 5 ms tasks, relative to ideal | 0 / 1 / 5 ms | 2.54x / 2.98x / 3.11x | 1.07x / 1.17x / 1.50x |

With a large backlog, the delay hardly matters, because the scheduler already holds the next tasks. It matters most for chains of short tasks, since each step has to go through storage. A real network between several machines was not tested.

**Why a long poll and not a stream?** A *stream* is a connection that stays open, on which storage sends each entry as soon as it is ready, without a new poll for each batch. We built and measured both (medians, n=3):

| | Round trip | Long poll | Stream |
|---|---|---|---|
| Lone task, p50 | 0 / 1 / 5 ms | 0.372 / 1.04 / 3.06 ms | 0.379 / 0.996 / 3.04 ms |
| Chain, time relative to ideal | 0 / 1 / 5 ms | 1.07 / 1.17 / 1.50 | 1.07 / 1.17 / 1.50 |
| 20,000 single tasks/s, p50 | 0 / 1 / 5 ms | 0.414 / 1.94 / 6.47 ms | 0.277 / 1.56 / 5.08 ms |
| Same, storage CPU per task | 0 / 1 / 5 ms | 19.1 / 9.5 / 3.58 us | 78.2 / 36.9 / 30.1 us |

Lone tasks and chains are equally fast, because the poll already waits in storage when a task becomes ready. The stream is only faster when single tasks arrive all the time, by 0.14 to 1.4 ms, and it costs storage 4 to 8 times the CPU per task. So we chose the long poll. The message format allows a stream later. The stream was measured against the mock storage of the benchmark; the real storage service does not implement it.

[Appendix A](#appendix-a-protocol-messages) has the messages and all error codes.

### 6.2 Buffering tasks in the core

The core is the only part that decides what is queued. It is a single loop, so its own data needs no locks. It keeps two kinds of records:

- **Job:** the list of its buffered task numbers, and a set of the same numbers. If a task arrives that is already in the set, it is ignored. Each job also points to its lane.
- **Group:** the jobs that take turns now (*active*), and the jobs that wait for a place (*pending*). An active job that has run out of tasks, but has not ended, is *idle*. It keeps its place, but does not take turns ([section 6.6](#66-the-refill)).

A new job starts as pending. The next refill makes it active, normally in the same run of the core that received it. The number of active jobs per group is limited by `active_job_list_capacity`, which is configurable (default 256, today 16). If more jobs than that have enough tasks, the others wait until a place is free. If the active jobs have too few tasks to fill the queue, more are added beyond the limit.

*Example:* the core now has the group with one active job, A, with 100 buffered tasks. Nothing is queued yet.

### 6.3 Queueing: lanes, claims, and hints

This is the central data structure. It has three parts, and each one solves a problem of the previous one.

Two of the ideas exist today: tasks are queued separately for each group, and general requests find a group with the help of hints. What is new is that each *job* has its own queue, and that taking a task has two steps: first a claim, then the choice of the job.

**Lanes: who is next.** Each active job has a [lane](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/dispatch_queue.rs#L30-L34), a lock-free FIFO queue with its next tasks. A request takes its task from the lane whose turn it is.

```text
        FIFO queue (today)                          Lanes (new)

  A A A A A A A A A A A B B B              job A:  A A A A A A A A A A A
  ^                     ^                  job B:  B B B
  next                  B's first task             ^
                        is 12th                    B's first task is 1st or 2nd
```

**Claims: may I take one?** With several lanes, a request needs to know whether there is a task at all, without searching every lane. So each *group* has a counter of its queued tasks that nobody has asked for yet. Lowering that counter by one is called *taking a claim*. A claim means: "one of the tasks in this group's lanes is mine". It does not say which one.

The rule that makes this safe is simple: the core first puts the task into a lane and *then* raises the counter. So whoever holds a claim will always find a task.

The number of claims that nobody has taken yet is called the *depth*. **For shared claims, the depth is one global number: the sum over all groups.** The core compares it with one global trigger to decide when to refill. It is global because a general request can use a task of any group. It does not matter to such a request which group has the tasks, as long as there are enough in total. (Pinned requests do care. [Section 6.8](#68-pinned-executors) adds a separate depth for each group for them.)

Commit and cleanup tasks are not in a lane. Each group has one extra queue for them. They need a claim like all other tasks.

**Hints: where do I wait?** A general request can take a task of any group. If there is none, it has to wait, but it cannot wait on many group counters at once. So there is one *global* place to wait: a semaphore, whose permits are called *hints*. A hint means: "some group probably has a free claim". A request first takes a hint, and then looks for the group. After it adds claims, the core makes sure that there is at least one hint for each claim. There can be more hints than claims, because pinned requests take claims without a hint. So a hint is only a reason to look, not a promise.

A pinned request does not need hints. It knows its group, and waits there.

**How the semaphore of the hints works.** A semaphore is a counter of permits with a waiting line. Here, one permit is one hint. If a permit is there, a request takes it at once. If not, the request joins the line and sleeps. When permits are added, the requests that have waited longest get them first and wake up. Permits that nobody waits for stay for later requests. A hint is used only once: the request does not give it back.

Next to the semaphore, there is a counter of *living hints*: those that were issued, and whose request has not started to look for a claim yet. Both sides follow a fixed order:

| Core, after it has queued tasks | General request |
|---|---|
| 1. Add the claims | 1. Take a hint, or wait for one |
| 2. Read the depth, then the living hints | 2. Lower the living hints by one |
| 3. If there are fewer living hints than claims, issue the missing ones | 3. Look for a claim |

*Example:* 4 requests wait, and the core queues 6 tasks.

| Step | Free claims | Living hints | Hints left in the semaphore |
|---|---|---|---|
| Nothing is queued | 0 | 0 | 0 |
| The core adds 6 claims and issues 6 hints. The 4 waiting requests get 4 of them | 6 | 6 | 2 |
| The 4 requests wake up, and each takes a claim | 2 | 2 | 2 |
| A pinned request takes a claim, without a hint | 1 | 2 | 2 |
| The core queues 3 more tasks. It needs 4 hints and has 2, so it issues 2 | 4 | 4 | 4 |

The fourth step leaves one hint too many. The core corrects this by issuing one less in the next step. If a request takes such a hint before that and finds no claim, it has looked once for nothing, and waits again.

*Why does a request lower the counter before it looks, and not after?* Otherwise a task could be forgotten. Assume that a request looks, finds nothing, and has not lowered the counter yet. At this moment, the core adds one claim. It still sees one living hint, and issues none. Then the request lowers the counter and waits. Now there is a task and no hint, and everybody sleeps. In the right order, the core sees the lower counter and issues a new hint, or the request sees the new claim.

If a waiting request is cancelled or its wait time ends just when it gets a hint, the semaphore takes the hint back and gives it to the next one.

| | Scope | Says | Used by |
|---|---|---|---|
| Lane | One per active job | These are the next tasks of this job | Requests that hold a claim |
| Claim | One counter per group | One queued task of this group is yours | All requests |
| Depth | Global: the sum of the claims of all groups | This many tasks can still be taken | The core, to decide when to refill |
| Hint | Global: one semaphore | It is worth looking for a claim | General requests |

Claims come in two kinds, *shared* and *reserved*. Until [section 6.8](#68-pinned-executors), all claims are shared.

### 6.4 Answering a request

A general request does this ([code](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/dispatch_queue.rs#L389-L482)):

```text
1. Take a hint. If there is none, wait here, at most for the wait time of the request.
2. Choose the group:
     ticket = group_counter++            # an atomic counter that all requests share
     group  = groups[ticket % number of groups]
     Take a claim of that group. If it has none, draw a new ticket and try again.
     If no group has one, go to step 1.
3. If the shared depth is now below its trigger, wake the core.   # both are global, sections 6.5 and 6.7
4. Choose the task:
     If the group has a commit or cleanup task, take it.
     Otherwise:
       ticket = group.job_counter++
       lane   = group.lanes[ticket % number of lanes]
       Take the first task of that lane. If it is empty, draw a new ticket and try again.
5. If the task is from an old session, or it is a regular task and its job has ended meanwhile:
     drop it, go to step 1.
6. Return the task.
```

A pinned request skips steps 1 and 2 and takes a claim of its own group. In step 3, it checks the reserved depth of its group, and also the shared depth if it took a shared claim ([section 6.8](#68-pinned-executors)).

The two counters are what makes jobs and groups take turns. There is no lock around the whole operation, so a request that takes a task does not keep the others from taking theirs. (Requests that have to wait share the short internal lock of the semaphore.) The lists `groups` and `lanes` are behind read locks, which the core locks for writing only for the moment in which it swaps in a new list.

**Why a new ticket instead of the next neighbor?** If requests moved from an empty lane to its neighbor, that neighbor would always get two turns. With a new ticket, the turns are spread over all lanes. After one full round without success, the request looks at every group (or lane) once in order, so the search always ends.

**Can step 2 fail?** Yes. A hint only allows a request to look for a claim. The claim may be gone, usually because a pinned request has taken it, since pinned requests need no hint. The hint is then used up, and the request goes back to step 1. It keeps its original wait time, so it does not return without a task before that time is over.

**Can step 4 fail?** No. The claim guarantees that there is a task for this request, but not which one. Assume that two requests hold a claim, and two tasks are queued, one in lane A and one in lane B. Both requests choose lane A. One of them gets its task, and the other one finds the lane empty. But then the task in lane B is still there, because nobody else has a claim for it. The second request searches on and finds it.

**Example: job B arrives while job A keeps everyone busy.** The lane of A has 11 tasks ([section 6.5](#65-how-many-tasks-to-queue-floor-trigger-and-target) shows why 11). B's 3 tasks get a lane of their own. The next requests take, for example:

| Dispatch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Lanes | **B** | A | **B** | A | **B** | A | A | A |
| FIFO queue of the same depth | A | A | A | A | A | A | A | A |

With lanes, B is finished after at most 6 dispatches. In the FIFO queue, it would start with the 12th.

In general, if `R` groups have work and the group of a new job has `J` jobs with work, the job is served after about `R x J` dispatches. **The depth of the queue does not appear in this.** Turns are counted in dispatches, not in executor time: a job with long tasks gets as many turns as one with short tasks, but uses the executors for longer ([section 11](#11-known-limitations)). Today's policy does the same.

We measured the difference by switching only this part off (n=3). The runs were separate from those in [section 9](#9-results), so compare numbers only within this table:

| Late job in the same group, first dispatch p50 | Lanes | One FIFO queue per group |
|---|---|---|
| 256 EMs, 20 ms tasks | 1.46 ms | 57.9 ms |
| 1024 EMs, 20 ms tasks | 1.35 ms | 59.1 ms |
| 256 EMs, 1 s tasks that end at different times | 7.04 ms | 2,729 ms |

The rotation is exact while the set of lanes stays the same. Adding or removing a lane shifts it once.

### 6.5 How many tasks to queue: floor, trigger, and target

The queue must be deep enough that every executor finds a task, even if all ask at the same moment (requirement 1). The core works with three levels for the shared depth. They are global, like the shared depth itself. The core computes them from the number of general executors. Without pinned executors, that is `E` ([`levels.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/levels.rs#L24-L32)):

| Level | Formula, rounded up | Meaning | `E` = 4 | `E` = 16 | `E` = 1024 |
|---|---|---|---|---|---|
| **Floor** | 1.5 `E` | The depth that refills try to keep | 6 | 24 | 1,536 |
| **Trigger** | Floor + `E` | A refill starts when the shared depth is below this | 10 | 40 | 2,560 |
| **Target** | Trigger + `E` / 4 | A refill stops here | 11 | 44 | 2,816 |

```mermaid
flowchart TB
    T["Target 11<br/>a refill stops here"] --> G["Trigger 10<br/>a refill starts below this"]
    G -- "4 tasks: every executor can ask once<br/>while the refill has not finished" --> F["Floor 6<br/>the depth that refills try to keep"]
    F --> Z["0: requests have to wait"]
```

*The levels for the 4 executors of the example.*

**Why 1.5?** One task per executor is enough for one poll of the whole fleet. The rest is a margin. The factor is configurable (`dispatch_queue_floor_factor`). The floor is not a guarantee: what counts is that every request gets a task.

**What if one group is empty while the others have enough?** The global depth does not show that. But each lane also has its own trigger ([section 6.6](#66-the-refill)). A request that leaves a lane short wakes the core, so a group with buffered tasks gets new ones although the total is still high enough.

**Why start above the floor?** A refill takes a moment, and requests keep coming meanwhile. An executor has at most one request open, so one round of the whole fleet removes at most `E` tasks. If the refill starts at floor + `E`, the floor is still intact after such a round. With tasks that take almost no time, an executor can ask again before the refill has finished, and the queue can fall below the floor for a moment ([section 9.3](#93-targets-that-were-missed)).

**Why a separate target?** If a refill stopped at the trigger, the very next dispatch would start another one. With a quarter of `E` in between, there is one refill for about every `E / 4` dispatches.

*Example:* the 4 executors are waiting when job A arrives. The core queues 11 tasks for the target, and 4 more for the waiting requests, 15 in total. The 4 requests take theirs at once, and 11 remain. The next dispatch leaves 10, the one after that 9. That is below the trigger, so the request wakes the core, which adds 2 tasks. The other tasks of job A stay in the buffer of the core.

If fewer tasks are ready than the levels ask for, all of them are queued, and the trigger is switched off until new tasks arrive.

### 6.6 The refill

Each run of the core is called a *pass*: it applies what has arrived, and then refills. A refill does the following ([code](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L591-L641)):

1. **Add new jobs.** Move pending jobs to the active ones, while there is room.
2. **Compute the levels** from the current number of executors, and switch on the wakeup signal for the next refill ([6.7](#67-waking-the-core)).
3. **Count the waiting requests.** They are added to the target, because each of them takes a task at once.
4. **Divide the target.** Every group with buffered tasks gets an equal part of the global target. Within a group, every active job gets an equal *lane share*, but at least 2 tasks.
5. **Fill the lanes.** Every lane is filled up to its lane share. If the group's part is not used up, its jobs add one task each in turn until it is. If a group has too few tasks, the other groups fill the gap.
6. **Publish.** Add the claims for the new tasks, and then the hints for the claims. From this moment, requests can take the tasks.
7. **Set jobs idle.** A job that has no task left, neither buffered nor queued, leaves the rotation, but keeps its place (see below).

*Example:* job B arrives with 3 tasks while 11 tasks of A are queued. There are now 2 jobs, so the lane share is 11 / 2, rounded up to 6. The lane of A has more than that and gets nothing. The lane of B gets all of B's 3 tasks. The queue now holds 14 tasks, more than the target of 11. That is intended: **a new job gets its share at once**, and the core does not take queued tasks of A back. The next refills only add what is missing. With many jobs, the minimum of 2 tasks per lane can also push the queue far above the target: 256 active jobs keep up to 512 tasks queued, even for 16 executors. This does not delay a new job, because it does not wait for the queue.

**Idle jobs.** Many jobs run out of ready tasks for a while, for example a job whose next step needs the result of the previous one. Such a job must leave the rotation, or requests would search its empty lane again and again. But it should not have to wait for a place among the active jobs after every step, behind all pending jobs. So it becomes *idle*:

| Event | What happens to the job |
|---|---|
| It has no buffered and no queued task left | Its lane leaves the rotation. The core keeps its record. It does not count towards the limit of active jobs, so a pending job can take turns meanwhile |
| A new task arrives | Its lane joins the rotation again in the same pass, even if the limit is reached by then |
| It ends ([6.10](#610-when-a-job-ends)) | Its record is removed |
| It has been idle for 300 s | Its record is removed. If a task arrives later, the job starts again as pending |

The last row is a safety net for the case that the message about the end of the job was lost. It can only cost the job its place, never a task. Refills do not visit idle jobs, so many of them cost memory, but no time.

*This is not in the prototype.* The prototype removes a job as soon as it has no task left, and a job that comes back joins the end of the pending jobs. Nothing is lost by this, but if a group has more busy jobs than the limit, a job with many small steps waits behind the others after each step.

**Lanes have their own trigger.** The queue as a whole can be full while the lane of one job is empty, which would cost that job its turns. So a request also wakes the core when it leaves a lane below half its share, if that job has more tasks buffered.

**Refills must be fast**, since the queue empties while they run. This is easy with few jobs, but one batch from storage can contain 8,192 new jobs with one task each. The extra rules for such cases are in [appendix C](#keeping-refills-short). They account for much of the core's complexity, and none is needed to understand the rest.

### 6.7 Waking the core

The core sleeps until something happens ([code](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L263-L303)):

| Event | Sent by |
|---|---|
| New tasks, terminated jobs, or a new session | The inbound link |
| A task has to be scheduled again, because its EM died | The EM registry of the scheduler |
| The shared depth, or the reserved depth of a group, is below its trigger, or a lane is below half its share | The request that took the task |
| A request has to wait although the core has work | That request |
| The number of executors has changed | The service that receives requests and heartbeats, or the EM registry when an EM leaves |

The core waits for all of these at once. The first two come through channels, which wake the core by themselves. The last three use a common [*signal*](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/fleet.rs#L23-L65).

**No redundant wakeups.** If 1024 requests find the queue below the trigger, one wakeup is enough. The signal therefore has a flag, *armed*. The first request clears the flag and wakes the core. The others see that the flag is cleared and do nothing. The core sets the flag again at the start of its next refill. A second flag, *has work*, tells requests that have to wait whether waking the core can help at all.

**No lost wakeups.** The dangerous case is a request that takes a task while the core is just looking at the depth. The order of the steps prevents it. Each side first writes, and then reads what the other side writes:

| Request | Core |
|---|---|
| 1. Take a claim, or register as waiting | 1. Set the trigger, then arm the signal |
| 2. Read the flag, and wake the core if it is armed | 2. Read the depth and the waiting requests |

If the request comes too early to see the armed flag, then its claim was taken before the core reads the depth, so the running refill takes it into account. If it comes later, it sees the flag and wakes the core again. In both cases, somebody notices. [Appendix C](#correctness) has the full argument.

As a safety net, the core also runs after 100 ms without any event.

### 6.8 Pinned executors

A pinned executor can only use tasks of its own group. General executors can use them too, and could take all of them. So the core computes the levels of [section 6.5](#65-how-many-tasks-to-queue-floor-trigger-and-target) separately for the general executors and for the pinned executors of each group, and a part of the claims is *reserved*:

| Claims | Who can take them | Depth and levels | How many are kept |
|---|---|---|---|
| Reserved | Executors pinned to the group | One depth and one set of levels *per group* | The levels for the pinned executors of this group |
| Shared | Everyone | One *global* depth and one set of levels | The levels for the general executors, divided over the groups with work |

A pinned request takes a reserved claim if there is one, and otherwise a shared one. A general request only takes shared ones.

*Example:* 4 general executors, and 2 executors pinned to group G, which is the only group with work. The target is 11 for the general ones and 6 for the pinned ones. The core queues 17 tasks of G, with 11 shared and 6 reserved claims. If the general requests use up the shared claims before the next refill, the 6 reserved ones are still there for the pinned executors.

**The tasks themselves are not divided.** Both kinds of request take from the same lanes. This is another reason for having claims: the core can turn a reserved claim into a shared one, or back, without moving any task. It uses this so that nothing lies idle:

- If a group has too few tasks for its reserve, the [missing amount](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L811-L824) is queued as shared claims of the groups that have tasks. The pinned executors cannot use those, but the total stays at the level of the whole fleet. Requirement 1 does not need this, see [section 13](#what-to-keep-from-the-prototype).
- If a group has nothing buffered any more, its reserve [becomes shared](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L849-L860), except for pinned requests that already wait.

Without the reserve, 31 to 57% of the pinned calls come back empty with 64 groups (all pinned EMs in one of them). With 4 groups there is no difference, probably because each group then has a much larger part of the shared claims.

### 6.9 Counting executors

The levels need the number of connected executors, separately for general ones and for each group's pinned ones. The [`FleetTracker`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/fleet.rs#L69-L71) counts them:

- An EM is added by its first request or heartbeat. It is removed when it shuts down or is declared dead.
- Heartbeats and requests get a new optional field, `num_executors`. An EM that does not send it counts as one executor.
- The heartbeat does not name the resource group, so an EM counts as general until its first request.
- A crashed EM is counted until it is declared dead, after 30 s by default. The queue is only deeper than necessary during that time.

Since only the number of executors matters, one EM with 16 executors leads to the same queue as 16 EMs with one executor.

*Example:* 12 more EMs connect. The count changes from 4 to 16, which wakes the core. It computes the new target, 44, and fills the queue up to it.

The field is part of the prototype branch. The EM that sends it is described in [section 6.14](#614-an-execution-manager-with-several-executors). The results in [section 9](#9-results) are all from EMs with one executor.

### 6.10 When a job ends

The core learns in three ways that a job no longer needs its regular tasks.

- **Its commit or cleanup task becomes ready.** Storage sends that task like any other. Regular tasks of the job that are still in the scheduler are then obsolete: duplicates in the case of a commit task, and tasks that nobody needs any more in the case of a cleanup task.
- **It has failed or was cancelled.** This is new: storage [announces](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/state/tree_committer/round.rs#L221-L236) the job in the next batch, once the job has reached its final state. A job that failed is announced at once. A cancelled job that has a cleanup task reaches its final state only *after* that task is done, so the announcement never overtakes the cleanup task.
- **It has succeeded and has no commit task.** Storage announces this as well, so that the core can remove the record of the idle job ([6.6](#66-the-refill)). *This is not in the prototype*, which does not keep idle jobs.

In the third case, the core only removes the record. No task of the job is left, and a tombstone for every successful job would need much memory. In the first two cases, it [closes the job](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L219-L253):

1. It leaves a *tombstone*, a note that this job has ended.
2. It drops the buffered tasks of the job.
3. It marks the lane as closed, and takes the queued tasks out. For each task, it first takes a claim, exactly like a request, so the counters stay correct.
4. A commit or cleanup task is then queued itself, ahead of all regular tasks of the group.

*Example:* job A is cancelled with 80 tasks buffered and 11 queued. All 91 are gone within one pass. If a request has just taken a task out of the lane, it sees the closed mark in step 5 of [section 6.4](#64-answering-a-request), drops the task, and takes another one. Tasks that already run are not interrupted. A commit task that is already queued when its job is cancelled is still handed out, and storage rejects it.

**Why tombstones?** Tasks of a closed job can still arrive, for example because an EM died and its task is scheduled again. The tombstone tells the core to ignore them. It stores how far the job has come: *commit*, then *cleanup*, then *terminated*. This can only go forward. A commit task that arrives after the cleanup task is therefore ignored, too. A tombstone is removed when it has not been needed for 300 s.

**If an announcement is lost, nothing breaks.** Storage keeps at most 65,536 announcements in a queue of its own, the *termination queue*, and drops the oldest if there are more, so it never has to wait for the scheduler. A lost one only means that some tasks are dispatched and then rejected by storage, as today.

### 6.11 When something fails

| Event | What happens |
|---|---|
| **An EM dies** | After the timeout, the scheduler puts its unfinished tasks back into the buffer of the core, unless the job has ended. The EM no longer counts, so the queue shrinks |
| **A request is cancelled while it waits** | It leaves the waiting list, and a permit that it was just given goes back. No task is lost, because a request that waits does not hold a task yet |
| **An answer of storage is lost** | Storage sends the batch again ([6.1](#61-receiving-tasks-from-storage)) |
| **Storage restarts** | The next answer has a new session number. The core discards everything that is buffered or queued, since storage sends all ready tasks again. A request that has just taken an old task drops it. Waiting general requests stay, waiting pinned ones return without a task, as today |
| **The scheduler restarts** | It registers again, and storage sends all ready tasks. Some may have been handed out just before, so they can be handed out twice. Storage tolerates such duplicates, as today |

### 6.12 Duplicates

The same task can reach the scheduler more than once:

| Reason | Is the second copy wanted? |
|---|---|
| A new scheduler takes over, and storage sends all ready tasks again. Some of them may still be in the inbound queue as well | No |
| An EM dies. The scheduler queues its unfinished tasks again, and storage also sends those that had started | One of the two is wanted |
| A task runs longer than its soft timeout. Storage sends it again, so that a second EM can try it | **Yes** |

The last row is the reason why the scheduler must not simply ignore every task that it has seen before. It only removes the duplicates that are certainly useless, and leaves the rest to storage:

1. **Transport.** Batches have sequence numbers. A batch that is sent again after a lost answer is the *same* batch, and the scheduler has not seen it before ([6.1](#61-receiving-tasks-from-storage)). So the transport does not create duplicates.
2. **Buffer.** While a task is buffered, a second copy is ignored. This is what the set in each job is for ([6.2](#62-buffering-tasks-in-the-core)). When the core moves the task to a lane, its number leaves the set.
3. **Ended jobs.** Regular tasks of a job with a tombstone are ignored, however often they arrive ([6.10](#610-when-a-job-ends)).
4. **Storage decides.** Before an EM runs a task, it registers it at storage. Storage refuses if the task has already finished, or if as many copies run as the task allows (`max_num_instances`). If two copies do run, the first one that succeeds counts, and the result of the other one is rejected.

**What gets through?** A copy that arrives after the first one was moved to a lane is queued a second time. In most cases, this costs one dispatch that storage refuses. The result of the job is always correct, because of point 4.

For commit and cleanup tasks, there is no set. Two copies in the same batch are reduced to one. Copies in different batches are both dispatched, and point 4 applies.

Today's scheduler works the same way: it has one set for all jobs, and also removes a task from it when it is queued.

### 6.13 Overview: what is global, per group, and per job

This table collects the parts of sections 6.2 to 6.10 by their scope:

| | Global | Per group | Per job |
|---|---|---|---|
| Tasks | Limit of about 1M buffered tasks | Queue of commit and cleanup tasks | Buffered tasks; lane with the queued tasks |
| Claims and depth | Shared depth: sum of the shared claims of all groups | Shared claims; reserved claims, whose number is the reserved depth | - |
| Hints | One semaphore for all | - | - |
| Turns ([6.4](#64-answering-a-request)) | Counter that selects the group | Counter that selects the job | - |
| Levels ([6.5](#65-how-many-tasks-to-queue-floor-trigger-and-target), [6.8](#68-pinned-executors)) | Floor, trigger, and target of the shared depth | Floor, trigger, and target of the reserved depth | Lane trigger: half of the lane share |
| Refill ([6.6](#66-the-refill)) | One core and one refill for everything | An equal part of the shared target; the lane share; active and pending jobs, and the limit of active jobs | - |
| Waiting requests | General requests | Pinned requests | - |
| Executors ([6.9](#69-counting-executors)) | Number of general executors | Number of pinned executors | - |
| Wakeup signal ([6.7](#67-waking-the-core)) | One signal for the core | - | - |
| End of a job ([6.10](#610-when-a-job-ends)) | - | - | Closed mark of the lane; tombstone |

### 6.14 An execution manager with several executors

**Today, an EM runs one task at a time.** To use 16 cores, a machine needs 16 EMs. Each of them registers at storage, sends its own heartbeats to storage and to the scheduler, keeps its own connections, and is a container of its own.

**New: one EM runs a pool of executors.** The setting `task_executor.num_executors` says how many. The default is 1, which behaves like today. This is a separate change on branch [`em-process-pool`](https://github.com/LinZhihao-723/spider/tree/em-process-pool) ([changes](https://github.com/LinZhihao-723/spider/compare/y-scope:main...em-process-pool)). It does not need the new scheduler: today's scheduler and storage already accept several tasks for one EM. Branch [`em-process-pool-adaptive`](https://github.com/LinZhihao-723/spider/tree/em-process-pool-adaptive) combines it with the new scheduler, and also sends `num_executors`.

```mermaid
flowchart LR
    SC["Scheduler"] -- "one request<br/>per main loop" --> LOOPS
    subgraph EM["Execution manager: one ID, one heartbeat"]
        LOOPS["Main loop 1<br/>...<br/>Main loop N"] --> POOL["Process pool"]
        POOL --> P1["Executor process 1"]
        POOL --> PN["Executor process N"]
    end
    LOOPS -- "register task,<br/>report result" --> ST[("Storage")]
```

**One main loop per executor.** An EM with `N` executors runs `N` copies of the main loop that it has today: ask the scheduler for a task, register it at storage, run it, report the result. So an executor still has at most one request open, which is what the levels of [section 6.5](#65-how-many-tasks-to-queue-floor-trigger-and-target) assume. A loop reports its result in the background and asks for the next task at once, as today.

**What the loops share, and what they don't:**

| | One per EM | One per executor |
|---|---|---|
| Identity | EM ID, resource group | - |
| Liveness | Heartbeats to storage and to the scheduler, session | - |
| Connections | The pools of gRPC connections (`connection_pool_size`) | - |
| Work | List of assignments to acknowledge | Main loop with its request; process that runs the task |

**The process pool.** Each executor is a process of its own, as today, so a task that crashes does not take the EM or the other tasks down with it. The pool starts all processes at the beginning. To run a task, a loop takes an idle process and gives it back afterwards. If the process crashes, exceeds the hard timeout, or sends an invalid answer, the pool kills it and starts a new one, while the others keep running.

**Acknowledging assignments.** The scheduler remembers which assignments an EM holds, so that it can schedule them again if the EM dies. An EM acknowledges an assignment with its next request. With several loops, the open acknowledgements go into one shared list, and each request of any loop takes one of them along. Every request brings at most one new assignment and takes one acknowledgement away, so the list stays short.

**Shutdown.** This needs more care than with one executor, because some loops may be waiting for a task while others are running one:

1. All loops stop asking for tasks. Tasks that already run continue.
2. As soon as no loop is asking for or registering a task, the EM leaves the scheduler, together with the remaining acknowledgements. The scheduler does not have to wait for the running tasks, and does not hand them out again.
3. The running tasks finish, and their results are reported. The heartbeats to storage continue until then, so that storage does not take the EM for dead.
4. The EM waits up to 5 s for the last reports, and exits.

**When something fails:**

| Event | What happens |
|---|---|
| A task crashes, or exceeds its hard timeout | Only its process is replaced. The failure is reported to storage, as today |
| A process cannot be started again | The EM stops. Its running tasks finish first |
| Storage reports an error that the EM cannot handle, in one loop | The EM stops, as today. Its running tasks finish first |
| Storage has restarted (new session) | All loops drop old assignments, and the results of all old tasks |
| The EM dies | **All** of its tasks have to run again, not only one |

**Configuration.** `task_executor.num_executors` in the configuration of the EM, `SPIDER_WORKER_NUM_EXECUTORS` for Docker Compose, and `num_executors` in the values of the Helm chart. There is at least one connection per executor to the scheduler and to storage, even if `connection_pool_size` is smaller.

**What to consider when choosing the number:**

- **For more executors per EM:** fewer registrations, heartbeats, connections, and containers for the same number of cores. It is also what makes several tasks per request possible ([section 14](#14-future-work)).
- **For fewer executors per EM:** less work is lost when an EM dies, and a fleet can grow and shrink in smaller steps. Limits for CPU and memory of a container apply to all its executors together.

All 993 tests pass on the combined branch. They cover tasks that overlap, crashes and timeouts next to running tasks, session changes, and shutdown under load.

## 7. Complete examples

### 7.1 A job with many small steps next to a large job

16 executors, and two jobs of the same group. *Job A* has thousands of ready tasks that each take 100 ms. *Job C* is a chain: each of its steps is one task, and the next step becomes ready when the previous one has finished.

**Today**, take a queue of 128, a size that one might choose for 16 executors to be on the safe side. Job A keeps 64 tasks queued, half of the capacity. A step of C becomes ready, waits for the poll and the tick, and then joins the back of the queue. The 64 tasks in front of it need four rounds of the 16 executors, about 400 ms. This repeats for *every* step. With the shipped queue of 32, it is 16 tasks and about 100 ms.

**New:**

1. The step becomes ready. Storage answers the open poll at once.
2. The core gives job C a lane next to the lane of A. The 44 queued tasks of A stay where they are.
3. The next or the second-next request takes the step. With 16 executors and 100 ms tasks that end at different times, an executor becomes free about every 6 ms.
4. The step finishes, and the next one takes the same path.

The waiting time for each step falls from about 400 ms (or 100 ms) to about 10 ms. The total amount of work is the same, so job A finishes at about the same time as before.

These numbers are computed, not measured. The measured cases with the same effect are the late jobs in [section 9.1](#91-against-each-static-tuning).

### 7.2 The whole fleet asks at once

1024 executors, plenty of buffered tasks, and between 2,560 and 2,816 tasks queued.

1. All executors finish at the same moment and send 1024 requests.
2. Each request takes a hint, a claim, and a task. Nobody waits, and at least 1,536 tasks are left: the floor.
3. The first request that finds the depth below 2,560 wakes the core. The others see that the signal is no longer armed.
4. The core fills the queue up to 2,816 again, in one or a few refills.

Even if another 512 requests arrive before the refill, all of them find a task: 1,536 requests in total against at least 2,560 queued tasks.

### 7.3 A lone task on an idle fleet

64 executors wait, and nothing is queued. A job with one task arrives.

1. Storage answers the poll at once, and the core wakes up.
2. The core queues the task and publishes one claim and one hint.
3. The hint wakes the general request that has waited longest. It takes the claim and the task.

No timer is involved. We measured 0.35 ms from ready to dispatched, against 10.6 ms today.

## 8. The single-lock version

Most of sections 6.3 to 6.9 exists because of one requirement: requests must not wait for each other on a lock (requirement 6). Without a lock, requests cannot search the buffer of the core. So the core has to prepare tasks *in advance*, in a structure that many requests can use at once. That leads to lanes, claims, hints, levels, the refill, and the executor count.

We also built the obvious alternative: **put everything behind one lock, and let each request pick its task directly from the buffer.** There is nothing to prepare, so there is no second storage place, no queue size, and no refill. Requirement 1 is met without effort, since every buffered task can be taken at once. Pinned executors need no reserve either, because general requests cannot empty a prepared queue: as long as the group has buffered tasks, a pinned request gets one. Sections 6.1, 6.2, 6.10, and 6.11 stay, in simpler form.

```mermaid
flowchart LR
    ST[("Storage")] -- "long poll,<br/>as in 6.1" --> LINK["Inbound link"]
    LINK --> CORE["Core"]
    CORE -- "adds tasks,<br/>removes ended jobs" --> LOCK["One lock:<br/>groups, jobs, tasks,<br/>waiting requests"]
    LOCK -- "each request picks<br/>the next group, next job" --> EM["Execution managers"]
```

The shared state, slightly simplified ([code](https://github.com/LinZhihao-723/spider/blob/3b3f5ec88a11e5ae7d0f287488ae0546b747c834/components/spider-scheduler/src/core_impl/single_lock_round_robin/mod.rs)):

```rust
struct State {
    // For each group: its commit and cleanup tasks, and the ring of its job IDs.
    groups: HashMap<ResourceGroupId, Group>,
    group_ring: VecDeque<ResourceGroupId>,
    // For each job: the queue of its tasks, and the set of their numbers.
    jobs: HashMap<JobId, Job>,
    // Waiting requests by the group they are pinned to, or `None` for general ones, oldest first.
    // The core sends the task through the `oneshot` channel of the request.
    waiting: HashMap<Option<ResourceGroupId>, BTreeMap<u64, oneshot::Sender<TaskAssignment>>>,
    // The position of the next waiting request. It has nothing to do with the tickets of 6.4.
    next_ticket: u64,
    session_id: SessionId,
    id_issuer: TaskAssignmentIdIssuer,
}
```

A *ring* is a list whose first entry is next, and goes to the back after its turn.

*The running example:* the group's ring is `[A]`, and A has 100 tasks. A request locks the state, takes the first task of A, and puts A at the back of the ring. Then job B arrives, and the ring is `[A, B]`. The next request takes from A, the one after that from B, and so on: the same order as with lanes.

- **Take.** A general request takes the first group of the group ring, takes one of its tasks, and puts the group at the back. A group without tasks leaves the ring. A pinned request goes directly to its group and does not move the ring. Inside a group, commit and cleanup tasks go first. Otherwise the first job of its ring gives one task and goes to the back, or is removed with its last task.
- **Wait.** A request that finds nothing adds itself to `waiting` before it releases the lock, so it cannot miss a task.
- **Add.** A new group or job joins its ring at the back. The core adds at most 512 tasks each time it takes the lock. Before it releases the lock, it hands tasks of that group to waiting requests: first those pinned to the group, then general ones, the oldest first in each case.
- **Close.** The core removes the job from the map under the lock and frees it afterwards. Its ID stays in the ring until a request finds it there and skips it, with the lock held.
- **Session change.** The core swaps in an empty state and frees the old one outside the lock. All waiting requests stay.
- **Cancelled request.** It is removed from the waiting requests. If it was already given a task, the task goes back to the core, which adds it again unless its job has closed or its session has ended.
- **Memory.** The job map is allocated in advance for up to 1,048,576 jobs, and again for each new session, since growing it would block all requests.

**To be added: the check after a wakeup.** Here, a waiting request receives a finished assignment, and its job may close or its session may end before the request runs. We suggest the following, which is not built or measured. When a waiting request receives its task, it takes the lock again. If the session of the task is old, or the job has moved past it according to its tombstone, the request drops the task. It then takes another one, or waits for the rest of its time. For this, the tombstones must move behind the lock; today only the core can see them.

**Is the lock a bottleneck?** The results are mixed:

- In the plain throughput test with 1024 EMs and 0 ms tasks, there is no sign of it. The single lock reaches 322,515 tasks/s and the lanes 319,527. The limit of the gRPC service, measured with a FIFO queue without any policy, is about 329,183. On 4 CPUs, all of them reach about 123,000.
- With 500,000 one-task jobs arriving, the single lock is 10% slower than the lanes. With 300,000 on top of a larger backlog, it is 8% faster. We did not examine why ([section 10](#10-open-decision-lanes-or-a-single-lock)).
- Today's scheduler shows no clear sign of lock contention either. With a queue of 4096, it reaches 93% of the FIFO queue without a policy at 1024 EMs. Contention could be part of that gap. On 4 CPUs, its CPU time per task is the same (32.3 against 32.8 us).

We took no lock profile and did not measure how long the lock is held, and larger machines could behave differently. But from what we measured, speed alone is not a reason to avoid a lock.

[Section 10](#10-open-decision-lanes-or-a-single-lock) compares the two versions.

## 9. Results

**Main workloads.** The IDs are those of the harness.

| Workload | Description | ID |
|---|---|---|
| Throughput | One job with 16,384 tasks kept ready. With 0 ms tasks, an EM asks for the next one at once | W1 |
| Late job | One older job keeps 8,192 tasks ready. Then 5 jobs (3 with 1 s tasks) arrive one after another, and the time to each one's first dispatch is measured | W2; W11 with more older jobs |
| Lone task | 100 one-task jobs, 20 to 60 ms apart, on 64 idle EMs | W3 |
| Chain; rounds of 64 | 100 rounds of one 5 ms task, or 40 rounds of 64. A round becomes ready when the previous one has finished. *Ideal* is the sum of the longest task of each round | W4 |
| Cancellation | Two jobs with about 5,000 ready tasks of 10 ms each, on 64 EMs. One of them is cancelled | W5 |
| Simultaneous calls | 200 rounds, 20 ms apart, in which all EMs make 1.0 or 1.5 calls each at the same moment (pinned EMs 1 ms after general ones), without waiting for a task | W9 |

In *lockstep*, all EMs start their tasks at the same moment. With *spread*, they start at different moments. Late jobs run in lockstep unless "spread" is stated.

**Method.** The harness starts a real scheduler binary and connects it over gRPC to mock storage and mock EMs. All variants of a case ran back to back in rotating order, one run at a time. Cells are medians, with `[min, max]` where the spread matters. `RUST_LOG=warn` unless stated. n = 3, or 5 for the late-job and lone-task rows of 9.1, bursts, one-task jobs (section 10), 4 CPUs, logging, and `nn`. Each harness run checks that every task is dispatched exactly once: this held in all of the 1,924 runs (417 million dispatches), except the 3 in which the current scheduler exits on the 1M backlog. Full tables: [`results/final`](https://github.com/LinZhihao-723/spider/blob/7af1db527963e054e372f4c00786d4090ef30b3f/components/spider-scheduler-bench/results/final/README.md).

**Caveats.**

- One machine: a Ryzen 9 9950X3D with 32 threads, WSL2, no real network. Harness and scheduler share the CPUs. With 0 ms tasks at 1024 EMs, the harness and gRPC are close to their limit.
- The clock of the VM ran at 0.90 to 1.05x real time during the main comparison. Throughput is corrected (except in the row with only pinned EMs), durations are not. Compare numbers within a table, not between tables. This is why the comparisons in sections 6 and 9.4 show different values for the same prototype.
- `null` is a FIFO queue without any policy inside the harness. It shows roughly the limit of the setup, although some policies are faster at 256 EMs.

### 9.1 Against each static tuning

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

`cap32` cannot keep up with 20,000 tasks/s, so its CPU per task is not comparable. With a 1 ms round trip to storage, the CPU per task of the lanes falls to 67.8 us, against 82.3 us for `cap4096`.

### 9.2 Throughput and simultaneous calls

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

**`nn` end-to-end test** (real storage and EMs, MariaDB, 16 EMs). Storage and the EMs are those of the prototype branch in all columns; only the scheduler differs, so `cap32` is not a run of the complete shipped system.

| | `cap32` | `cap4096` | Lanes |
|---|---|---|---|
| Test duration | 61.8 s [61.7, 61.9] | 11.7 s [11.5, 11.8] | 11.6 s [11.6, 11.8] |
| Scheduler CPU | 25.3 s | 21.1 s | 22.9 s |

The single lock and `tuned` were not run in this test. **The gain comes from the queue size**, and `cap4096` gets all of it.

**The logging gain is separate from the policy** (1024 EMs, 0 ms tasks, `RUST_LOG=info`): 47,137 tasks/s for the current binary with `cap4096`, 316,522 for the *same policy* in the binary with quieter logging, and 325,258 for the lanes.

**Where the new versions do not win.** No single tuning of today's scheduler is best in all rows, but in some rows one of them is as good or better:

- **Throughput and the `nn` test.** Raising only `dispatch_queue_capacity` to 4096 gives nearly all of the gain. At the shipped log level, however, that setting stops at 47,137 tasks/s until per-request logging is reduced ([PR 2](#13-implementation-plan)). The lanes are 2 to 5% faster than it at 1024 EMs with 0 ms tasks and equal elsewhere, and use 9% more scheduler CPU in `nn`.
- **CPU when single tasks trickle in.** At 20,000 single tasks/s without network delay, both prototypes use 129 us of scheduler CPU per task, against 83 us for a queue of 4096.
- **1 s tasks in lockstep** (all executors start their tasks at the same moment). A late job waits about 889 ms at 1024 EMs, because no executor is free earlier. The shipped defaults need 16 ms, but only because they leave part of the fleet idle.
- **More busy jobs in one group than the limit of active jobs** (lanes only). The jobs beyond it have to wait.

### 9.3 Targets that were missed

Requirement 1 was met: in all runs with simultaneous calls, no call was turned away while tasks were buffered. Besides the requirements, we had set targets for the prototype before the final runs. It missed these:

| Target | Measured |
|---|---|
| The queue never falls below 1.5 x executors with 0 ms tasks | Lowest margin -12 [-24, 2] entries at 16 EMs (floor 24) and -30 [-96, -17] at 64 EMs (floor 96). The queue was empty once in each case. At 256 and 1024 EMs it stayed above the floor |
| Late job starts within 5 ms at 16 EMs, 20 ms tasks | 6.68 ms in lockstep, 5.95 ms spread. The job is next in line and waits for an executor. The other fleet sizes pass |
| Late job starts within 50 ms, 256 EMs, 1 s tasks | 4.94 ms spread, but 889 ms in lockstep |
| Single-task jobs start within 5 ms at 16 EMs, before the fleet grows to 1024 | 7.51 ms [3.95, 7.64]. After shrinking back to 16: 3.41 ms |

The queue also fell below the floor in bursts of 1.5 calls per EM, by up to 16% of it without pinned EMs. With pinned EMs, the lowest margin was -33 entries (64 pinned, reserve floor 96) and -125 (256 pinned, reserve floor 384). The statistics do not record which part fell short. If it was the reserve, that is about a third of its floor, as expected: 1.5 calls per executor take 1.5 `E` tasks from a queue that holds 2.5 `E`, which leaves `E`, or 0.5 `E` below the floor. The queue was found empty once more while hundreds of thousands of one-task jobs arrived.
The lanes prototype had one more mechanism against such dips, the *adaptive headroom*: it raised trigger and target for a while when refills came late. It is not part of the design. Without it, throughput changes by less than 2% and still no simultaneous call is turned away, but the queue ran empty for moments at 1024 EMs with 0 ms tasks.

### 9.4 What each part contributes

We turned off one part of the lanes prototype at a time (n=3):

| Problem | Part of the design | With it, against without it |
|---|---|---|
| Fixed queue size, manual tuning | Levels follow the executor count | Empty answers at 1.5 calls per EM and 1024 EMs: 0% against 69.9% with a fixed queue of 32 and 3.03% with 1024 |
| Long queues delay late jobs, general EMs starve pinned ones | Order chosen at dequeue, reserve for pinned EMs | Late job, 256 EMs: 1.46 against 57.9 ms (FIFO). Pinned calls, 64 groups: 0% against 30.7% empty (no reserve) |
| Fixed tick | Event-driven refills | Against a 5 ms tick: lone task 0.37 against 3.44 ms, chain 1.07x against 1.64x, 256 EMs with 0 ms tasks 287,833 against 187,579 tasks/s. No difference in throughput at 1024 EMs |
| Fixed poll interval | `PollInbound` | Against the old polls: lone task 0.37 against 5.71 ms, chain 1.07x against 1.90x, idle polls 1 against 259 per second |
| No news about failed and cancelled jobs | Termination queue, `close_job` | 1 [0, 1] against 4,954 tasks dispatched after cancellation |

The original request was to fix the five problems of [section 3](#what-goes-wrong) while meeting requirements 1, 2, 6, and 9. **These parts go beyond it:**

- *Needed by the fixes:* the order chosen at dequeue; levels and a reserve per group; acknowledgement, fencing, and a separate connection for the long poll; waking the core on inbound updates and rescheduled tasks; batches of at most 8,192 tasks, which also fix the crash at 1M tasks; promotion limits and refills during updates (lanes only).
- *Useful, but independent:* per-request events at `debug`, and 256 instead of 16 jobs that take turns.
- *Not needed, and not part of the design:* adaptive headroom ([section 9.3](#93-targets-that-were-missed)), the fallback to the old polls, statistics, and experiment switches.

### 9.5 Not covered

Several machines or a real network; real services with more than 16 EMs or with pinned EMs; multi-socket hosts; CPUs other than x86, which matters for the memory ordering of the lanes; the single lock and `tuned` in `nn`; EMs with several executors in this benchmark. We did not profile the core, so two causes remain open: why passes become slow when many jobs arrive, and why the queue ran empty at 16 and 64 EMs.

## 10. Open decision: lanes or a single lock

[Requirement 6](#4-requirements) says that requests are not serialized on a shared lock. Lanes ([sections 6.3 to 6.9](#63-queueing-lanes-claims-and-hints)) meet it. The single lock ([section 8](#8-the-single-lock-version)) does not, but has the same order of tasks with a much simpler structure. Transport and termination are the same in both.

| | Lanes ([`adaptive_round_robin`](https://github.com/LinZhihao-723/spider/tree/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin)) | Single lock ([`single_lock_round_robin`](https://github.com/LinZhihao-723/spider/blob/3b3f5ec88a11e5ae7d0f287488ae0546b747c834/components/spider-scheduler/src/core_impl/single_lock_round_robin/mod.rs)) |
|---|---|---|
| Requests | Never take an exclusive lock to pop a task. They share up to two read locks. Requests that have to wait take the short internal lock of a tokio semaphore | Each request holds one lock while it picks its task |
| Code, without tests, comments, and blank lines | 2,106 lines, plus 199 for executor counting. Includes statistics and experiment switches | 481 lines, plus 118 shared with the lanes version |
| Parts that need care | Claims, reserve, hints, levels, wakeup signal, refill limits; correctness depends on memory ordering | Lock hold times; growth of the job map |
| When a request gets no task | The core has not published yet, or nothing is buffered | Nothing is buffered for that request |
| All executors at once get a task (requirement 1) | Needs a queue that is always filled in advance. Met in all tests | Met by construction: every buffered task can be taken at once |
| Limit of active jobs per group | Configurable, default 256 | None |
| Closed job or ended session | Checked again when a request wakes up | **Not checked again**: a task already handed to a waiting request is still dispatched |

Measured differences. In the other cases of the comparison the two are close, mostly with overlapping ranges.

| 1024 EMs, 0 ms tasks, one-task jobs arriving over 1.5 s (n=5) | Lanes | Single lock | FIFO without policy |
|---|---|---|---|
| Backlog of 1M tasks + 300,000 jobs: tasks/s | 304,610 [299,670, 312,626] | **328,203** [325,917, 331,580] | 330,080 |
| p50 / p99 / p99.9 / max of `NextTask`, ms | 2.83 / 10.8 / 14.9 / 31.1 | **2.68 / 9.68 / 13.6 / 22.8** | 2.66 / 9.28 / 13.4 / 28.1 |
| Backlog of 500,000 tasks + 500,000 jobs: tasks/s | **290,186** [287,845, 300,170] | 261,177 [259,591, 263,516] | 328,788 |
| p50 / p99 / p99.9 / max of `NextTask`, ms | **2.91** / 12.5 / 21.8 / 42.2 | 3.60 / **9.66 / 13.3 / 24.5** | 2.69 / 9.31 / 12.8 / 26.6 |

| Other cases | Lanes | Single lock |
|---|---|---|
| 1024 EMs, 0 ms tasks, tasks/s | 319,527 | 322,515 |
| Same, scheduler on 4 CPUs, tasks/s | 123,159 | 123,956 |
| Standing backlog of 1M tasks, 256 EMs, tasks/s | 271,321 [267,933, 276,800] | 261,658 [252,728, 266,114] |
| Late job behind 256 older jobs of its group, p50 | waits until a place is free (over 20 s); 12.6 ms with the limit at 512 | 23.1 ms |
| Empty answers in all burst cases | 0% | 0% |

**For lanes:** they meet the requirement as written. They are 11% faster and have the lower median latency with 500,000 one-task jobs, and are 4% faster on the standing 1M backlog. They drop a task whose job closes while a request wakes up. They should depend less on contention on many-core or multi-socket machines, but their requests also share several atomic counters and two read locks; this was not measured for either version.

**For the single lock:** about a quarter of the code, no job limit, no executor counting, and no queue that must be kept filled. It is 8% faster with 300,000 one-task jobs, and has the lower p99, p99.9, and maximum latency in both cases of the workload that we designed to hurt a lock.

**What is still open.** The single lock has not been measured with the check after a wakeup that it still needs. We did not measure how long the lock is held. The code sizes above are those of the prototypes: the lanes would shrink in the *reduced form*, which leaves out the parts that showed no benefit ([list](#what-to-keep-from-the-prototype)), and the single lock would grow a little. Neither has been built.

**Recommendation.** If the project owner is willing to relax the no-lock requirement, implement the single lock, on three conditions: check the job and session again after a request wakes up ([section 8](#8-the-single-lock-version); two prototype tests are marked `#[ignore]` for this), test it in the `nn` test, and measure how long the lock is held after very many jobs close, because closed jobs are skipped while the lock is held. The single lock also makes requirement 2 unnecessary and does not use `num_executors` (requirement 9). Confirm that both can go, or add the field without using it. If the no-lock requirement stands, implement the lanes in the reduced form of [section 13](#13-implementation-plan). The first four PRs are the same either way.

## 11. Known limitations

**Accepted by the project owner for now: fairness counts dispatches, not executor time.** Two jobs that take turns get the same number of dispatches. If one has 10 ms tasks and the other 1 s tasks, the first holds only `10 / (10 + 1000)`, about 1%, of the executors. This is arithmetic, not a measurement. The current policy behaves the same way. A possible later improvement is to prefer the group, and then the job, with the fewest outstanding assignments.

Pinned dispatches show the same effect between groups: they are not charged to their group. With 64 EMs pinned to one of four groups and 192 general EMs, that group gets 43.7% of all dispatches instead of 25%. The current policy with a deep queue gives 43.3%.

| Limitation | Measured | Applies to |
|---|---|---|
| Passes become slow when many jobs arrive | Mostly 2 to 5 passes per 100 ms (at worst 1 or fewer) instead of about 100, until 1 to 2 s after the last job has arrived, with refills in between. Maximum `NextTask` latency 42.2 ms with 500,000 one-task jobs, against 24.5 ms for the single lock | Lanes |
| A task handed to a waiting request is dispatched even if its job closes first | 0 [0, 7] tasks after a cancellation with a cleanup task. Lanes showed 0 [0, 0], and 3 [1, 10] in another block | Single lock |
| Storage's ready lane is one FIFO for all jobs | Not measured. A job behind more than 1,048,576 undispatched tasks waits in storage | Both, as today |
| If an EM disconnects between dequeue and `assign`, the assignment is not tracked | Not measured. [Same window as today](https://github.com/y-scope/spider/blob/fc50d33a0d08eceae6e877a0b84f03702550a034/components/spider-scheduler/src/service.rs#L96-L121) | Both, as today |
| Jobs beyond the limit of active jobs wait until a place is free. Jobs that return from idle go first | A new job behind 256 busy ones had not started after 20 s | Lanes |
| One active scheduler | The newest wins and the older one exits. If the older one is restarted, it registers again and replaces the newer one | Both |

Described elsewhere: the 889 ms wait of a late job behind 1 s tasks, since running tasks are not preempted ([section 9.3](#93-targets-that-were-missed)); more scheduler CPU for a trickle of single tasks (129 against 83 us per task) and for the lanes in `nn` (22.9 against 21.1 s).

## 12. Alternatives considered

| Alternative | Why not |
|---|---|
| **Only change the configuration** (queue of 4096) | Gets all of the `nn` gain at `RUST_LOG=warn` and is a reasonable stopgap where late jobs do not matter. At the shipped log level it stops at 47,137 tasks/s without PR 2. Late jobs wait 48 to 2,746 ms with 20 ms tasks, polls and terminations are unchanged, and a 1M backlog still stops the scheduler |
| **Queue behind one lock** | Open: [section 10](#10-open-decision-lanes-or-a-single-lock) |
| **Lanes with a fixed queue** | With a queue of 1024, late jobs still start within milliseconds (2.91 against 1.46 ms at 256 EMs, 11.5 against 5.7 ms at 16). But the constant must fit the largest fleet: with 1024, 3.03% of the calls were empty at 1024 EMs. A larger constant was not measured. Only requirement 2 and the reserve for pinned EMs justify the executor count, not the latency of late jobs |
| **FIFO queue that follows the fleet** | Simplest way to keep the floor, but a late job waits about 60 ms with 20 ms tasks and 2.7 to 2.9 s with 1 s tasks ([section 6.4](#64-answering-a-request)) |
| **Faster ticks** | `tuned` uses 1 ms ticks and polls: 727 idle polls/s and 4.01 ms for a lone task |
| **Shorter waits after an empty poll** | Not needed once storage answers on the first entry. A longer wait then only reduces idle load |
| **Stream from storage** | [Section 6.1](#61-receiving-tasks-from-storage) |
| **Several cores that decide in parallel** | Not built. No measurement shows that making decisions is the bottleneck |

Related systems support the main choices:

- **Queue depth.** Dask sends `ceil(factor x threads)` root tasks to a worker, with a default factor of 1.1, and sees little benefit above 2.0 ([documentation](https://distributed.dask.org/en/stable/scheduling-policies.html)).
- **Late decisions.** Sparrow assigns a task only when a worker is ready, because queue length predicts waiting time poorly ([paper](https://people.eecs.berkeley.edu/~matei/papers/2013/sosp_sparrow.pdf)).
- **Long poll.** Kafka ([configuration](https://kafka.apache.org/31/configuration/consumer-configs/)) and SQS ([documentation](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-short-and-long-polling.html)) answer as soon as data is available. The gRPC guide advises streams only for a substantial benefit ([documentation](https://grpc.io/docs/guides/performance/)).
- **Wakeup.** io_uring's kernel poller also sets a flag when it sleeps, and producers notify only then ([manual](https://man7.org/linux/man-pages/man2/io_uring_setup.2.html)).

## 13. Implementation plan

Each PR is useful, or at least harmless, on its own. The current policies stay the default until PR 7.

| # | PR | Scope | Tests | Value alone |
|---|---|---|---|---|
| 1 | fix(spider-scheduler): Limit the entries of one inbound poll so that its response fits the gRPC decoding limit. | Cap `max_items` at 65,536 in the shared inbound reader. Not in the prototype, which only caps its own polls | A backlog above the cap arrives over several polls; the largest response stays below 4 MiB | Fixes the crash at 1M tasks for the current policies |
| 2 | refactor(spider-scheduler): Log per-request events at the debug level. | Five log calls | Existing suite | 47,137 to 316,522 tasks/s at `info`, once the queue is deep enough. Operators lose per-request lines at `info` |
| 3 | feat(spider-storage): Add `PollInbound`, an acknowledged long poll over all inbound lanes. | RPC, `InboundSlot`, resend when the owner changes. No stream. Field 3 of `InboundBatch` stays reserved until PR 6 | [`inbound_tests.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-storage/src/state/service/inbound_tests.rs) without the termination cases, and the gRPC test | Additive; no effect until PR 5 |
| 4 | feat(spider-scheduler): Add the inbound link over `PollInbound`. | Client method, own connection, retries. A missing RPC is a fatal error, so storage must be upgraded before, or together with, the scheduler | Tests in [`inbound_link.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/inbound_link.rs) and [`storage_client/grpc.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/storage_client/grpc.rs), plus one against the real storage service | Error handling is reviewed by itself |
| 5 | feat(spider-scheduler): Add the `adaptive_round_robin` policy. | Opt-in. Includes tombstones and `close_job`, driven by commit and cleanup tasks. With lanes, also idle jobs with their timeout ([section 6.6](#66-the-refill)), which need new tests. The rest depends on the open decision, see below | [Appendix D](#appendix-d-tests-to-carry-over), except what is marked PR 6 | No tuning, late jobs and lone tasks served in milliseconds. Switching and rollback need the [whole configuration block](#switching-and-rollback) |
| 6 | feat(spider-scheduler,spider-storage): Stop dispatching tasks of failed and cancelled jobs. | Termination queue, announcement in the committer, `terminated_job_ids`, and the call of `close_job` for each of them. With lanes, also announcements of jobs that succeed without a commit task, in a list of their own | The parts of appendix D marked PR 6. Only `Failed` and `Cancelled` announce, once; a full termination queue does not block; a full buffer still receives terminations | 4,954 to 1 wasted dispatches in our test |
| 7 | feat(deployment)!: Make `adaptive_round_robin` the default scheduler policy. | Helm, Compose, and configuration docs ([appendix B](#switching-and-rollback)), after a trial with real workloads | End-to-end jobs on the new default, including a restart of storage and of the scheduler | Everyone gets it; old policies stay selectable |
| 8 | refactor(spider-scheduler,spider-storage)!: Remove the old policies and the three polls. | One release later | Remaining suites | One inbound path to maintain |

PRs 1 to 4 do not depend on the open decision and can start now. The benchmark harness is optional. If it is merged, keep the workloads and the exactly-once check, and drop the stream mock, the experiment variants, and the raw results.

**PR 5 with the single lock** is one PR: the queue, tombstones, and a small event loop. It must also check the job and session after a request wakes up ([section 8](#8-the-single-lock-version)). A name that does not mention "adaptive" would fit better.

**PR 5 with lanes** should be split:

- 5a: `CoreSignal`, the executor count, and the dispatch queue with claims and hints, not yet used.
- 5b: the core with levels, reserve, lane share, and promotion limits, as an opt-in policy.
- 5c: the `num_executors` field, together with the EM change that sends it (branch `em-process-pool-adaptive`, commit `fb6237ea`).

**The EM with several executors** is a separate series of PRs ([section 6.14](#614-an-execution-manager-with-several-executors)). It does not depend on the open decision or on the new scheduler, and can start now:

| PR | Scope |
|---|---|
| feat(spider-execution-manager): Support running several task executors per execution manager. | Process pool, main loops, shared acknowledgements, shutdown, tests |
| feat(deployment): Expose the number of task executors per execution manager in the Helm chart and Compose. | Settings, default 1 |

### What to keep from the prototype

| Part | Lanes | Single lock | Reason |
|---|---|---|---|
| `PollInbound`, acknowledgement, fencing, own connection | Keep | Keep | Lone tasks and chains; no lost batches |
| Termination queue, tombstones | Keep | Keep | 4,954 to 1 wasted dispatches |
| Bitmap set for buffered task indices | Keep | Keep | Small and isolated; avoids growing a large hash set |
| Lanes, claims, hints | Keep | Drop | Late jobs |
| Levels, reserve, executor count | Keep | Drop | Empty answers |
| Wakeup signal | Simplify | Drop | `Notify` already merges wakeups. Measure whether the armed flag is worth it |
| Promotion limits | Simplify | Drop | The cause is that a refill visits every active lane. A list of only the lanes that need tasks would remove most of the rules |
| Refills while an update is applied | Simplify | Drop | Try smaller batches first, for example 1,024 entries |
| Fencing of schedulers that never registered here | Simplify | Simplify | Rejecting them and registering again would remove one of two resend paths. Not prototyped |
| Statistics | Simplify | Drop | Keep depth and executor count at `debug` |
| Adaptive headroom | Drop | Drop | No effect that a caller notices ([section 9.3](#93-targets-that-were-missed)) |
| Missing part of a reserve, queued as shared claims | Drop, after repeating the tests with pinned EMs | Drop | It keeps the total at 1.5 x executors, which is no longer required. Not measured without it |
| Publishing claims in steps of 256, reuse of lanes, sharded job maps, preallocated job table | Drop | Drop, but keep the preallocated job map | No test or benchmark shows a benefit for the lanes. With one lock, growing the map would block all requests; the memory use of the preallocated map was not measured |
| Stream, legacy fallback, experiment switches, ticking core | Drop | Drop | Served the comparison |

The combination of simplifications has not been built or measured. Repeat the burst, late-job, and one-task-job cases after them.

## 14. Future work

These ideas are not part of this proposal. They matter for fleets that are much larger, or have much shorter tasks, than those measured here.

**Where the limit is.** The load on the scheduler is about the number of executors divided by the duration of a task: 1,000 executors with 100 ms tasks need 10,000 tasks/s, and 10,000 executors with 10 ms tasks need 1,000,000. Every dispatch is one gRPC call, which costs about 35 us of CPU on the machine of the benchmark, nearly all of it outside the policy. On 4 CPUs, this machine reaches about 123,000 tasks/s. CPUs in a cloud are usually slower, and a real network adds a round trip to each call. Storage also handles several calls per task, and may be the first limit. This was not measured.

| Idea | What it brings | What to consider |
|---|---|---|
| **Several tasks per request.** An EM with several executors asks for several tasks in one `NextTask` call | Fewer calls: up to 16 times fewer for an EM with 16 executors. With the single lock, the lock is also taken less often | The request needs a maximum number of tasks, and the response a list. The levels must cover the larger requests. An EM must not take more than it can start soon, or late jobs wait longer |
| **Ask early.** An executor asks for its next task before the current one has finished | Hides the round trip and the time in the scheduler | A task that waits in an EM is no longer in the rotation, so a late job can wait for up to one more task per executor. If the EM dies, more tasks have to be scheduled again |
| **Several schedulers.** Each scheduler serves some of the resource groups | Scales beyond one process | Storage must split the ready tasks by group, and accept one owner of the polls per part instead of one in total. General EMs must ask several schedulers |

The first idea is best considered early: a list in the `NextTask` response is easy to add to the protocol now, and hard to add once EMs depend on single answers.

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
| `UNIMPLEMENTED` | Old storage | Exits (the prototype falls back to the old polls) |
| Other | Defect | Exits |

With lanes only, [`scheduler.proto`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-proto/scheduler/scheduler.proto):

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
| `inbound_transport` | `auto` | Same | Drop: there is only the long poll |
| `stats_interval_ms` | 0 | - | Drop, or replace by gauges |
| `ablation.*` | off | - | Drop |

| Constant | Value |
|---|---|
| Target above trigger | `ceil(E / 4)` |
| Smallest lane share | 2 tasks |
| Core safety tick | 100 ms |
| Time between refills during an update | Duration of the last refill, 0.2 to 1 ms |
| Largest batch | 8,192 tasks and 4,096 terminations |
| Termination queue | 65,536 job IDs |
| Poll wait while the buffer is full | 10 ms |
| Smallest time between two empty polls | 10 ms |
| Retry delay | 10 ms, doubling to 1 s |
| Client deadline of a poll | Its wait + 5 s |
| Connect timeout; keepalive interval and timeout of the poll connection | 1 s; 2 s each |

### Switching and rollback

Changing only `policy` is not enough. The new policy rejects unknown keys, so the scheduler stops at startup if one of the old ones remains. Helm merges the user's values with the defaults of the chart, which contain all of these keys:

| Key in the chart today | For the new policy |
|---|---|
| `dispatch_queue_capacity`, `tick_interval_ms`, `commit_ready_task_capacity`, `cleanup_ready_task_capacity` | Remove |
| `active_job_list_capacity: 16` | Change to 256, or remove. If it stays, the scheduler starts, but a 17th job in a group starves again. With the single lock: remove |
| `storage_poll_timeout_ms: 10` | Change to 1,000, or remove. If it stays, the scheduler starts, but polls storage about every 10 ms when idle |
| `ready_task_capacity`, `finalizing_job_expiration_timeout_sec` | Keep |

Helm values that select the lanes while the chart still has the old defaults (checked with `helm template` and the prototype's scheduler binary):

```yaml
spiderConfig:
  scheduler:
    runtime:
      scheduler:
        policy: "adaptive_round_robin"
        config:
          active_job_list_capacity: 256
          storage_poll_timeout_ms: 1000
          cleanup_ready_task_capacity: null
          commit_ready_task_capacity: null
          dispatch_queue_capacity: null
          tick_interval_ms: null
```

- **Compose** has one configuration file per policy. Add one for the new policy, which `SPIDER_SCHEDULER_POLICY` then selects.
- **PR 7** should ship an empty `config: {}` in the chart, since all fields have defaults. Users who have one of the removed keys in their own values must delete it, including the `null` entries of the example above. Without a chart default, Helm passes `null` through, and the scheduler rejects the key and exits.
- **Rollback after PR 7** needs all eight keys of the old policy, because it has no defaults for missing keys. It ignores keys that it does not know.

## Appendix C: Refills and correctness

This appendix completes [section 6](#6-the-design-step-by-step) for the lanes: what keeps refills fast under load, and why the design is correct. Only invariant 4 and the paragraph on transport also apply to the single lock.

### Keeping refills short

A refill must not take so long that the queue runs dry meanwhile:

- **Lane share.** Each job keeps an equal share of its group's target queued, at least 2 tasks. A new job gets its share at once, even if that exceeds the target for a while.
- **Promotion limits.** Jobs that do not take turns yet are *pending*. A refill [promotes](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L673-L706) only some of them, and at most 16,384 small jobs (up to 64 tasks) take turns over all groups. The limit of active jobs is not hard: if the active jobs cannot fill the queue, more are promoted.
- **Refills while an update is applied.** One batch can contain 8,192 one-task jobs. The core [refills between entries](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L575-L588) if needed, 0.2 to 1 ms apart, and yields after each such refill.

### Correctness

The following has been reasoned through and tested, but not model-checked. x86 cannot disprove the memory-ordering argument, so add a `loom` test for hints and the wakeup signal.

**Invariants**

1. **A claim always has a task.** Per group: queued tasks = free claims + claims held by requests that have not popped yet. The core [pushes tasks and publishes lanes before it adds claims](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/core.rs#L1314-L1337). A request takes a claim before it pops. `close_job` takes one claim for each task that it removes. `pop_item` can therefore scan again until it finds a task: if another request took "its" task, that request's own task is still there.
2. **Every shared claim is covered by a hint.** After each refill, `living hints >= shared claims`. The core [reads the claims first, then the hints](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/dispatch_queue.rs#L215-L227), and adds the difference. A request first lowers the hint count, then looks for claims. Either the core sees the lowered count, or the request sees the claim. A surplus hint costs one empty scan.
3. **The total number of shared claims never drops below zero.** It is raised before the group's count, and lowered after it.
4. **Phases only rise** ([section 6.10](#610-when-a-job-ends)). A job goes from open to commit, cleanup, or terminated, and never back. A task of an earlier phase than the job's tombstone is dropped.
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

**The single lock** needs none of the arguments about memory ordering, since every change to groups, jobs, waiting requests, and the session happens under the lock ([section 8](#8-the-single-lock-version)).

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
| Termination | `terminated_job_leaves_the_queue_which_is_refilled_at_once` (PR 6) |
| Finalization and closed jobs | `assignment_popped_while_its_job_closes_is_dropped`, `finalization_closes_the_job_and_goes_first` |
| Session change, reschedule, duplicates | `session_bump_discards_the_queue_but_not_general_requests`, `rescheduled_assignments_are_dispatched_again`, `buffered_duplicates_are_ignored` |
| Fleet changes | `queue_follows_the_fleet`, `departed_pinned_executors_leave_no_reserve` |
| Everything at once | `every_live_task_is_delivered_exactly_once_under_stress` |

These are in [`adaptive_round_robin/tests.rs`](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler/src/core_impl/adaptive_round_robin/tests.rs). The termination cases in `queue_is_refilled_while_an_update_is_applied`, `rescheduled_assignments_are_dispatched_again`, and `every_live_task_is_delivered_exactly_once_under_stress` also belong to PR 6. The single lock has [its own version](https://github.com/LinZhihao-723/spider/blob/3b3f5ec88a11e5ae7d0f287488ae0546b747c834/components/spider-scheduler/src/core_impl/single_lock_round_robin/tests.rs) of those that apply, including two ignored tests for the missing check after a wakeup. `dequeues_alone_wake_the_core_below_the_trigger` and `parked_request_of_an_unknown_fleet_is_served` use an experiment switch and must be rewritten; the second needs another way to make every request wait. Transport tests are listed with PRs 3 and 4 in [section 13](#13-implementation-plan).

**Missing tests:**

- Lanes: raising the signal *before* counting the waiting request is a bug that no current test finds.
- Lanes: a `loom` test for hints and signal.
- Single lock: latency of other requests while the lock is held after very many jobs close.
- Both: a burst with 64 groups and pinned executors. With 4 groups, a missing reserve goes unnoticed.

## Appendix E: Reproducing the benchmark

The workloads are described in the [harness README](https://github.com/LinZhihao-723/spider/blob/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components/spider-scheduler-bench/README.md), the final method and all commands in [`results/final/README.md`](https://github.com/LinZhihao-723/spider/blob/7af1db527963e054e372f4c00786d4090ef30b3f/components/spider-scheduler-bench/results/final/README.md).

The measured binaries were built from these commits:

| Build | Commit |
|---|---|
| Current scheduler | `fc50d33a` |
| Prototype and harness | `7fb2aed1`, whose scheduler code equals `55d85afb` |
| Single lock | `3b3f5ec8` |

To repeat the comparison, check out `2c578c45` for the prototype, the harness, and the scripts. Its Rust sources and configurations equal those of `7fb2aed1`, which does not yet contain all scripts.

```bash
# At 2c578c45: builds the harness and NEW. At 3b3f5ec8: builds SINGLE_LOCK.
# At fc50d33a, build only spider-scheduler for OLD.
cargo build --release -p spider-scheduler -p spider-scheduler-bench

cd components/spider-scheduler-bench
# A call stops after about a minute with exit status 3. Repeat it until it returns 0.
scripts/compare.py --harness $HARNESS --old $OLD --new $NEW --single-lock $SINGLE_LOCK \
  --out-dir results/my-run
scripts/summary.py results/my-run
```

Runs that are already in the output directory are skipped, so use an empty one. The machine must be idle: at 1024 EMs, a run uses all of it.

[Section 9](#9-results) lists the IDs of the main workloads. The others are X-backlog-1m (1M backlog), W13 (one-task jobs arriving), W10 (20,000 single tasks/s), W6 (fleet growing and shrinking), W7 (group shares), W12 (all EMs pinned to one group), and W8 (idle).

## Appendix F: File map

In the [prototype](https://github.com/LinZhihao-723/spider/tree/2c578c45fa80423e7e0382c67c0e01fc9114e3c1/components), under `components/`:

| Path | Content |
|---|---|
| `spider-scheduler/src/core_impl/adaptive_round_robin/` | The lanes |
| - `core.rs`, `levels.rs` | Core loop, refill, applying updates; floor, trigger, target |
| - `dispatch_queue.rs` | Lanes, claims, hints, dequeue |
| - `job_table.rs` | Buffered jobs and groups, tombstones, bitmap set. Shared with the single lock |
| - `mod.rs`, `stats.rs` | Configuration, setup, experiment switches; statistics |
| `spider-scheduler/src/fleet.rs` | Executor count, wakeup signal |
| `spider-scheduler/src/service.rs`, `execution_manager_registry.rs` | Where executors are counted and removed |
| `spider-scheduler/src/inbound_link.rs`, `storage_client/grpc.rs` | Polling, acknowledgement, retries; client side of `PollInbound` |
| `spider-storage/src/inbound_queue.rs` | Storage lanes, termination queue, draining a batch |
| `spider-storage/src/state/service/inbound_slot.rs`, `state.rs` | Owner, unacknowledged batch, resend |
| `spider-storage/src/state/tree_committer/round.rs` | Termination announcements |
| `spider-scheduler-bench/` | Harness, scripts, results |

On the branch of the single lock, the policy is in `spider-scheduler/src/core_impl/single_lock_round_robin/mod.rs`.

## Appendix G: Glossary

| Term | Scope | Meaning |
|---|---|---|
| Executor | - | One task slot. An EM has one today, and can have several ([section 6.14](#614-an-execution-manager-with-several-executors)). An executor has at most one request open. `E` is the number of connected executors. |
| General, pinned | EM | A general EM takes tasks of any resource group. A pinned EM takes only tasks of its own group. |
| Core | Global | The one task of the scheduler that applies updates from storage and, with lanes, fills the queue. |
| Session | Global | Storage's restart counter. A new session invalidates all older assignments. |
| Buffered, queued | Task | A buffered task is held by the scheduler but not yet published to a lane. A queued task is in a lane. With the single lock there are no lanes, and requests take buffered tasks directly. |
| Lane | Job | The queued tasks of one job. |
| Claim | Group | The right to take one queued task of a group, but not a particular one. It is either *shared* (any executor may use it) or *reserved*. |
| Reserve | Group | The claims of a group that only executors pinned to that group may use. |
| Hint | Global | A token that wakes one general request. It says that some group probably has a shared claim, but not which. |
| Depth | Shared: global. Reserved: group | The number of claims that no request holds yet. The *shared depth* is the sum over all groups, the *reserved depth* belongs to one group. |
| Levels | Shared: global. Reserved: group | The three depths that control refills. *Floor*: the depth that refills try to keep (1.5 x executors). *Trigger*: a refill starts below it (2.5x). *Target*: a refill stops there (2.75x). |
| Pass | Global | One run of the core loop: apply what arrived, then refill the queue. |
| Late job | Job | A job that arrives while older work keeps every executor busy. |
| Pending, active, idle | Job, limit per group | A pending job is buffered but does not take turns yet. An active job has a lane in the rotation. An idle job has no task at the moment, but keeps its place |
| Tombstone | Job | The note that a job has ended, so that late tasks of it are ignored |
| Signal, armed | Global | The way in which requests wake the core. It only works while it is armed, so that many requests cause one wakeup |
| Lane share | Group, applies to each job | The number of tasks that a refill keeps queued for each active job |
| Inbound link | Global | The part of the scheduler that polls storage |
| Long poll | Global | A poll that storage answers as soon as it has something, or after a maximum time |
| Ring | One global (groups), one per group (jobs) | Single lock only: a list whose first entry is next, and goes to the back after its turn |
| Termination queue | Global, in storage | The queue in which storage keeps the announcements of failed and cancelled jobs |
| Phase | Job | How far a job has come: open, commit, cleanup, or terminated |
