use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

macro_rules! metrics {
    (sum: $($f:ident),*; max: $($g:ident),* $(,)?) => {
        #[derive(Default)]
        #[repr(align(128))]
        pub struct Shard { $(pub $f: AtomicU64,)* $(pub $g: AtomicU64),* }
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        pub struct Snapshot { $(pub $f: u64,)* $(pub $g: u64),* }
        impl Metrics {
            pub fn snapshot(&self) -> Snapshot {
                let mut s = Snapshot::default();
                for x in &self.0 {
                    $(s.$f += x.$f.load(Relaxed);)*
                    $(s.$g = s.$g.max(x.$g.load(Relaxed));)*
                }
                s
            }
        }
        impl std::ops::Sub for Snapshot {
            type Output = Snapshot;
            fn sub(self, o: Snapshot) -> Snapshot {
                Snapshot { $($f: self.$f - o.$f,)* $($g: self.$g),* }
            }
        }
    };
}
metrics!(
    sum: reports, pairs, hits, inserted, evicted, direct, waits, grows, splits, shrinks, batches,
    front_tx, front_rows, back_tx, back_rows, repeats, already, put_back, busy, deleted_rows,
    jobs_early, job_tx;
    max: longest_read_ns, longest_write_ns,
);

/// Counters, one set per thread so that threads don't share a cache line.
pub struct Metrics([Shard; 64]);

impl Default for Metrics {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Shard::default()))
    }
}

static NEXT: AtomicUsize = AtomicUsize::new(0);
thread_local!(static MINE: Cell<usize> = Cell::new(NEXT.fetch_add(1, Relaxed)));

/// The number of this thread.
pub fn thread() -> usize {
    MINE.with(Cell::get)
}

impl std::fmt::Debug for Metrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.snapshot().fmt(f)
    }
}

impl Metrics {
    pub fn mine(&self) -> &Shard {
        &self.0[thread() % 64]
    }
}

pub fn add(m: &AtomicU64, n: usize) {
    if n != 0 {
        m.fetch_add(n as u64, Relaxed);
    }
}
