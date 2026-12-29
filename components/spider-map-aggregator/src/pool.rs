use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicUsize, Ordering::Relaxed};

use crate::region::Region;

/// The size up to which every cache may grow.
pub const SMALL: usize = 64 << 10;

/// The memory of all caches of the service.
pub struct Pool {
    cap: usize,
    /// The most that is promised to small caches.
    promise: usize,
    /// Caches that aren't gone yet.
    open: AtomicUsize,
    used: AtomicUsize,
    small_used: AtomicUsize,
    peak: AtomicUsize,
    region: Arc<Region>,
}

impl Pool {
    #[must_use]
    pub fn new(cap: usize, caches_at_once: usize) -> Arc<Self> {
        Self::in_region(cap, caches_at_once, Region::new(cap))
    }

    #[must_use]
    pub fn in_region(cap: usize, caches_at_once: usize, region: Arc<Region>) -> Arc<Self> {
        Arc::new(Self {
            cap,
            promise: (SMALL * caches_at_once).min(cap / 2),
            open: AtomicUsize::new(0),
            used: AtomicUsize::new(0),
            small_used: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            region,
        })
    }

    pub fn region(&self) -> &Arc<Region> {
        &self.region
    }

    pub fn used(&self) -> usize {
        self.used.load(Relaxed)
    }

    pub fn peak(&self) -> usize {
        self.peak.load(Relaxed)
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn open_caches(&self) -> usize {
        self.open.load(Relaxed)
    }

    /// Free memory that only caches up to `SMALL` may take: for those that are open, and a quarter of
    /// all for those that may come.
    fn kept(&self) -> usize {
        let open = SMALL * self.open.load(Relaxed) + self.cap / 4;
        open.min(self.promise).saturating_sub(self.small_used.load(Relaxed))
    }

    fn free_for_large(&self) -> usize {
        self.cap.saturating_sub(self.used() + self.kept())
    }

    fn take(&self, bytes: usize, bound: usize) -> bool {
        let r = self.used.fetch_update(Relaxed, Relaxed, |u| {
            (u + bytes <= bound).then_some(u + bytes)
        });
        if let Ok(u) = r {
            if u + bytes > self.peak.load(Relaxed) {
                self.peak.fetch_max(u + bytes, Relaxed);
            }
        }
        r.is_ok()
    }
}

/// What one cache holds of the pool.
pub struct Account {
    pool: Arc<Pool>,
    size: AtomicUsize,
    cold: AtomicI64,
    hits: AtomicU32,
}

impl Account {
    #[must_use]
    pub fn new(pool: Arc<Pool>) -> Arc<Self> {
        pool.open.fetch_add(1, Relaxed);
        Arc::new(Self {
            pool,
            size: AtomicUsize::new(0),
            cold: AtomicI64::new(0),
            hits: AtomicU32::new(1f32.to_bits()),
        })
    }

    pub fn region(&self) -> &Arc<Region> {
        &self.pool.region
    }

    pub fn size(&self) -> usize {
        self.size.load(Relaxed)
    }

    pub fn cold(&self) -> i64 {
        self.cold.load(Relaxed)
    }

    pub fn add_cold(&self, d: i64) {
        if d != 0 {
            self.cold.fetch_add(d, Relaxed);
        }
    }

    /// Moving average of the share of hits, weight 1/4.
    pub fn saw(&self, hits: usize, pairs: usize) {
        if pairs == 0 {
            return;
        }
        let old = f32::from_bits(self.hits.load(Relaxed));
        let new = 0.75 * old + 0.25 * (hits as f32 / pairs as f32);
        if (new - old).abs() > 1e-3 {
            self.hits.store(new.to_bits(), Relaxed);
        }
    }

    fn allowance(&self) -> f64 {
        let hits = f64::from(f32::from_bits(self.hits.load(Relaxed)));
        self.pool.free_for_large() as f64 * (2.0 * hits).max(0.125)
    }

    /// Whether the cache holds so much more than its share that it has to give memory back.
    pub fn must_shrink(&self) -> bool {
        self.size() > SMALL && self.cold() as f64 > 2.0 * self.allowance()
    }

    /// Takes `new` bytes for a block that replaces one of `old` bytes, which is given back later.
    pub fn take(&self, new: usize, old: usize) -> bool {
        let after = self.size() + new - old.min(new);
        let bound = if after <= SMALL {
            self.pool.cap
        } else {
            if self.cold() as f64 + (new - old.min(new)) as f64 > self.allowance() {
                return false;
            }
            self.pool.cap.saturating_sub(self.pool.kept())
        };
        self.take_up_to(new, bound)
    }

    /// Takes memory for a smaller copy of a block, whatever the share of the cache is.
    pub fn take_to_shrink(&self, new: usize) -> bool {
        self.take_up_to(new, self.pool.cap)
    }

    fn take_up_to(&self, new: usize, bound: usize) -> bool {
        if !self.pool.take(new, bound) {
            return false;
        }
        let s = self.size.fetch_add(new, Relaxed);
        self.pool
            .small_used
            .fetch_add((s + new).min(SMALL) - s.min(SMALL), Relaxed);
        true
    }

    pub fn give(&self, bytes: usize) {
        let s = self.size.fetch_sub(bytes, Relaxed);
        self.pool
            .small_used
            .fetch_sub(s.min(SMALL) - (s - bytes).min(SMALL), Relaxed);
        self.pool.used.fetch_sub(bytes, Relaxed);
    }
}

impl Drop for Account {
    fn drop(&mut self) {
        self.pool.open.fetch_sub(1, Relaxed);
    }
}

/// Bytes of an account that aren't a block.
pub struct Charge(pub Arc<Account>, pub usize);

impl Drop for Charge {
    fn drop(&mut self) {
        self.0.give(self.1);
    }
}
