use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering::Relaxed};

/// Global allocator that counts the live bytes while [`enable`] is on.
pub struct Counting;

static ON: AtomicBool = AtomicBool::new(false);
static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

fn add(n: i64) {
    if ON.load(Relaxed) {
        let live = LIVE.fetch_add(n, Relaxed) + n;
        if n > 0 && live > PEAK.load(Relaxed) {
            PEAK.fetch_max(live, Relaxed);
        }
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        add(l.size() as i64);
        unsafe { System.alloc(l) }
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        add(l.size() as i64);
        unsafe { System.alloc_zeroed(l) }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        add(-(l.size() as i64));
    }

    // Counted as if both blocks exist for a moment, which is what happens when the block moves.
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        add(new as i64);
        let q = unsafe { System.realloc(p, l, new) };
        add(-(l.size() as i64));
        q
    }
}

/// Counts memory that doesn't come from this allocator.
pub fn count(n: i64) {
    add(n);
}

pub fn enable() {
    ON.store(true, Relaxed);
}
pub fn live() -> i64 {
    LIVE.load(Relaxed)
}
pub fn peak() -> i64 {
    PEAK.load(Relaxed)
}
pub fn reset_peak() {
    PEAK.store(LIVE.load(Relaxed), Relaxed);
}
