use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use crate::metrics::thread;

/// An amount of memory, divided so that threads rarely touch the same number.
pub struct Quota(Box<[Arc<Share>]>);

#[repr(align(128))]
struct Share {
    free: AtomicUsize,
}

pub struct Taken(Arc<Share>, usize);

impl Quota {
    /// `largest` is the most that is taken at once.
    #[must_use]
    pub fn new(bytes: usize, largest: usize) -> Self {
        let n = (bytes / (2 * largest).max(1)).clamp(1, 64);
        let share = |i| bytes / n + usize::from(i < bytes % n);
        Self((0..n).map(|i| Arc::new(Share { free: AtomicUsize::new(share(i)) })).collect())
    }

    pub fn take(&self, bytes: usize) -> Option<Taken> {
        let (n, first) = (self.0.len(), thread());
        (0..n).map(|i| &self.0[(first + i) % n]).find_map(|s| {
            let r = s.free.fetch_update(Relaxed, Relaxed, |f| f.checked_sub(bytes));
            r.is_ok().then(|| Taken(s.clone(), bytes))
        })
    }

    pub fn free(&self) -> usize {
        self.0.iter().map(|s| s.free.load(Relaxed)).sum()
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.0.free.fetch_add(self.1, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_more_than_there_is() {
        let q = Arc::new(Quota::new(1_000_003, 1000));
        let used = Arc::new(AtomicUsize::new(0));
        let threads: Vec<_> = (0..16)
            .map(|t| {
                let (q, used) = (q.clone(), used.clone());
                std::thread::spawn(move || {
                    let mut held = std::collections::VecDeque::new();
                    for i in 0..200_000 {
                        let n = 1 + (i * 7 + t) % 1000;
                        if let Some(x) = q.take(n) {
                            assert!(used.fetch_add(n, Relaxed) + n <= 1_000_003);
                            held.push_back((x, n));
                        }
                        if held.len() > 200 {
                            let (x, n) = held.pop_front().unwrap();
                            used.fetch_sub(n, Relaxed);
                            drop(x);
                        }
                    }
                    for (x, n) in held {
                        used.fetch_sub(n, Relaxed);
                        drop(x);
                    }
                })
            })
            .collect();
        threads.into_iter().for_each(|t| t.join().unwrap());
        assert_eq!(q.free(), 1_000_003);
        let all: Vec<_> = std::iter::from_fn(|| q.take(1000)).collect();
        assert!(all.len() > 900 && q.take(1000).is_none());
    }
}
