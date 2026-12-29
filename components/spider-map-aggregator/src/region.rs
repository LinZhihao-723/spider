use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{
    AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

use parking_lot::Mutex;

use crate::metrics::thread;

const PAGE: usize = 4096;
/// Pieces of 257 bytes to 16 MiB have classes, four for each power of two.
const CLASSES: usize = 64;
/// Lists of free pieces in a class. A thread prefers its own, whose pieces are in its CPU's cache.
const LISTS: usize = 32;
/// `trim` leaves a sixteenth of what was in use as free pieces, and at least this.
const SPARE: usize = 4 << 20;

/// Memory of the operator, straight from the system. Pieces that were given back are used again, or
/// go back to the system as soon as more than `bound` bytes would stay resident. `trim` returns
/// those that weren't needed lately.
pub struct Region {
    bound: usize,
    /// Address space of a class. The system only provides the pages that are used.
    space: usize,
    classes: Box<[Mutex<Class>]>,
    bases: Box<[AtomicUsize]>,
    /// `LISTS` for each class: free pieces whose pages are still there.
    dirty: Box<[List]>,
    resident: AtomicUsize,
    live: AtomicUsize,
    /// The most in use since the last `trim`.
    high: AtomicUsize,
}

#[derive(Default)]
#[repr(align(64))]
struct List(Mutex<Vec<u32>>);

#[derive(Default)]
struct Class {
    next: u32,
    /// Free pieces without pages.
    clean: Vec<u32>,
}

/// A piece of memory. It has to be given back to its region.
struct Piece {
    ptr: NonNull<u8>,
    size: usize,
    /// Class and number. Otherwise the piece is a mapping of its own.
    at: Option<(u32, u32)>,
}

fn class(bytes: usize) -> (usize, usize) {
    let x = bytes.max(257) - 1;
    let top = x.ilog2() as usize;
    let q = x >> (top - 2);
    ((top - 8) * 4 + (q & 3), (q + 1) << (top - 2))
}

/// The size of a piece for `bytes` that can go back to the system by itself, unless it is smaller
/// than a page.
#[must_use]
pub fn piece_for(bytes: usize) -> usize {
    let size = class(bytes).1;
    if size > PAGE { size.next_multiple_of(PAGE) } else { size }
}

/// The largest result of `piece_for` below `size`.
#[must_use]
pub fn piece_below(size: usize) -> usize {
    let x = size - 1;
    let step = 1 << (x.ilog2() - 2);
    let below = x / step * step;
    if below > PAGE { below / PAGE * PAGE } else { below }
}

fn size_of_class(c: usize) -> usize {
    (5 + c % 4) << (c / 4 + 6)
}

fn map(bytes: usize) -> *mut u8 {
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        );
        assert!(p != libc::MAP_FAILED, "mmap: {}", std::io::Error::last_os_error());
        // A huge page would stay resident for one small piece.
        libc::madvise(p, bytes, libc::MADV_NOHUGEPAGE);
        p.cast()
    }
}

impl Region {
    #[must_use]
    pub fn new(bound: usize) -> Arc<Self> {
        Arc::new(Self {
            bound,
            space: (2 * bound).next_multiple_of(PAGE) + (32 << 20),
            classes: (0..CLASSES).map(|_| Mutex::default()).collect(),
            bases: (0..CLASSES).map(|_| AtomicUsize::new(0)).collect(),
            dirty: (0..CLASSES * LISTS).map(|_| List::default()).collect(),
            resident: AtomicUsize::new(0),
            live: AtomicUsize::new(0),
            high: AtomicUsize::new(0),
        })
    }

    pub fn resident(&self) -> usize {
        self.resident.load(Relaxed)
    }

    pub fn live(&self) -> usize {
        self.live.load(Relaxed)
    }

    fn take(&self, bytes: usize) -> Piece {
        let (c, size) = class(bytes);
        let mut piece = None;
        if c < CLASSES {
            let lists = &self.dirty[c * LISTS..][..LISTS];
            let used = (0..LISTS).find_map(|i| lists[(thread() + i) % LISTS].0.lock().pop());
            let base = &self.bases[c];
            if let Some(i) = used {
                piece = Some((base.load(Acquire), i, false));
            } else {
                let mut l = self.classes[c].lock();
                if let Some(i) = l.clean.pop() {
                    piece = Some((base.load(Acquire), i, true));
                } else if (l.next as usize + 1) * size <= self.space {
                    if l.next == 0 {
                        base.store(map(self.space) as usize, Release);
                    }
                    l.next += 1;
                    piece = Some((base.load(Acquire), l.next - 1, true));
                }
            }
        }
        let (p, new) = match piece {
            Some((base, i, new)) => {
                let ptr = NonNull::new((base + i as usize * size) as *mut u8).unwrap();
                (Piece { ptr, size, at: Some((c as u32, i)) }, new)
            }
            None => {
                let size = bytes.next_multiple_of(PAGE);
                (Piece { ptr: NonNull::new(map(size)).unwrap(), size, at: None }, true)
            }
        };
        crate::alloc::count(p.size as i64);
        let live = self.live.fetch_add(p.size, Relaxed) + p.size;
        self.high.fetch_max(live, Relaxed);
        if new && self.resident.fetch_add(p.size, Relaxed) + p.size > self.bound {
            self.release(self.bound);
        }
        p
    }

    fn give(&self, p: &Piece) {
        match p.at {
            Some((c, i)) => self.dirty[c as usize * LISTS + thread() % LISTS].0.lock().push(i),
            None => {
                unsafe { libc::munmap(p.ptr.as_ptr().cast(), p.size) };
                self.resident.fetch_sub(p.size, Relaxed);
            }
        }
        self.live.fetch_sub(p.size, Relaxed);
        crate::alloc::count(-(p.size as i64));
    }

    /// Returns free pieces to the system that weren't needed since the last call.
    pub fn trim(&self) {
        let high = self.high.swap(self.live(), Relaxed);
        self.release(high + (high / 16).max(SPARE));
    }

    /// Gives free pieces back to the system until at most `most` bytes are resident, large ones
    /// first.
    fn release(&self, most: usize) {
        for (n, list) in self.dirty.iter().enumerate().rev() {
            let l = &self.classes[n / LISTS];
            let size = size_of_class(n / LISTS);
            if size % PAGE != 0 {
                continue;
            }
            while self.resident() > most {
                let Some(i) = list.0.lock().pop() else { break };
                let base = self.bases[n / LISTS].load(Acquire);
                let p = (base + i as usize * size) as *mut libc::c_void;
                unsafe { libc::madvise(p, size, libc::MADV_DONTNEED) };
                self.resident.fetch_sub(size, Relaxed);
                l.lock().clean.push(i);
            }
        }
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        for l in &mut self.bases {
            let base = *l.get_mut();
            if base != 0 {
                unsafe { libc::munmap(base as *mut libc::c_void, self.space) };
            }
        }
    }
}

/// A list of fixed capacity, in a region or taken over from a `Vec`.
pub struct Buf<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    capacity: usize,
    from: Option<(Arc<Region>, Piece)>,
    owns: PhantomData<T>,
}

// SAFETY: it owns its memory.
unsafe impl<T: Copy + Send> Send for Buf<T> {}
unsafe impl<T: Copy + Sync> Sync for Buf<T> {}

impl<T: Copy> Buf<T> {
    #[must_use]
    pub fn new(r: &Arc<Region>, capacity: usize) -> Self {
        const { assert!(align_of::<T>() <= 64) };
        let p = r.take((capacity * size_of::<T>()).max(1));
        Self { ptr: p.ptr.cast(), len: 0, capacity, from: Some((r.clone(), p)), owns: PhantomData }
    }

    /// In the region, or in ordinary memory without one.
    #[must_use]
    pub fn with_capacity(r: Option<&Arc<Region>>, capacity: usize) -> Self {
        r.map_or_else(|| Vec::with_capacity(capacity).into(), |r| Self::new(r, capacity))
    }

    pub fn as_non_null(&self) -> NonNull<T> {
        self.ptr
    }

    #[inline]
    pub fn push(&mut self, x: T) {
        assert!(self.len < self.capacity);
        unsafe { self.ptr.as_ptr().add(self.len).write(x) };
        self.len += 1;
    }

    #[inline]
    pub fn extend_from_slice(&mut self, x: &[T]) {
        assert!(x.len() <= self.capacity - self.len);
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), self.ptr.as_ptr().add(self.len), x.len());
        }
        self.len += x.len();
    }
}

impl<T: Copy> From<Vec<T>> for Buf<T> {
    fn from(v: Vec<T>) -> Self {
        let mut v = std::mem::ManuallyDrop::new(v);
        let ptr = NonNull::new(v.as_mut_ptr()).unwrap();
        Self { ptr, len: v.len(), capacity: v.capacity(), from: None, owns: PhantomData }
    }
}

impl<T: Copy> Drop for Buf<T> {
    fn drop(&mut self) {
        match &self.from {
            Some((r, p)) => r.give(p),
            None => drop(unsafe { Vec::from_raw_parts(self.ptr.as_ptr(), self.len, self.capacity) }),
        }
    }
}

impl<T: Copy> Deref for Buf<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> DerefMut for Buf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes() {
        for b in (1..5000).chain((12..24).flat_map(|k| [(1 << k) - 1, 1 << k, (1 << k) + 1])) {
            let (c, size) = class(b);
            assert!(size >= b && (size_of_class(c) == size), "{b} {c} {size}");
            assert!(b < 257 || size < b + b / 4 + 1, "{b} {size}");
        }
        assert_eq!(class(16 << 20).0, CLASSES - 1);
        let mut all: Vec<usize> = (300..200_000).map(piece_for).collect();
        all.dedup();
        for w in all.windows(2) {
            assert!(w[0] < w[1] && piece_below(w[1]) == w[0], "{w:?}");
            assert!(class(w[1]).1 == w[1] && (w[1] < PAGE || w[1] % PAGE == 0), "{w:?}");
        }
        for k in 9..=20 {
            assert_eq!(class(1 << k).1, 1 << k);
        }
    }

    fn resident() -> usize {
        let s = std::fs::read_to_string("/proc/self/status").unwrap();
        let l = s.lines().find(|l| l.starts_with("RssAnon")).unwrap();
        l.split_whitespace().nth(1).unwrap().parse::<usize>().unwrap() << 10
    }

    /// First 32 MiB in pieces of one size, then in pieces of others.
    #[test]
    fn free_pieces_of_other_sizes_go_back_to_the_system() {
        let r = Region::new(32 << 20);
        let before = resident();
        for size in [4096, 65536, 20_000, 1 << 20, 3 << 20, 20 << 20, 100_000] {
            let v: Vec<Buf<u8>> = (0..(24 << 20) / size)
                .map(|i| {
                    let mut b = Buf::new(&r, size);
                    for _ in 0..size {
                        b.push(i as u8);
                    }
                    b
                })
                .collect();
            assert!(v.iter().enumerate().all(|(i, b)| b.iter().all(|x| *x == i as u8)));
            assert!(r.resident() <= 32 << 20, "{size}: {}", r.resident());
            let more = resident().saturating_sub(before);
            assert!(more < 34 << 20, "{size}: {more}");
        }
        assert_eq!(r.live(), 0);
        r.trim();
        r.trim();
        assert!(r.resident() <= SPARE, "{}", r.resident());
        assert!(resident().saturating_sub(before) < SPARE + (2 << 20));
    }
}
