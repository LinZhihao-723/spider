use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use crate::map::MAX_KEY;
use crate::pool::Account;
use crate::region::{Buf, piece_for};

pub const MIN_BLOCK: usize = 512;
/// Entries for each slot of the index in a full block.
const LOAD: f64 = 0.6;

const KLEN: u32 = (1 << 10) - 1;
const REF: u32 = 1 << 10;
const REFS: u32 = 3 << 10;
/// The sum has 8 bytes instead of 4.
const WIDE: u32 = 1 << 12;
/// The entry isn't in the index any more.
const DEAD: u32 = 1 << 13;
/// The other bits of an entry's meta are the first ones of the hash.
const HASH: u32 = 14;
const _: () = assert!(MAX_KEY <= KLEN as usize);

/// A sum of 4 bytes stays below `NARROW`. While threads add at most `STEP` each at the same time,
/// it can't wrap before they see that it is too large.
const NARROW: u32 = 1 << 31;
const STEP: i64 = 1 << 20;

/// Blocks up to this many words have slots of 2 bytes, larger ones of 4.
const SHORT: usize = 1 << 16;

/// An index of slots, then the entries: sum, meta (hash, counter, length of the key), if wide the
/// upper half of the sum, key. The entries are in the order of the clock. Offsets count words of 4
/// bytes.
pub struct Block {
    ptr: NonNull<u32>,
    memory: Option<Buf<u32>>,
    words: usize,
    slots: usize,
    end: usize,
    len: usize,
    hand: usize,
    /// Words of dead entries.
    dead: usize,
    account: Arc<Account>,
}

unsafe impl Send for Block {}
// SAFETY: with `&self`, only the sum and the counter of an entry change, through atomics.
unsafe impl Sync for Block {}

#[derive(Default, Debug)]
pub struct Evicted {
    pub words: usize,
    pub entries: usize,
    /// In bytes.
    pub cold: i64,
}

/// The words of an entry for a key of `key` bytes.
#[must_use]
pub fn entry_words(key: usize, wide: bool) -> usize {
    2 + usize::from(wide) + key.div_ceil(4)
}
fn words_of(meta: u32) -> usize {
    entry_words((meta & KLEN) as usize, meta & WIDE != 0)
}
/// Whether a sum needs 8 bytes.
#[must_use]
pub fn is_wide(n: i64) -> bool {
    !(0..i64::from(NARROW)).contains(&n)
}
fn cold_bytes(words: usize) -> i64 {
    (words * 4) as i64
}

/// The size in bytes of a block that has room for entries of `words` words in all.
#[must_use]
pub fn bytes_for(entries: usize, words: usize) -> usize {
    let size = |slot: f64| {
        let index = ((entries + 1) as f64 / LOAD * slot) as usize + 2;
        piece_for(((words + index) * 4).max(MIN_BLOCK))
    };
    let short = size(0.5);
    if short <= SHORT * 4 { short } else { size(1.0) }
}

impl Drop for Block {
    fn drop(&mut self) {
        drop(self.memory.take());
        self.account.give(self.words * 4);
    }
}

impl Block {
    /// `account` already holds the bytes. The index suits entries of `avg` words.
    #[must_use]
    pub fn new(account: Arc<Account>, bytes: usize, avg: f64, entries: usize) -> Self {
        let words = bytes / 4;
        let slots = Self::ideal(words, avg).max(entries * 8 / 7 + 2).min(words);
        let first = Self::index_words(words, slots);
        let memory = Buf::<u32>::new(account.region(), words);
        let ptr = memory.as_non_null();
        // The index has to be empty.
        unsafe { ptr.as_ptr().write_bytes(0, first) };
        Self {
            ptr,
            memory: Some(memory),
            words,
            slots,
            end: first,
            len: 0,
            hand: first,
            dead: 0,
            account,
        }
    }

    fn index_words(words: usize, slots: usize) -> usize {
        if words <= SHORT { slots.div_ceil(2) } else { slots }
    }

    fn ideal(words: usize, avg: f64) -> usize {
        let slot = if words <= SHORT { 0.5 } else { 1.0 };
        (words as f64 / (avg + slot / LOAD) / LOAD) as usize
    }

    pub fn bytes(&self) -> usize {
        self.words * 4
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Words of all entries.
    pub fn used(&self) -> usize {
        self.end - self.first() - self.dead
    }
    pub fn avg(&self) -> f64 {
        if self.len == 0 { 8.0 } else { self.used() as f64 / self.len as f64 }
    }
    fn first(&self) -> usize {
        Self::index_words(self.words, self.slots)
    }

    fn word(&self, o: usize) -> &AtomicU32 {
        debug_assert!(o < self.words);
        unsafe { &*self.ptr.as_ptr().add(o).cast::<AtomicU32>() }
    }
    fn get(&self, o: usize) -> u32 {
        self.word(o).load(Relaxed)
    }
    fn set(&mut self, o: usize, v: u32) {
        debug_assert!(o < self.words);
        unsafe { self.ptr.as_ptr().add(o).write(v) }
    }
    #[inline]
    fn slot(&self, i: usize) -> usize {
        debug_assert!(i < self.slots);
        unsafe {
            if self.words <= SHORT {
                self.ptr.as_ptr().cast::<u16>().add(i).read() as usize
            } else {
                self.ptr.as_ptr().add(i).read() as usize
            }
        }
    }
    fn set_slot(&mut self, i: usize, o: usize) {
        debug_assert!(i < self.slots);
        unsafe {
            if self.words <= SHORT {
                self.ptr.as_ptr().cast::<u16>().add(i).write(o as u16);
            } else {
                self.ptr.as_ptr().add(i).write(o as u32);
            }
        }
    }
    pub fn key(&self, o: usize) -> &[u8] {
        let m = self.get(o + 1);
        let l = (m & KLEN) as usize;
        debug_assert!(o + words_of(m) <= self.end);
        let at = o + 2 + usize::from(m & WIDE != 0);
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(at).cast(), l) }
    }
    /// Only while nobody else adds.
    fn sum(&self, o: usize) -> i64 {
        let low = u64::from(self.get(o));
        let high = if self.get(o + 1) & WIDE == 0 { 0 } else { u64::from(self.get(o + 2)) };
        (high << 32 | low) as i64
    }
    /// The first slot for the bits of a hash that the meta has.
    fn home(&self, bits: u32) -> usize {
        ((u64::from(bits) * self.slots as u64) >> (32 - HASH)) as usize
    }

    #[inline]
    pub fn find(&self, h: u32, k: &[u8]) -> Option<usize> {
        self.slot_of(h, k).map(|i| self.slot(i))
    }

    #[inline]
    fn slot_of(&self, h: u32, k: &[u8]) -> Option<usize> {
        let meta = h >> HASH << HASH | k.len() as u32;
        let mut i = self.home(h >> HASH);
        loop {
            let o = self.slot(i);
            if o == 0 {
                return None;
            }
            if self.get(o + 1) & !(REFS | WIDE | DEAD) == meta && self.key(o) == k {
                return Some(i);
            }
            i = if i + 1 == self.slots { 0 } else { i + 1 };
        }
    }

    /// Adds to an entry, also beside others that do the same. Returns the change of the cold bytes,
    /// or `None` without adding if the sum may need 8 bytes.
    #[inline]
    pub fn hit(&self, o: usize, n: i64) -> Option<i64> {
        let meta = self.word(o + 1);
        let m = meta.load(Relaxed);
        let low = self.word(o);
        if m & WIDE == 0 {
            if !(0..=STEP).contains(&n) {
                return None;
            }
            if low.fetch_add(n as u32, Relaxed) >= NARROW {
                low.fetch_sub(n as u32, Relaxed);
                return None;
            }
        } else {
            let old = low.fetch_add(n as u32, Relaxed);
            let carry = u32::from(old.checked_add(n as u32).is_none());
            let high = ((n >> 32) as u32).wrapping_add(carry);
            if high != 0 {
                self.word(o + 2).fetch_add(high, Relaxed);
            }
        }
        if m & REFS != REFS
            && meta.compare_exchange(m, m + REF, Relaxed, Relaxed).is_ok()
            && m & REFS == 0
        {
            return Some(-cold_bytes(words_of(m)));
        }
        Some(0)
    }

    pub fn has_room(&self, words: usize) -> bool {
        self.end + words <= self.words && self.index_has_room()
    }
    fn index_has_room(&self) -> bool {
        (self.len + 1) * 8 <= self.slots * 7
    }
    /// Whether a new layout makes enough room, because only the index is full or because of dead
    /// entries.
    pub fn is_untidy(&self, words: usize) -> bool {
        (self.dead > 0 || !self.index_has_room())
            && self.end - self.dead + words + self.words / 16 <= self.words
    }

    /// Adds a pair that has no entry, or whose entry is too narrow. The caller has checked that there
    /// is room for a new entry, which is wide if the number is or if there is an entry already.
    /// Returns the change of the cold bytes.
    pub fn put(&mut self, h: u32, k: &[u8], n: i64) -> i64 {
        let meta = h >> HASH << HASH | k.len() as u32;
        let Some(i) = self.slot_of(h, k) else {
            let o = self.push(meta, k, n);
            self.link(h >> HASH, o);
            self.len += 1;
            return cold_bytes(self.end - o);
        };
        let o = self.slot(i);
        let m = self.get(o + 1);
        let w = words_of(m);
        let sum = self.sum(o) + n;
        self.set(o + 1, m | DEAD);
        self.dead += w;
        let refs = (m & REFS) + if m & REFS == REFS { 0 } else { REF };
        let to = self.push(meta | refs | WIDE, k, sum);
        self.set_slot(i, to);
        if m & REFS == 0 { -cold_bytes(w) } else { 0 }
    }

    /// Writes an entry without a slot. Returns its offset.
    fn push(&mut self, meta: u32, k: &[u8], n: i64) -> usize {
        let o = self.end;
        let meta = if is_wide(n) { meta | WIDE } else { meta };
        let w = words_of(meta);
        assert!(o + w <= self.words && self.len < self.slots - 1);
        self.set(o, n as u32);
        self.set(o + 1, meta);
        let mut at = o + 2;
        if meta & WIDE != 0 {
            self.set(at, (n >> 32) as u32);
            at += 1;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                k.as_ptr(),
                self.ptr.as_ptr().add(at).cast::<u8>(),
                k.len(),
            );
        }
        self.end += w;
        o
    }

    fn link(&mut self, bits: u32, o: usize) {
        let mut i = self.home(bits);
        while self.slot(i) != 0 {
            i = if i + 1 == self.slots { 0 } else { i + 1 };
        }
        self.set_slot(i, o);
    }

    /// Turns the clock until `want` words are free, `take` refuses an entry, or the hand has passed
    /// half of the entries.
    pub fn evict(&mut self, want: usize, mut take: impl FnMut(&[u8], i64) -> bool) -> Evicted {
        let (first, mut e, mut walked) = (self.first(), Evicted::default(), 0);
        let budget = (self.end - first).div_ceil(2);
        let mut o = if self.hand < self.end { self.hand.max(first) } else { first };
        while e.words < want && walked < budget && self.len > 0 {
            if o >= self.end {
                o = first;
            }
            let m = self.get(o + 1);
            let w = words_of(m);
            if m & (DEAD | REFS) == 0 {
                if !take(self.key(o), self.sum(o)) {
                    break;
                }
                self.set(o + 1, m | DEAD);
                self.dead += w;
                e.words += w;
                e.entries += 1;
                e.cold -= cold_bytes(w);
                self.len -= 1;
            } else if m & DEAD == 0 {
                self.set(o + 1, m - REF);
                if m & REFS == REF {
                    e.cold += cold_bytes(w);
                }
            }
            o += w;
            walked += w;
        }
        self.hand = o;
        if e.entries > 0 {
            self.relayout();
        }
        e
    }

    /// Moves the entries together and makes an index that suits them.
    pub fn relayout(&mut self) {
        let first = self.first();
        let (mut r, mut t, mut hand) = (first, first, None);
        while r < self.end {
            let m = self.get(r + 1);
            let w = words_of(m);
            if r >= self.hand && hand.is_none() {
                hand = Some(t - first);
            }
            if m & DEAD == 0 {
                self.copy(r, t, w);
                t += w;
            }
            r += w;
        }
        let live = t - first;
        let avg = if self.len == 0 { 8.0 } else { live as f64 / self.len as f64 };
        let most = (self.words - live) * if self.words <= SHORT { 2 } else { 1 };
        self.slots = Self::ideal(self.words, avg).max((self.len * 8).div_ceil(7) + 1).min(most);
        let new_first = self.first();
        self.copy(first, new_first, live);
        self.end = new_first + live;
        self.hand = new_first + hand.unwrap_or(0);
        self.dead = 0;
        self.link_all();
    }

    /// Makes the index anew. No entry is dead.
    fn link_all(&mut self) {
        let mut o = self.first();
        unsafe { self.ptr.as_ptr().write_bytes(0, o) };
        while o < self.end {
            let m = self.get(o + 1);
            self.link(m >> HASH, o);
            o += words_of(m);
        }
    }

    fn copy(&mut self, from: usize, to: usize, words: usize) {
        if from != to {
            assert!(from + words <= self.words && to + words <= self.words);
            let p = self.ptr.as_ptr();
            unsafe { std::ptr::copy(p.add(from), p.add(to), words) };
        }
    }

    pub fn pair(&self, o: usize) -> (&[u8], i64) {
        (self.key(o), self.sum(o))
    }

    /// Calls `f` with the offset and the words of each entry.
    pub fn each(&self, mut f: impl FnMut(usize, usize)) {
        let mut o = self.first();
        while o < self.end {
            let m = self.get(o + 1);
            let w = words_of(m);
            if m & DEAD == 0 {
                f(o, w);
            }
            o += w;
        }
    }

    /// Copies an entry with its counter to a block that has room for it.
    pub fn copy_entry(&self, o: usize, to: &mut Block) {
        let m = self.get(o + 1);
        let (at, w) = (to.end, words_of(m));
        assert!(at + w <= to.words && to.len < to.slots - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.as_ptr().add(o), to.ptr.as_ptr().add(at), w);
        }
        to.end += w;
        to.link(m >> HASH, at);
        to.len += 1;
    }

    /// Copies all entries to an empty block, and the place of the hand.
    pub fn copy_all(&self, to: &mut Block) {
        let (mut t, mut hand) = (to.first(), None);
        assert!(to.len == 0 && t + self.used() <= to.words && self.len < to.slots);
        self.each(|o, w| {
            if o >= self.hand && hand.is_none() {
                hand = Some(t);
            }
            unsafe {
                std::ptr::copy_nonoverlapping(self.ptr.as_ptr().add(o), to.ptr.as_ptr().add(t), w);
            }
            t += w;
        });
        to.end = t;
        to.len = self.len;
        to.hand = hand.unwrap_or(t);
        to.link_all();
    }

    /// Uses the index for the offsets in the order of the keys. Afterwards, only `sorted` works.
    pub fn sort(&mut self) {
        let mut n = 0;
        for i in 0..self.slots {
            let o = self.slot(i);
            if o != 0 {
                self.set_slot(n, o);
                n += 1;
            }
        }
        assert_eq!(n, self.len);
        let p = self.ptr.as_ptr();
        // SAFETY: the slots and the entries don't overlap.
        if self.words <= SHORT {
            let offsets = unsafe { std::slice::from_raw_parts_mut(p.cast::<u16>(), n) };
            offsets.sort_unstable_by(|a, b| self.key(*a as usize).cmp(self.key(*b as usize)));
        } else {
            let offsets = unsafe { std::slice::from_raw_parts_mut(p, n) };
            offsets.sort_unstable_by(|a, b| self.key(*a as usize).cmp(self.key(*b as usize)));
        }
    }

    pub fn sorted(&self, i: usize) -> Option<(&[u8], i64)> {
        (i < self.len).then(|| {
            let o = self.slot(i);
            (self.key(o), self.sum(o))
        })
    }
}
