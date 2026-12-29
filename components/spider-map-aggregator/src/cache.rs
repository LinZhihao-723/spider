use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use tokio::sync::Semaphore;

use crate::block::{Block, MIN_BLOCK, bytes_for, entry_words, is_wide};
use crate::channel::Batch;
use crate::job::JobCore;
use crate::map::{Item, hash, pair};
use crate::metrics::{Metrics, add};
use crate::pool::{Account, Charge, Pool, SMALL};
use crate::region::{Buf, Region, piece_below, piece_for};
use crate::result::in_parts;

/// The largest block of a part that can't be divided further.
const MAX_PART: usize = 1 << 20;
/// Pairs that are handled under one lock without letting others in.
const RUN: usize = 1024;

/// A map, and the job that contributes to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheKey {
    pub job: u64,
    pub idx: u16,
    pub contributor: u64,
}

#[derive(Default)]
struct Part {
    block: Option<Block>,
    closed: bool,
    /// The entries are in the parts of the next level now.
    moved: bool,
}

enum Lock {
    Parking(parking_lot::RwLock<Part>),
    Tokio(tokio::sync::RwLock<Part>),
}
enum Read<'a> {
    Parking(parking_lot::RwLockReadGuard<'a, Part>),
    Tokio(tokio::sync::RwLockReadGuard<'a, Part>),
}
enum Write<'a> {
    Parking(parking_lot::RwLockWriteGuard<'a, Part>),
    Tokio(tokio::sync::RwLockWriteGuard<'a, Part>),
}
impl Deref for Read<'_> {
    type Target = Part;

    fn deref(&self) -> &Part {
        match self {
            Self::Parking(g) => g,
            Self::Tokio(g) => g,
        }
    }
}
impl Deref for Write<'_> {
    type Target = Part;

    fn deref(&self) -> &Part {
        match self {
            Self::Parking(g) => g,
            Self::Tokio(g) => g,
        }
    }
}
impl DerefMut for Write<'_> {
    fn deref_mut(&mut self) -> &mut Part {
        match self {
            Self::Parking(g) => g,
            Self::Tokio(g) => g,
        }
    }
}

#[repr(align(64))]
struct Padded {
    lock: Lock,
    /// A copy of `Part::moved` that can be read without the lock.
    moved: AtomicBool,
}

impl Padded {
    fn new(tokio: bool) -> Self {
        let lock = if tokio { Lock::Tokio(Default::default()) } else { Lock::Parking(Default::default()) };
        Self { lock, moved: AtomicBool::new(false) }
    }
    async fn read(&self) -> Read<'_> {
        match &self.lock {
            Lock::Parking(l) => Read::Parking(l.read()),
            Lock::Tokio(l) => Read::Tokio(l.read().await),
        }
    }
    async fn write(&self) -> Write<'_> {
        match &self.lock {
            Lock::Parking(l) => Write::Parking(l.write()),
            Lock::Tokio(l) => Write::Tokio(l.write().await),
        }
    }
    /// For the short holds at the end of a job.
    fn write_now(&self) -> Write<'_> {
        match &self.lock {
            Lock::Parking(l) => Write::Parking(l.write()),
            Lock::Tokio(l) => loop {
                if let Ok(g) = l.try_write() {
                    return Write::Tokio(g);
                }
                std::thread::yield_now();
            },
        }
    }
}

/// The same places of a map, divided into more parts than on the level before.
struct Level {
    bits: u32,
    parts: OnceLock<Box<[Padded]>>,
    header: OnceLock<Charge>,
}

pub struct Cache {
    pub key: CacheKey,
    pub core: Arc<JobCore>,
    account: Arc<Account>,
    /// One lock, then 16 and then `parts`.
    small: Padded,
    levels: Vec<Level>,
    tokio: bool,
    pub(crate) unwritten: Arc<Semaphore>,
    /// The absolute values of all reports that count.
    total: AtomicU64,
    /// Whether some of its pairs went to the writer before the end of the job.
    pub wrote_early: AtomicBool,
    /// The part that gives memory back next.
    next_part: AtomicUsize,
    measure: bool,
}

pub enum Step {
    Done,
    /// The batch is missing or full.
    NeedPlace,
    Cancelled,
}

enum Fill {
    Filled,
    NeedPlace,
    Split,
}

enum Grow {
    Grown,
    Split,
    No,
}

impl Cache {
    #[must_use]
    pub fn new(
        key: CacheKey,
        core: Arc<JobCore>,
        pool: Arc<Pool>,
        parts: usize,
        tokio: bool,
        measure: bool,
    ) -> Arc<Self> {
        assert!(parts.is_power_of_two() && parts <= 1 << 16);
        let mut levels = Vec::new();
        let mut bits = 4;
        while bits < parts.trailing_zeros() {
            levels.push(bits);
            bits += 2;
        }
        if parts > 1 {
            levels.push(parts.trailing_zeros());
        }
        Arc::new(Self {
            key,
            core,
            account: Account::new(pool),
            small: Padded::new(tokio),
            levels: levels
                .into_iter()
                .map(|bits| Level { bits, parts: OnceLock::new(), header: OnceLock::new() })
                .collect(),
            tokio,
            unwritten: Arc::new(Semaphore::new(2)),
            total: AtomicU64::new(0),
            wrote_early: AtomicBool::new(false),
            next_part: AtomicUsize::new(0),
            measure,
        })
    }

    /// Raises the total of the absolute values, unless it would reach 2^63.
    pub fn raise(&self, by: u64) -> bool {
        self.total
            .fetch_update(Relaxed, Relaxed, |t| t.checked_add(by).filter(|t| *t < 1 << 63))
            .is_ok()
    }
    pub fn lower(&self, by: u64) {
        self.total.fetch_sub(by, Relaxed);
    }

    pub fn bytes(&self) -> usize {
        self.account.size()
    }

    pub fn region(&self) -> &Arc<Region> {
        self.account.region()
    }

    fn last_bits(&self) -> u32 {
        self.levels.last().map_or(0, |l| l.bits)
    }

    /// The lock that a hash belongs to now, the level after it, and the bits of its own level.
    fn find(&self, h: u32) -> (&Padded, usize, u32) {
        let (mut p, mut level, mut bits) = (&self.small, 0, 0);
        while p.moved.load(Acquire) {
            let l = &self.levels[level];
            p = &l.parts.get().unwrap()[part(h, l.bits)];
            (level, bits) = (level + 1, l.bits);
        }
        (p, level, bits)
    }

    fn all(&self) -> impl Iterator<Item = &Padded> {
        std::iter::once(&self.small)
            .chain(self.levels.iter().flat_map(|l| l.parts.get().into_iter().flat_map(|p| p.iter())))
    }

    /// Frees everything. Pairs that arrive later are dropped.
    pub fn close(&self) {
        drop(self.take_blocks());
    }

    /// Closes the cache and takes its entries out.
    pub fn take_blocks(&self) -> Vec<Block> {
        let mut blocks = Vec::new();
        // Each level only gets entries from the one before, whose locks are all closed by then.
        for p in self.all() {
            let mut g = p.write_now();
            g.closed = true;
            blocks.extend(g.block.take().filter(|b| !b.is_empty()));
        }
        blocks
    }

    /// Takes all entries out, in the order of their keys.
    pub fn drain(self: &Arc<Self>) -> Option<Drain> {
        let mut blocks = self.take_blocks();
        if blocks.is_empty() {
            return None;
        }
        in_parts(&mut blocks, |b| b.iter_mut().for_each(Block::sort));
        Some(Drain::new(self.clone(), blocks))
    }

    /// How much more than its share the cache holds, or 0 if nobody needs it.
    pub fn too_much(&self) -> i64 {
        if self.account.must_shrink() { self.account.cold() } else { 0 }
    }

    /// Moves an eighth of the entries of each part to `batch`, until it is full or all parts had
    /// their turn.
    pub async fn give_back(&self, batch: &mut Batch, m: &Metrics) {
        let Some(level) = self.levels.iter().rposition(|l| l.parts.get().is_some()) else { return };
        for level in &self.levels[..=level] {
            let parts = level.parts.get().unwrap();
            for _ in 0..parts.len() {
                let at = self.next_part.fetch_add(1, Relaxed) % parts.len();
                let mut g = parts[at].write().await;
                if g.closed {
                    return;
                }
                let Some(b) = &mut g.block else { continue };
                let (mut is_full, want) = (false, (b.bytes() / 32).max(1));
                let e = b.evict(want, |k, n| {
                    is_full = !batch.push(k, n);
                    !is_full
                });
                self.account.add_cold(e.cold);
                add(&m.mine().evicted, e.entries);
                self.shrink(&mut g, m);
                drop(g);
                if is_full || !self.account.must_shrink() {
                    return;
                }
            }
        }
    }

    fn since(&self) -> Option<Instant> {
        self.measure.then(Instant::now)
    }

    /// Makes room for `words` more words in `entries` more entries, if the cache may grow.
    fn grow(&self, at: &Padded, level: usize, g: &mut Part, words: usize, entries: usize, m: &Metrics) -> Grow {
        let most = if self.levels.is_empty() {
            usize::MAX
        } else if level < self.levels.len() {
            SMALL
        } else {
            MAX_PART
        };
        let (old, len, used) = g.block.as_ref().map_or((0, 0, 0), |b| (b.bytes(), b.len(), b.used()));
        let want = bytes_for(len + entries, used + words);
        if level < self.levels.len() && (want > most || old >= most) {
            if self.split(at, level, g, m) {
                return Grow::Split;
            }
        }
        let least = if old < 4096 { old * 2 } else { piece_for(old + old / 4) };
        let mut size = want.max(least).min(most);
        while size > old && size >= MIN_BLOCK {
            if self.account.take(size, old) {
                let avg = (used + words) as f64 / (len + entries) as f64;
                let mut b = Block::new(self.account.clone(), size, avg, len);
                if let Some(o) = &g.block {
                    o.copy_all(&mut b);
                }
                g.block = Some(b);
                add(&m.mine().grows, 1);
                return Grow::Grown;
            }
            size = piece_below(size);
        }
        Grow::No
    }

    /// Moves the entries of a part to parts of the next level.
    fn split(&self, at: &Padded, level: usize, g: &mut Part, m: &Metrics) -> bool {
        let l = &self.levels[level];
        let n = 1usize << l.bits;
        let mut need = vec![(0usize, 0usize); n];
        if let Some(b) = &g.block {
            b.each(|o, w| {
                let x = &mut need[part(hash(b.key(o)), l.bits)];
                *x = (x.0 + 1, x.1 + w);
            });
        }
        if l.parts.get().is_none() {
            // The header also pays for the list of blocks and the heap that `Drain` needs.
            let header = n * (size_of::<Padded>() + size_of::<Block>() + size_of::<Head>());
            if !self.account.take(header, 0) {
                return false;
            }
            let header = Charge(self.account.clone(), header);
            // Another part of this level may do the same now. Then this charge is given back.
            l.parts.get_or_init(|| {
                let _ = l.header.set(header);
                (0..n).map(|_| Padded::new(self.tokio)).collect()
            });
        }
        let parts = l.parts.get().unwrap();
        let sizes: Vec<usize> =
            need.iter().map(|x| if x.0 == 0 { 0 } else { bytes_for(x.0, x.1) }).collect();
        let sum = sizes.iter().sum::<usize>();
        if !self.account.take(sum, g.block.as_ref().map_or(0, Block::bytes)) {
            return false;
        }
        let mut blocks: Vec<Option<Block>> = sizes
            .iter()
            .zip(&need)
            .map(|(s, x)| {
                (*s > 0).then(|| Block::new(self.account.clone(), *s, x.1 as f64 / x.0 as f64, x.0))
            })
            .collect();
        if let Some(b) = g.block.take() {
            b.each(|o, _| {
                let p = part(hash(b.key(o)), l.bits);
                b.copy_entry(o, blocks[p].as_mut().unwrap());
            });
        }
        for (p, b) in parts.iter().zip(blocks) {
            if b.is_some() {
                // Nobody else goes there before `moved` is set.
                p.write_now().block = b;
            }
        }
        g.moved = true;
        at.moved.store(true, Release);
        add(&m.mine().splits, 1);
        true
    }

    /// Moves a part that is less than half full to a block of half the size.
    fn shrink(&self, g: &mut Part, m: &Metrics) {
        let Some(b) = &g.block else { return };
        let half = piece_for(b.bytes() / 2);
        if bytes_for(b.len() + 1, b.used()) > half {
            return;
        }
        if self.account.take_to_shrink(half) {
            let mut n = Block::new(self.account.clone(), half, b.avg(), b.len());
            b.copy_all(&mut n);
            g.block = Some(n);
            add(&m.mine().shrinks, 1);
        }
    }
}

/// Not the bits that choose the place in the index of a block. Parts of one level are divided into
/// neighbours on the next.
fn part(h: u32, bits: u32) -> usize {
    (u64::from(h.reverse_bits()) << bits >> 32) as usize
}

/// The pairs of one report for one cache, on their way.
pub struct MapWork {
    pub cache: Arc<Cache>,
    items: Buf<Item>,
    misses: usize,
    pos: usize,
    sorted: bool,
    evicted: bool,
}

impl MapWork {
    #[must_use]
    pub fn new(cache: Arc<Cache>, items: Buf<Item>) -> Self {
        Self { cache, items, misses: 0, pos: 0, sorted: false, evicted: false }
    }

    /// Orders the items from `from` on by part, beginning with a random one.
    fn sort(items: &mut [Item], cache: &Cache, salt: u32) {
        let bits = cache.last_bits();
        let n = 1usize << bits;
        if items.len() < 2 || n == 1 {
            return;
        }
        if items.len() < 64 {
            items.sort_unstable_by_key(|i| part(i.hash, bits));
        } else {
            let mut next = vec![0u32; n];
            for i in items.iter() {
                next[part(i.hash, bits)] += 1;
            }
            let mut sum = 0;
            let mut end = vec![0u32; n];
            for p in 0..n {
                let c = next[p];
                next[p] = sum;
                sum += c;
                end[p] = sum;
            }
            for p in 0..n {
                while next[p] < end[p] {
                    let at = next[p] as usize;
                    let q = part(items[at].hash, bits);
                    items.swap(at, next[q] as usize);
                    next[q] += 1;
                }
            }
        }
        let first = salt as usize & (n - 1);
        let at = items.partition_point(|i| part(i.hash, bits) < first);
        items.rotate_left(at);
    }

    fn group_end(items: &[Item], bits: u32, from: usize) -> usize {
        let p = part(items[from].hash, bits);
        from + items[from..].iter().take_while(|i| part(i.hash, bits) == p).count()
    }

    /// Adds to all entries that are there, under read locks. The other pairs remain.
    pub async fn hits(&mut self, frame: &[u8], m: &Metrics) {
        let c = self.cache.clone();
        let n = self.items.len();
        let (mut miss, mut at) = (0, 0);
        while at < n {
            if c.core.is_cancelled() {
                return;
            }
            if !self.sorted && c.small.moved.load(Acquire) {
                let salt = self.items[at].hash >> 7;
                Self::sort(&mut self.items[at..], &c, salt);
                self.sorted = true;
            }
            let (lock, level, bits) = c.find(self.items[at].hash);
            if level > 0 && !self.sorted {
                continue;
            }
            let end = if level == 0 { n } else { Self::group_end(&self.items, bits, at) };
            let end = end.min(at + RUN);
            let mut cold = 0;
            let g = lock.read().await;
            if g.moved {
                drop(g);
                continue;
            }
            let t = c.since();
            let items = &mut *self.items;
            if let Some(b) = &g.block {
                for i in at..end {
                    let it = items[i];
                    let (k, v) = pair(frame, it.at);
                    if let Some(c) = b.find(it.hash, k).and_then(|o| b.hit(o, v)) {
                        cold += c;
                    } else {
                        items[miss] = it;
                        miss += 1;
                    }
                }
            } else {
                items.copy_within(at..end, miss);
                miss += end - at;
            }
            if let Some(t) = t {
                m.mine().longest_read_ns.fetch_max(t.elapsed().as_nanos() as u64, Relaxed);
            }
            drop(g);
            c.account.add_cold(cold);
            at = end;
        }
        self.misses = miss;
        // Pairs that came before the move to parts aren't in the order of the parts.
        self.sorted = false;
        c.account.saw(n - miss, n);
        add(&m.mine().pairs, n);
        add(&m.mine().hits, n - miss);
    }

    pub fn is_done(&self) -> bool {
        self.pos == self.misses
    }

    /// How many pairs there were, and how many of them had no entry.
    pub fn counts(&self) -> (usize, usize) {
        (self.items.len(), self.misses)
    }

    /// Adds the other pairs under write locks. What finds no room goes to the batch, with an eighth
    /// of the old entries.
    pub async fn misses(&mut self, frame: &[u8], batch: &mut Option<Batch>, m: &Metrics) -> Step {
        let c = self.cache.clone();
        while self.pos < self.misses {
            if c.core.is_cancelled() {
                return Step::Cancelled;
            }
            if !self.sorted && c.small.moved.load(Acquire) {
                let salt = self.items[self.pos].hash >> 9;
                Self::sort(&mut self.items[self.pos..self.misses], &c, salt);
                self.sorted = true;
                self.evicted = false;
            }
            let (lock, level, bits) = c.find(self.items[self.pos].hash);
            if level > 0 && !self.sorted {
                continue;
            }
            let end = if level == 0 {
                self.misses
            } else {
                Self::group_end(&self.items[..self.misses], bits, self.pos)
            };
            let stop = end.min(self.pos + RUN);
            let mut g = lock.write().await;
            if g.moved {
                drop(g);
                continue;
            }
            if g.closed {
                return Step::Cancelled;
            }
            let t = c.since();
            let r = self.fill(lock, level, &mut g, stop, end, frame, batch, m);
            if let Some(t) = t {
                m.mine().longest_write_ns.fetch_max(t.elapsed().as_nanos() as u64, Relaxed);
            }
            drop(g);
            match r {
                Fill::NeedPlace => return Step::NeedPlace,
                Fill::Split => {}
                Fill::Filled => {
                    // Every part gives at most an eighth for the pairs of one report.
                    if self.pos == end {
                        self.evicted = false;
                    }
                }
            }
        }
        Step::Done
    }

    fn fill(
        &mut self,
        at: &Padded,
        level: usize,
        g: &mut Part,
        stop: usize,
        end: usize,
        frame: &[u8],
        batch: &mut Option<Batch>,
        m: &Metrics,
    ) -> Fill {
        let c = self.cache.clone();
        let mut cold = 0i64;
        let (mut inserted, mut direct, mut evicted) = (0, 0, 0);
        let shrinking = level > 0 && c.account.must_shrink();
        let mut may_grow = !shrinking;
        let r = 'all: loop {
            if self.pos == stop {
                break Fill::Filled;
            }
            let it = self.items[self.pos];
            let (k, v) = pair(frame, it.at);
            let mut wide = is_wide(v);
            if let Some(b) = &g.block {
                if let Some(o) = b.find(it.hash, k) {
                    if let Some(c) = b.hit(o, v) {
                        cold += c;
                        self.pos += 1;
                        continue;
                    }
                    wide = true;
                }
            }
            let w = entry_words(k.len(), wide);
            loop {
                if !shrinking {
                    if let Some(b) = &mut g.block {
                        if !b.has_room(w) && b.is_untidy(w) {
                            b.relayout();
                        }
                        if b.has_room(w) {
                            cold += b.put(it.hash, k, v);
                            inserted += 1;
                            break;
                        }
                    }
                }
                if may_grow {
                    let rest = &self.items[self.pos..end];
                    let words = rest
                        .iter()
                        .map(|i| pair(frame, i.at))
                        .map(|(k, v)| entry_words(k.len(), is_wide(v)))
                        .sum::<usize>()
                        + usize::from(wide);
                    match c.grow(at, level, g, words, rest.len(), m) {
                        Grow::Grown => {
                            // The memory may only have been enough for a part of the pairs.
                            continue;
                        }
                        Grow::Split => break 'all Fill::Split,
                        Grow::No => may_grow = false,
                    }
                }
                let Some(out) = batch else {
                    break 'all Fill::NeedPlace;
                };
                if !self.evicted {
                    if let Some(b) = &mut g.block {
                        self.evicted = true;
                        let want = (b.bytes() / 32).max(w);
                        let e = b.evict(want, |k, n| out.push(k, n));
                        cold += e.cold;
                        evicted += e.entries;
                        if shrinking {
                            c.shrink(g, m);
                        } else if e.entries > 0 {
                            continue;
                        }
                    }
                }
                if out.push(k, v) {
                    direct += 1;
                    break;
                }
                break 'all Fill::NeedPlace;
            }
            self.pos += 1;
        };
        c.account.add_cold(cold);
        let m = m.mine();
        add(&m.inserted, inserted);
        add(&m.direct, direct);
        add(&m.evicted, evicted);
        r
    }
}

struct Head {
    key: *const [u8],
    block: u32,
}
// SAFETY: the key is in a block that `Drain` owns.
unsafe impl Send for Head {}

impl Head {
    fn key(&self) -> &[u8] {
        unsafe { &*self.key }
    }
}
impl PartialEq for Head {
    fn eq(&self, o: &Self) -> bool {
        self.key() == o.key()
    }
}
impl Eq for Head {}
impl PartialOrd for Head {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Head {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.key().cmp(o.key())
    }
}

/// The entries that were left in a cache at the end of its job, in the order of their keys.
pub struct Drain {
    pub cache: Arc<Cache>,
    heap: BinaryHeap<Reverse<Head>>,
    next: Vec<u32>,
    left: usize,
    // Dropped after the heap.
    blocks: Vec<Block>,
}

impl Drain {
    fn new(cache: Arc<Cache>, blocks: Vec<Block>) -> Self {
        let mut heap = BinaryHeap::with_capacity(blocks.len());
        for (i, b) in blocks.iter().enumerate() {
            if let Some((k, _)) = b.sorted(0) {
                heap.push(Reverse(Head { key: k, block: i as u32 }));
            }
        }
        let left = blocks.iter().map(Block::len).sum();
        Self { cache, heap, next: vec![0; blocks.len()], left, blocks }
    }

    /// The next pair. It stays valid as long as `self` lives.
    pub fn next(&mut self) -> Option<(&[u8], i64)> {
        let mut top = self.heap.peek_mut()?;
        let i = top.0.block as usize;
        let at = self.next[i] as usize;
        let (k, n) = self.blocks[i].sorted(at).unwrap();
        self.next[i] += 1;
        self.left -= 1;
        if let Some((next, _)) = self.blocks[i].sorted(at + 1) {
            top.0.key = next;
            drop(top);
        } else {
            std::collections::binary_heap::PeekMut::pop(top);
        }
        Some((k, n))
    }

    pub fn is_done(&self) -> bool {
        self.heap.is_empty()
    }

    /// Pairs that `next` hasn't returned.
    pub fn left(&self) -> usize {
        self.left
    }
}
