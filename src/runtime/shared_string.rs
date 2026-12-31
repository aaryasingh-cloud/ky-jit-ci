// Immutable ECMAScript string storage. Clones share ownership of the backing
// allocation. UTF-8 views are cached only for well-formed strings.
use std::borrow::Borrow;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clones_share_storage_and_index_utf16() {
        let s = SharedString::from("Aé😀Z");
        let copy = s.clone();
        assert!(Arc::ptr_eq(&s.0, &copy.0));
        assert_eq!(s.len_units(), 5);
        assert_eq!(
            (0..5).map(|i| s.unit(i).unwrap()).collect::<Vec<_>>(),
            vec![65, 233, 0xd83d, 0xde00, 90]
        );
        assert_eq!(s.unit(5), None);
        assert_eq!(s.as_str(), "Aé😀Z");
    }

    #[test]
    fn compact_latin1_and_lossless_surrogates() {
        let s = SharedString::from("éÿ");
        assert!(matches!(&*s.0, Storage::Latin1 { .. }));
        assert_eq!(s.unit(1), Some(255));
        let u = SharedUtf16::from(vec![0xd800, 65, 0xdc00]);
        let v = u.clone();
        assert!(Arc::ptr_eq(&u.0, &v.0));
        assert_eq!(&*v, &[0xd800, 65, 0xdc00]);
    }

    #[test]
    fn units_preserve_unpaired_surrogates_and_share_singletons() {
        let a = SharedString::from_units(vec![65]).unwrap();
        let b = SharedString::from("A");
        assert!(a.is_shared_with(&b));
        let wide = SharedString::from_units(vec![0xd83d, 0xde00]).unwrap();
        assert_eq!(wide.units().collect::<Vec<_>>(), vec![0xd83d, 0xde00]);
        let invalid = SharedString::from_units(vec![0xd800, 65]).unwrap_err();
        assert_eq!(&*invalid, &[0xd800, 65]);
    }

    #[test]
    fn slicing_and_concatenation_preserve_utf16() {
        let s = SharedString::from("A😀é");
        assert_eq!(s.code_point_at(1), Some(0x1f600));
        assert_eq!(s.code_point_at(2), Some(0xde00));
        assert_eq!(&*s.slice_units(1..2).unwrap_err(), &[0xd83d]);
        assert_eq!(s.slice_units(1..3).unwrap().as_str(), "😀");
        let joined = SharedString::from("é").concat(&SharedString::from("😀"));
        assert_eq!(joined.as_str(), "é😀");
        assert!(s.slice_units(0..4).unwrap().is_shared_with(&s));
    }

    #[test]
    fn equality_and_hash_match_str() {
        use std::collections::hash_map::DefaultHasher;
        let a = SharedString::from("héllo");
        let b = SharedString::from(String::from("héllo"));
        let hash = |v: &dyn Fn(&mut DefaultHasher)| {
            let mut h = DefaultHasher::new();
            v(&mut h);
            h.finish()
        };
        assert_eq!(a, b);
        assert_eq!(hash(&|h| a.hash(h)), hash(&|h| "héllo".hash(h)));
    }

    #[test]
    fn serde_preserves_original_wire_shapes() {
        let a = SharedString::from("hé😀");
        assert_eq!(serde_json::to_string(&a).unwrap(), "\"hé😀\"");
        let b = SharedUtf16::from(vec![0xd800, 65]);
        assert_eq!(serde_json::to_string(&b).unwrap(), "[55296,65]");
    }

    #[test]
    fn rope_concat_is_exact_and_flattens_once() {
        // A chain whose result exceeds SMALL_CONCAT_LIMIT becomes a rope.
        let mut acc = SharedString::from("");
        let mut oracle = String::new();
        for i in 0..500 {
            let part = format!("{i:x},");
            acc = acc.concat(&SharedString::from(&part));
            oracle.push_str(&part);
        }
        assert_eq!(acc.len_units(), oracle.encode_utf16().count());
        assert_eq!(acc.as_str(), oracle.as_str());
        assert_eq!(acc.units().collect::<Vec<_>>(), oracle.encode_utf16().collect::<Vec<_>>());
        // Flatten is cached: repeated reads return the same buffer.
        assert_eq!(acc.as_str().as_ptr(), acc.as_str().as_ptr());
        // A rope compares equal to an eagerly built flat string.
        assert_eq!(acc, SharedString::from(&oracle));
    }

    #[test]
    fn rope_spans_latin1_and_utf16() {
        let latin = "é".repeat(40);
        let wide = "😀".repeat(20);
        let rope = SharedString::from(&latin).concat(&SharedString::from(&wide));
        assert_eq!(rope.len_units(), 80);
        let mut oracle = latin.clone();
        oracle.push_str(&wide);
        assert_eq!(rope.as_str(), oracle.as_str());
        assert_eq!(rope.unit(39), Some(0xe9));
        assert_eq!(rope.unit(40), Some(0xd83d));
        assert_eq!(rope.unit(41), Some(0xde00));
        assert_eq!(rope.code_point_at(40), Some(0x1f600));
        assert_eq!(rope, SharedString::from(&oracle));
    }

    #[test]
    fn rope_slice_rejects_split_surrogate() {
        let a = SharedString::from(&"A".repeat(40));
        let b = SharedString::from("😀😀");
        let rope = a.concat(&b);
        assert_eq!(rope.slice_units(0..10).unwrap().as_str(), "A".repeat(10).as_str());
        assert_eq!(&*rope.slice_units(40..41).unwrap_err(), &[0xd83d]);
        assert_eq!(rope.slice_units(40..42).unwrap().as_str(), "😀");
    }

    #[test]
    fn deep_chain_is_bounded_and_exact() {
        let mut acc = SharedString::from("");
        let mut oracle = String::new();
        for _ in 0..3000 {
            acc = acc.concat(&SharedString::from("z"));
            oracle.push('z');
        }
        assert_eq!(acc.len_units(), 3000);
        assert_eq!(acc.as_str(), oracle.as_str());
        assert_eq!(acc.unit(0), Some(b'z' as u16));
        assert_eq!(acc.unit(2999), Some(b'z' as u16));
    }

    /// A read-then-append loop must not retain a flattened cache in every
    /// ancestor rope: once a rope becomes a child of a larger rope, its own
    /// cache is never consulted again, so `concat` replaces a cached operand
    /// with its flat leaf. The text stays exact and the tree stays shallow.
    #[test]
    fn read_then_append_does_not_retain_dead_child_caches() {
        let mut acc = SharedString::from("ab");
        let mut oracle = String::from("ab");
        for _ in 0..2000 {
            acc = acc.concat(&SharedString::from("cd"));
            oracle.push_str("cd");
            // Every iteration reads the flattened view, populating the root's
            // cache; the next append must drop it instead of nesting it.
            assert_eq!(acc.as_str().len(), oracle.len());
        }
        assert_eq!(acc.as_str(), oracle.as_str());
        fn depth(s: &SharedString) -> u16 {
            match &*s.0 {
                Storage::Rope { left, right, .. } => {
                    1 + depth(left).max(depth(right))
                }
                _ => 0,
            }
        }
        assert!(
            depth(&acc) <= 1,
            "a cached rope must be flattened before it becomes a child, depth={}",
            depth(&acc)
        );
        // Reading a rope and then slicing it must still be exact, and the
        // UTF-16-unit cache of an ancestor is likewise not carried forward.
        let mut units = SharedString::from("x");
        for i in 0..400usize {
            units = units.concat(&SharedString::from("y"));
            let at = i % 4;
            assert_eq!(units.unit(at), Some(if at == 0 { b'x' as u16 } else { b'y' as u16 }));
        }
        assert_eq!(units.len_units(), 401);
        assert_eq!(units.unit(400), Some(b'y' as u16));
        assert_eq!(units.units().filter(|&u| u == b'x' as u16).count(), 1);
    }

    /// A left-deep rope (the shape a chained `s = s + x` builds) must flatten
    /// its code units exactly once and then serve `unit`/`units`/slice/compare
    /// from the cache. Content must equal a flat oracle unit for unit.
    #[test]
    fn deep_left_rope_units_flatten_once_and_match_oracle() {
        let mut acc = SharedString::from("");
        let mut oracle = String::new();
        for i in 0..50_000u32 {
            let part = format!("{}", (b'a' + (i % 26) as u8) as char);
            acc = acc.concat(&SharedString::from(&part));
            oracle.push_str(&part);
        }
        assert!(matches!(&*acc.0, Storage::Rope { .. }), "expected a rope");
        let want: Vec<u16> = oracle.encode_utf16().collect();
        assert_eq!(acc.len_units(), want.len());
        // First unit read flattens the whole rope; it must equal the oracle.
        assert_eq!(acc.unit(0), Some(want[0]));
        assert_eq!(acc.units().collect::<Vec<_>>(), want);
        // Sampled random access agrees, including the boundaries and past-end.
        for &i in &[0usize, 1, 7, 511, 512, 513, 25_000, want.len() - 2, want.len() - 1] {
            assert_eq!(acc.unit(i), Some(want[i]), "unit({i})");
        }
        assert_eq!(acc.unit(want.len()), None);
        assert_eq!(acc.as_str(), oracle.as_str());
        assert_eq!(
            acc.slice_units(1000..1010).unwrap().as_str(),
            &oracle[1000..1010]
        );
        assert_eq!(acc, SharedString::from(&oracle));
    }

    /// Every rope shape must yield exactly the units a flat string built from
    /// the same pieces yields: left-deep, right-deep, balanced, mixed with flat
    /// leaves, Latin1 + UTF-16 (surrogate pairs), and empty operands.
    #[test]
    fn rope_shapes_agree_with_flat_oracle() {
        fn oracle(parts: &[&str]) -> Vec<u16> {
            parts.iter().flat_map(|p| p.encode_utf16()).collect()
        }
        fn check(rope: &SharedString, parts: &[&str]) {
            let want = oracle(parts);
            assert_eq!(rope.len_units(), want.len(), "len for {parts:?}");
            assert_eq!(rope.units().collect::<Vec<_>>(), want, "units for {parts:?}");
            for (i, &u) in want.iter().enumerate() {
                assert_eq!(rope.unit(i), Some(u), "unit({i}) for {parts:?}");
            }
            assert_eq!(rope.unit(want.len()), None);
            let text: String = parts.concat();
            assert_eq!(rope.as_str(), text.as_str(), "as_str for {parts:?}");
            assert!(*rope == text.as_str(), "PartialEq<str> for {parts:?}");
        }

        // Latin1 leaves long enough to pass SMALL_CONCAT_LIMIT.
        let latin_a = "é".repeat(40);
        let latin_b = "ÿ".repeat(30);
        // UTF-16 leaves with surrogate pairs.
        let wide_a = "😀".repeat(20);
        let wide_b = "𝕏z".repeat(15);
        let ascii = "A".repeat(64);

        let l = SharedString::from(&latin_a);
        let r = SharedString::from(&latin_b);
        let w = SharedString::from(&wide_a);
        let x = SharedString::from(&wide_b);
        let a = SharedString::from(&ascii);
        let e = SharedString::from("");

        // left-deep: (((a+l)+w)+x)
        let left_deep = a.concat(&l).concat(&w).concat(&x);
        check(
            &left_deep,
            &[ascii.as_str(), latin_a.as_str(), wide_a.as_str(), wide_b.as_str()],
        );
        // right-deep: (a+(l+(w+x)))
        let right_deep = a.concat(&l.concat(&w.concat(&x)));
        check(
            &right_deep,
            &[ascii.as_str(), latin_a.as_str(), wide_a.as_str(), wide_b.as_str()],
        );
        // balanced: ((a+l)+(w+x))
        let balanced = a.concat(&l).concat(&w.concat(&x));
        check(
            &balanced,
            &[ascii.as_str(), latin_a.as_str(), wide_a.as_str(), wide_b.as_str()],
        );
        // mixed flat leaf on the right, rope on the left
        let mixed = left_deep.concat(&r);
        check(
            &mixed,
            &[
                ascii.as_str(),
                latin_a.as_str(),
                wide_a.as_str(),
                wide_b.as_str(),
                latin_b.as_str(),
            ],
        );
        // empty operands are identity and must not perturb the units
        check(&a.concat(&e), &[ascii.as_str()]);
        check(&e.concat(&w), &[wide_a.as_str()]);
        assert_eq!(e.concat(&e).len_units(), 0);
        // Ropes compare unit-wise to each other.
        assert_eq!(left_deep, a.concat(&l).concat(&w).concat(&x));
    }

    /// Concatenation must stay lazy: building the rope allocates no flattened
    /// buffer, and only a unit read materializes (and caches) it.
    #[test]
    fn rope_units_are_flattened_lazily_and_cached() {
        let mut acc = SharedString::from("ab");
        for _ in 0..2000 {
            acc = acc.concat(&SharedString::from("cd"));
        }
        let units_empty = |s: &SharedString| match &*s.0 {
            Storage::Rope { units, .. } => units.get().is_none(),
            _ => panic!("expected a rope"),
        };
        let units_full = |s: &SharedString| match &*s.0 {
            Storage::Rope { units, .. } => units.get().is_some(),
            _ => panic!("expected a rope"),
        };
        // Length is O(1) and does not flatten.
        assert_eq!(acc.len_units(), 2 + 2000 * 2);
        assert!(units_empty(&acc), "concat/len must not flatten the rope");
        // The first unit read flattens once and caches it.
        assert_eq!(acc.unit(0), Some(b'a' as u16));
        assert!(units_full(&acc), "a unit read must populate the cache");
        // Re-reading is served from the cache and stays exact.
        assert_eq!(acc.unit(4001), Some(b'd' as u16));
        assert_eq!(acc.unit(4002), None);
        assert_eq!(acc.units().len(), 4002);
        assert!(acc.as_str().starts_with("abcd"));
        assert_eq!(acc.as_str().len(), 4002);
    }
}

/// Results at or below this code-unit length are concatenated eagerly. The
/// rope bookkeeping (an extra `Arc` node plus two `SharedString` handles) is
/// not worth it for short strings, and the eager copy is a single allocation —
/// exactly the pre-rope behaviour — so short-string concatenation is
/// byte-for-byte unchanged.
const SMALL_CONCAT_LIMIT: usize = 32;

/// Maximum depth of a lazy concat node. Past this, `concat` flattens both
/// operands into flat leaves before joining, so a pathological left-deep
/// append chain can never build a tree taller than this. `unit`/`as_str`
/// recursion is therefore bounded by `MAX_ROPE_DEPTH`.
///
/// The value trades copy frequency against tree depth: a chained
/// `s = s + x + x + …` (also `s.concat`) builds a left-deep tree of depth 1, 2,
/// …, `MAX_ROPE_DEPTH` and only flattens the running prefix once every
/// `MAX_ROPE_DEPTH` appends, so the total flatten work is `O(n² / MAX_ROPE_DEPTH)`
/// instead of the eager `O(n²)`. At 512 (recursion-safe: `as_str`/`unit` walk at
/// most 512 frames) a 200k append chain copies ~`n²/1024 ≈ 39M` code units
/// (~tens of MB) versus the eager ~`n²/2 ≈ 20G` units (~80 GB) — a >1000×
/// reduction — while `unit()` stays `O(MAX_ROPE_DEPTH)` = O(1) constant work.
const MAX_ROPE_DEPTH: u16 = 512;

#[derive(Debug)]
enum Storage {
    Ascii(String),
    Latin1 {
        units: Box<[u8]>,
        utf8: OnceLock<String>,
    },
    Utf16 {
        units: Box<[u16]>,
        utf8: OnceLock<String>,
    },
    /// Lazy concatenation of two well-formed strings. `len` caches the UTF-16
    /// code-unit length (so `length` is O(1) and never forces a flatten) and
    /// `depth` bounds the tree height. `utf8` caches the flattened UTF-8 view
    /// on first read; because concatenating two well-formed UTF-16 sequences
    /// is well-formed, the flattened text is exactly the eager-copy text.
    ///
    /// `units` caches the flattened UTF-16 code units on first *unit* read.
    /// Without it, `unit(i)`/`units()` descend the tree per code unit — O(depth)
    /// each — so a 200k-unit left-deep rope (the shape a chained `s = s + x`
    /// builds) costs O(len·depth) ≈ 100M tree steps to read. Flattening the
    /// leaves once into this buffer makes every later `unit`/`units`/slice/
    /// compare O(1) amortized, at the cost of one `len`-unit allocation — and
    /// only when the units are actually consumed, so concatenation stays lazy.
    /// A rope is immutable once built, so the cached buffer can never go stale;
    /// it is an owned `Box<[u16]>` inside the `Arc<Storage>` node, not a view
    /// into the heap, so it stays valid for the string's lifetime.
    Rope {
        left: SharedString,
        right: SharedString,
        len: usize,
        depth: u16,
        utf8: OnceLock<String>,
        units: OnceLock<Box<[u16]>>,
    },
}

/// A well-formed JavaScript string. The UTF-16 index is established at
/// construction, and UTF-8 views are materialized lazily for Rust APIs.
#[derive(Clone)]
pub struct SharedString(Arc<Storage>);

impl SharedString {
    fn single_latin1(unit: u8) -> Self {
        static UNITS: OnceLock<[SharedString; 256]> = OnceLock::new();
        UNITS.get_or_init(|| {
            std::array::from_fn(|i| {
                if i < 128 {
                    Self(Arc::new(Storage::Ascii(char::from(i as u8).to_string())))
                } else {
                    Self(Arc::new(Storage::Latin1 {
                        units: Box::from([i as u8]),
                        utf8: OnceLock::new(),
                    }))
                }
            })
        })[unit as usize]
            .clone()
    }

    pub fn from_units(units: Vec<u16>) -> Result<Self, SharedUtf16> {
        if units.len() == 1 && units[0] <= 255 {
            return Ok(Self::single_latin1(units[0] as u8));
        }
        if units.iter().all(|&u| u <= 255) {
            let storage = if units.iter().all(|&u| u < 128) {
                Storage::Ascii(units.iter().map(|&u| char::from(u as u8)).collect())
            } else {
                Storage::Latin1 {
                    units: units.iter().map(|&u| u as u8).collect(),
                    utf8: OnceLock::new(),
                }
            };
            return Ok(Self(Arc::new(storage)));
        }
        if char::decode_utf16(units.iter().copied()).any(|c| c.is_err()) {
            Err(SharedUtf16::from(units))
        } else {
            Ok(Self(Arc::new(Storage::Utf16 {
                units: units.into_boxed_slice(),
                utf8: OnceLock::new(),
            })))
        }
    }

    /// Read a Unicode code point at a UTF-16 offset, retaining lone surrogates.
    pub fn code_point_at(&self, index: usize) -> Option<u32> {
        let a = u32::from(self.unit(index)?);
        if (0xd800..0xdc00).contains(&a) {
            if let Some(b) = index
                .checked_add(1)
                .and_then(|i| self.unit(i))
                .map(u32::from)
            {
                if (0xdc00..0xe000).contains(&b) {
                    return Some(0x10000 + ((a - 0xd800) << 10) + b - 0xdc00);
                }
            }
        }
        Some(a)
    }

    /// A range may split a surrogate pair, so the result can be ill-formed.
    pub fn slice_units(&self, range: std::ops::Range<usize>) -> Result<Self, SharedUtf16> {
        let end = range.end.min(self.len_units());
        let start = range.start.min(end);
        if start == 0 && end == self.len_units() {
            return Ok(self.clone());
        }
        match &*self.0 {
            Storage::Ascii(s) => Ok(Self::from(&s[start..end])),
            Storage::Latin1 { units, .. } => {
                Self::from_units(units[start..end].iter().copied().map(u16::from).collect())
            }
            Storage::Utf16 { units, .. } => Self::from_units(units[start..end].to_vec()),
            // A rope slice is materialized by code unit, then rebuilt through
            // the same `from_units` path a flat slice uses — so a range that
            // splits a surrogate pair is rejected into `SharedUtf16` exactly as
            // an eager copy would reject it.
            Storage::Rope { .. } => {
                let units: Vec<u16> = self.units().collect();
                Self::from_units(units[start..end].to_vec())
            }
        }
    }

    fn append_latin1(&self, output: &mut Vec<u8>) -> bool {
        match &*self.0 {
            Storage::Ascii(s) => output.extend_from_slice(s.as_bytes()),
            Storage::Latin1 { units, .. } => output.extend_from_slice(units),
            // A rope (or any non-Latin1 storage) cannot be appended byte-wise;
            // the caller falls back to the code-unit path, which is exact.
            Storage::Utf16 { .. } | Storage::Rope { .. } => return false,
        }
        true
    }

    /// Tree height of this string: 0 for a flat leaf, one more than its taller
    /// child for a rope.
    #[inline]
    fn depth(&self) -> u16 {
        match &*self.0 {
            Storage::Rope { depth, .. } => *depth,
            _ => 0,
        }
    }

    /// Materialize a flat string with exactly the same code units as `self`.
    /// A flat string is cloned (cheap `Arc` bump); a rope is re-encoded through
    /// the well-formed UTF-8 view, so the representation (Ascii/Latin1/Utf16)
    /// is chosen by the same rules as any other construction.
    fn flatten_to_flat(&self) -> Self {
        if !matches!(&*self.0, Storage::Rope { .. }) {
            return self.clone();
        }
        // `as_str` flattens the rope once (and caches it); `From<String>`
        // re-derives the exact code units and the tightest storage class.
        Self::from(self.as_str())
    }

    /// A rope that has already materialized a flattened UTF-8 view or UTF-16
    /// unit buffer carries a cache that is **dead weight as a rope child**:
    /// flattening a parent walks the leaves directly (`append_flat` /
    /// `collect_flat_units`), never a child's cache. A read-then-append chain
    /// (`s += "a"; s.indexOf(...)` each step) would otherwise keep up to
    /// `MAX_ROPE_DEPTH` stale flattened copies alive inside the ancestor
    /// chain — measured 66 MiB peak for a 100 kB accumulator reading
    /// `indexOf` on every append, versus 17 MiB without the read.
    ///
    /// Replace such an operand with its flat leaf before wrapping it, so the
    /// stale cache dies with the old node. The result is identical in code
    /// units and representation (flat leaf), and subsequent appends of an
    /// unread rope still stay O(1).
    fn flatten_if_cached(&self) -> Option<Self> {
        match &*self.0 {
            Storage::Rope { utf8, units, .. }
                if utf8.get().is_some() || units.get().is_some() =>
            {
                Some(self.flatten_to_flat())
            }
            _ => None,
        }
    }

    pub fn concat(&self, other: &Self) -> Self {
        if self.len_units() == 0 {
            return other.clone();
        }
        if other.len_units() == 0 {
            return self.clone();
        }
        let len = self.len_units() + other.len_units();
        // Short results stay flat: one allocation, identical to the pre-rope
        // eager path (and both operands are necessarily flat, since a rope is
        // only ever built past `SMALL_CONCAT_LIMIT`).
        if len <= SMALL_CONCAT_LIMIT {
            return self.eager_concat(other);
        }
        // Drop a child's stale flatten cache before it becomes a leaf of the
        // new rope (see `flatten_if_cached`). The flattened leaf is exact, so
        // the representation is still well-formed UTF-8 / lossless UTF-16.
        let self_flat = self.flatten_if_cached();
        let self_ref = self_flat.as_ref().unwrap_or(self);
        let other_flat = other.flatten_if_cached();
        let other_ref = other_flat.as_ref().unwrap_or(other);
        let depth = self_ref.depth().max(other_ref.depth()).saturating_add(1);
        if depth <= MAX_ROPE_DEPTH {
            // O(1): share both operands, cache the total length and depth.
            return Self(Arc::new(Storage::Rope {
                left: self_ref.clone(),
                right: other_ref.clone(),
                len,
                depth,
                utf8: OnceLock::new(),
                units: OnceLock::new(),
            }));
        }
        // Past the depth cap, flatten both sides to flat leaves so the tree
        // stays shallow. The copy is exact (same code units) and the resulting
        // node is depth 1; a long append chain therefore copies the running
        // prefix at most once every `MAX_ROPE_DEPTH` appends instead of on
        // every append.
        let left = self_ref.flatten_to_flat();
        let right = other_ref.flatten_to_flat();
        Self(Arc::new(Storage::Rope {
            left,
            right,
            len,
            depth: 1,
            utf8: OnceLock::new(),
            units: OnceLock::new(),
        }))
    }

    /// The pre-rope eager concatenation. Used for short results and when
    /// flattening a rope; always returns flat storage.
    fn eager_concat(&self, other: &Self) -> Self {
        if let (Storage::Ascii(a), Storage::Ascii(b)) = (&*self.0, &*other.0) {
            let mut result = String::with_capacity(a.len() + b.len());
            result.push_str(a);
            result.push_str(b);
            return Self::from(result);
        }
        if !matches!(&*self.0, Storage::Utf16 { .. } | Storage::Rope { .. })
            && !matches!(&*other.0, Storage::Utf16 { .. } | Storage::Rope { .. })
        {
            let mut result = Vec::with_capacity(self.len_units() + other.len_units());
            self.append_latin1(&mut result);
            other.append_latin1(&mut result);
            return Self(Arc::new(Storage::Latin1 {
                units: result.into_boxed_slice(),
                utf8: OnceLock::new(),
            }));
        }
        let units = self.units().chain(other.units()).collect::<Vec<_>>();
        // Concatenating well-formed strings preserves well-formedness.
        Self(Arc::new(Storage::Utf16 {
            units: units.into_boxed_slice(),
            utf8: OnceLock::new(),
        }))
    }

    pub fn units(&self) -> impl ExactSizeIterator<Item = u16> + '_ {
        let back = self.len_units();
        let src = match &*self.0 {
            // Flatten once, then walk the cached buffer directly: O(len) total
            // instead of O(len · depth) tree descents for a deep rope.
            Storage::Rope { .. } => UnitsSource::Slice(self.rope_units()),
            _ => UnitsSource::Indexed(self),
        };
        Units { src, front: 0, back }
    }
}

impl From<String> for SharedString {
    fn from(s: String) -> Self {
        if s.len() == 1 {
            return Self::single_latin1(s.as_bytes()[0]);
        }
        if s.len() == 2 {
            let mut chars = s.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                if (c as u32) <= 255 {
                    return Self::single_latin1(c as u8);
                }
            }
        }
        if s.is_ascii() {
            return Self(Arc::new(Storage::Ascii(s)));
        }
        let units: Vec<u16> = s.encode_utf16().collect();
        let utf8 = OnceLock::new();
        let storage = if units.iter().all(|&u| u <= 255) {
            Storage::Latin1 {
                units: units.iter().map(|&u| u as u8).collect(),
                utf8,
            }
        } else {
            Storage::Utf16 {
                units: units.into_boxed_slice(),
                utf8,
            }
        };
        Self(Arc::new(storage))
    }
}

impl From<&str> for SharedString {
    fn from(s: &str) -> Self {
        if s.len() == 1 {
            return Self::single_latin1(s.as_bytes()[0]);
        }
        Self::from(s.to_owned())
    }
}

impl SharedString {
    #[inline]
    pub fn len_units(&self) -> usize {
        match &*self.0 {
            Storage::Ascii(s) => s.len(),
            Storage::Latin1 { units, .. } => units.len(),
            Storage::Utf16 { units, .. } => units.len(),
            Storage::Rope { len, .. } => *len,
        }
    }

    #[inline]
    pub fn unit(&self, index: usize) -> Option<u16> {
        match &*self.0 {
            Storage::Ascii(s) => s.as_bytes().get(index).copied().map(u16::from),
            Storage::Latin1 { units, .. } => units.get(index).copied().map(u16::from),
            Storage::Utf16 { units, .. } => units.get(index).copied(),
            // Index the cached flat buffer. The first access flattens the whole
            // rope once (O(len)); every later unit is a single slice index, so
            // repeated indexing of a deep rope is O(1) amortized instead of an
            // O(depth) descent per code unit.
            Storage::Rope { len, .. } => {
                let len = *len;
                if index >= len {
                    None
                } else {
                    self.rope_units().get(index).copied()
                }
            }
        }
    }

    pub fn as_str(&self) -> &str {
        match &*self.0 {
            Storage::Ascii(s) => s,
            Storage::Latin1 { units, utf8 } => {
                utf8.get_or_init(|| units.iter().map(|&u| char::from(u)).collect())
            }
            Storage::Utf16 { units, utf8 } => {
                utf8.get_or_init(|| String::from_utf16(units).expect("well-formed string storage"))
            }
            // Flatten on first read and cache it: repeated reads copy nothing.
            // The flatten walks the tree leaf-by-leaf (`append_flat`) so each
            // leaf's text is copied into the output exactly ONCE. A naive
            // `push_str(left.as_str()) + push_str(right.as_str())` would copy
            // the whole left subtree at every level of a left-deep rope (the
            // shape a chained `s = s + x` builds), i.e. O(depth * len) — the
            // `append_flat` traversal makes it O(len). Each leaf is well-formed
            // UTF-8, so the join is exactly the eager copy's text (UTF-8 is a
            // bijection on well-formed UTF-16 code-unit sequences).
            Storage::Rope { len, utf8, .. } => utf8.get_or_init(|| {
                let mut out = String::with_capacity(*len);
                self.append_flat(&mut out);
                out
            }),
        }
    }

    /// Append this string's flattened text to `out`, visiting each leaf of a
    /// rope exactly once. Iterative in the LEAVES (recursion depth is bounded
    /// by `MAX_ROPE_DEPTH`), so flattening a deep rope is O(len) rather than
    /// O(depth * len). A leaf's `as_str` is O(1) (its storage is already flat).
    fn append_flat(&self, out: &mut String) {
        match &*self.0 {
            Storage::Rope { left, right, .. } => {
                left.append_flat(out);
                right.append_flat(out);
            }
            _ => out.push_str(self.as_str()),
        }
    }

    /// The rope's flattened UTF-16 code units, computed once on first use and
    /// cached in the node. Only `Storage::Rope` has a units cache; other
    /// storages return an empty slice (callers gate on the variant).
    ///
    /// The flatten visits every leaf exactly once, so it is O(len) even for a
    /// left-deep rope; the buffer is an owned `Box<[u16]>` stored inside the
    /// immutable `Arc<Storage>`, so it is safe to keep for the string's whole
    /// lifetime and never dangles across a GC move.
    fn rope_units(&self) -> &[u16] {
        match &*self.0 {
            Storage::Rope { units, len, .. } => {
                let buf = units.get_or_init(|| {
                    let mut out = Vec::with_capacity(*len);
                    self.collect_flat_units(&mut out);
                    debug_assert_eq!(
                        out.len(),
                        *len,
                        "rope length must equal its flattened unit count"
                    );
                    out.into_boxed_slice()
                });
                &buf[..]
            }
            _ => &[],
        }
    }

    /// Append this string's code units to `out`, visiting each leaf of a rope
    /// exactly once (recursion is bounded by `MAX_ROPE_DEPTH`). Each leaf is a
    /// flat storage whose units are copied straight through, so the total work
    /// is O(len). This is the code-unit analogue of `append_flat`, and the
    /// result is exactly the sequence the old per-unit tree descent produced.
    fn collect_flat_units(&self, out: &mut Vec<u16>) {
        match &*self.0 {
            Storage::Rope { left, right, .. } => {
                left.collect_flat_units(out);
                right.collect_flat_units(out);
            }
            Storage::Ascii(s) => out.extend(s.as_bytes().iter().map(|&b| u16::from(b))),
            Storage::Latin1 { units, .. } => out.extend(units.iter().map(|&u| u16::from(u))),
            Storage::Utf16 { units, .. } => out.extend_from_slice(units),
        }
    }

    pub fn is_shared_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Where a [`Units`] iterator reads code units from. A rope reads its cached
/// flattened buffer (a plain slice walk); a flat string indexes its own storage
/// (also O(1) per unit). Both are borrow-only, so no allocation on iteration.
#[derive(Clone, Copy)]
enum UnitsSource<'a> {
    Slice(&'a [u16]),
    Indexed(&'a SharedString),
}

/// Iterator over a string's UTF-16 code units. `ExactSizeIterator`, and
/// double-ended, matching the previous `(0..len).map(unit)` behaviour item for
/// item while letting a rope walk its flattened cache directly.
struct Units<'a> {
    src: UnitsSource<'a>,
    front: usize,
    back: usize,
}

impl Units<'_> {
    #[inline]
    fn at(&self, index: usize) -> u16 {
        match self.src {
            UnitsSource::Slice(s) => s[index],
            UnitsSource::Indexed(s) => s.unit(index).expect("index below len_units"),
        }
    }
}

impl Iterator for Units<'_> {
    type Item = u16;
    #[inline]
    fn next(&mut self) -> Option<u16> {
        if self.front >= self.back {
            return None;
        }
        let i = self.front;
        self.front = i + 1;
        Some(self.at(i))
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.back - self.front;
        (n, Some(n))
    }
}

impl DoubleEndedIterator for Units<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<u16> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        Some(self.at(self.back))
    }
}

impl ExactSizeIterator for Units<'_> {}

impl Deref for SharedString {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}
impl Borrow<str> for SharedString {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}
impl fmt::Debug for SharedString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_str().fmt(f)
    }
}
impl fmt::Display for SharedString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_str().fmt(f)
    }
}
impl PartialEq for SharedString {
    fn eq(&self, other: &Self) -> bool {
        if self.is_shared_with(other) {
            return true;
        }
        // A rope can equal a flat string (or another rope) with the same code
        // units, so compare unit-wise instead of by storage class. The length
        // check first makes the common unequal case O(1).
        if matches!(&*self.0, Storage::Rope { .. }) || matches!(&*other.0, Storage::Rope { .. }) {
            return self.len_units() == other.len_units() && self.units().eq(other.units());
        }
        match (&*self.0, &*other.0) {
            (Storage::Ascii(a), Storage::Ascii(b)) => a == b,
            (Storage::Ascii(a), Storage::Latin1 { units: b, .. })
            | (Storage::Latin1 { units: b, .. }, Storage::Ascii(a)) => a.as_bytes() == b.as_ref(),
            (Storage::Latin1 { units: a, .. }, Storage::Latin1 { units: b, .. }) => a == b,
            (Storage::Utf16 { units: a, .. }, Storage::Utf16 { units: b, .. }) => a == b,
            _ => false,
        }
    }
}
impl Eq for SharedString {}
impl Hash for SharedString {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_str().hash(state)
    }
}
impl serde::Serialize for SharedString {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}
impl<'de> serde::Deserialize<'de> for SharedString {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        <String as serde::Deserialize>::deserialize(deserializer).map(Self::from)
    }
}

/// Lossless UTF-16 storage for strings containing unpaired surrogates.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SharedUtf16(Arc<[u16]>);

impl From<Vec<u16>> for SharedUtf16 {
    fn from(units: Vec<u16>) -> Self {
        Self(units.into())
    }
}
impl Deref for SharedUtf16 {
    type Target = [u16];
    fn deref(&self) -> &[u16] {
        &self.0
    }
}
impl serde::Serialize for SharedUtf16 {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serde::Serialize::serialize(self.0.as_ref(), serializer)
    }
}
impl<'de> serde::Deserialize<'de> for SharedUtf16 {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        <Vec<u16> as serde::Deserialize>::deserialize(deserializer).map(Self::from)
    }
}

impl Default for SharedString {
    fn default() -> Self {
        Self::from("")
    }
}
impl AsRef<str> for SharedString {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}
impl From<&String> for SharedString {
    fn from(s: &String) -> Self {
        Self::from(s.as_str())
    }
}
impl From<SharedString> for String {
    fn from(s: SharedString) -> Self {
        s.as_str().to_owned()
    }
}
impl PartialEq<str> for SharedString {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}
impl PartialEq<&str> for SharedString {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}
impl PartialEq<String> for SharedString {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other
    }
}
impl SharedUtf16 {
    pub fn as_slice(&self) -> &[u16] {
        &self.0
    }
}
impl From<&[u16]> for SharedUtf16 {
    fn from(units: &[u16]) -> Self {
        Self(Arc::from(units))
    }
}

impl FromIterator<char> for SharedString {
    fn from_iter<T: IntoIterator<Item = char>>(iter: T) -> Self {
        Self::from(iter.into_iter().collect::<String>())
    }
}
impl PartialEq<SharedString> for String {
    fn eq(&self, other: &SharedString) -> bool {
        self.as_str() == other.as_str()
    }
}
impl FromIterator<u16> for SharedUtf16 {
    fn from_iter<T: IntoIterator<Item = u16>>(iter: T) -> Self {
        Self::from(iter.into_iter().collect::<Vec<_>>())
    }
}
impl PartialEq<Vec<u16>> for SharedUtf16 {
    fn eq(&self, other: &Vec<u16>) -> bool {
        self.as_slice() == other.as_slice()
    }
}
impl PartialEq<SharedUtf16> for Vec<u16> {
    fn eq(&self, other: &SharedUtf16) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<'a> FromIterator<&'a char> for SharedString {
    fn from_iter<T: IntoIterator<Item = &'a char>>(iter: T) -> Self {
        iter.into_iter().copied().collect()
    }
}
impl<'a> FromIterator<&'a str> for SharedString {
    fn from_iter<T: IntoIterator<Item = &'a str>>(iter: T) -> Self {
        Self::from(iter.into_iter().collect::<String>())
    }
}
impl FromIterator<String> for SharedString {
    fn from_iter<T: IntoIterator<Item = String>>(iter: T) -> Self {
        Self::from(iter.into_iter().collect::<String>())
    }
}
impl std::ops::Add<&SharedString> for SharedString {
    type Output = Self;
    fn add(self, other: &SharedString) -> Self {
        self.concat(other)
    }
}
impl std::ops::Add<&String> for SharedString {
    type Output = Self;
    fn add(self, other: &String) -> Self {
        self.concat(&Self::from(other))
    }
}
impl AsRef<std::ffi::OsStr> for SharedString {
    fn as_ref(&self) -> &std::ffi::OsStr {
        self.as_str().as_ref()
    }
}
