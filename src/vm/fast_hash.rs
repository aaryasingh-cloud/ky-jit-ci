//! Fast hasher for the VM's side tables.
//!
//! `std::collections::HashMap` defaults to SipHash-1-3, which is a
//! DoS-resistant but deliberately slow keyed hash. The VM's own side tables
//! (`property_attrs`, `builtin_protos`, the shape/own-slot caches) are
//! keyed by small integers and very short strings and are touched on every
//! property access and every closure creation, so the default hasher shows
//! up as a double-digit share of interpreter time.
//!
//! This is an FxHash-style multiplicative hasher: it is not
//! collision-resistant and must never be used for keys an attacker
//! controls directly. Every map that adopts it is either keyed by a VM
//! internal id, or by a property name whose worst-case collision behaviour
//! is a slow lookup — never a correctness or isolation issue, because the
//! map still compares keys for equality on every probe.

use std::hash::{BuildHasherDefault, Hasher};

/// Multiplicative (FxHash-style) hasher over the byte stream.
#[derive(Default)]
pub struct FxHasher {
    hash: u64,
}

const K: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // 8 bytes at a time, then the tail. Short keys (the common case)
        // take a single iteration.
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rem.len()].copy_from_slice(rem);
            self.add(u64::from_le_bytes(buf));
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
}

/// `BuildHasher` for [`FxHasher`].
pub type FxBuildHasher = BuildHasherDefault<FxHasher>;

/// `HashMap` with [`FxBuildHasher`].
pub type FxHashMap<K, V> = std::collections::HashMap<K, V, FxBuildHasher>;

/// `HashSet` with [`FxBuildHasher`].
pub type FxHashSet<K> = std::collections::HashSet<K, FxBuildHasher>;

/// VM descriptor side table. Unlike std::HashMap, hashbrown permits a
/// heterogeneous lookup key, so a hot property read/write never needs to
/// allocate a temporary String merely to find (object index, key).
///
/// The table itself is `runtime::value::AttrTable`: the same hashbrown map,
/// with an exact negative memo for the overwhelmingly common "no attribute
/// recorded for this (object, key)" answer, and an epoch that is bumped by
/// every mutable access so a memoised absence can never outlive a mutation.
pub type PropertyAttrs = crate::runtime::value::AttrTable;

/// Heterogeneous borrowed query for PropertyAttrs. The Hash implementation
/// intentionally hashes the SAME two fields, in the SAME order, as the owned
/// (usize, String) tuple. Equality always checks both the object and the
/// entire property name; it never uses a probabilistic fingerprint.
pub struct PropertyAttrQuery<'a> {
    /// Read by `runtime::value::AttrTable::get` to address its negative memo.
    pub(crate) object: usize,
    /// Ditto. Both fields are the exact key the map is probed with, never a
    /// fingerprint.
    pub(crate) name: &'a str,
}

impl std::hash::Hash for PropertyAttrQuery<'_> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.object, state);
        std::hash::Hash::hash(self.name, state);
    }
}
impl hashbrown::Equivalent<(usize, String)> for PropertyAttrQuery<'_> {
    #[inline]
    fn equivalent(&self, other: &(usize, String)) -> bool {
        self.object == other.0 && self.name == other.1
    }
}
#[inline]
pub fn attr_key<'a>(object: usize, name: &'a str) -> PropertyAttrQuery<'a> {
    PropertyAttrQuery { object, name }
}

#[cfg(test)]
mod borrowed_property_attr_tests {
    use super::{attr_key, PropertyAttrs};
    #[test]
    fn exact_borrowed_attribute_key_matches_owned_tuple() {
        let mut attrs = PropertyAttrs::default();
        attrs.insert((11, "value".to_owned()), (false, true, false));
        attrs.insert((12, "value".to_owned()), (true, false, true));
        attrs.insert((11, "other".to_owned()), (true, true, true));
        assert_eq!(attrs.get(&attr_key(11, "value")), Some(&(false,true,false)));
        assert_eq!(attrs.get(&attr_key(12, "value")), Some(&(true,false,true)));
        assert_eq!(attrs.get(&attr_key(11, "other")), Some(&(true,true,true)));
        assert_eq!(attrs.get(&attr_key(12, "other")), None);
        assert_eq!(attrs.get(&attr_key(11, "VALUe")), None);
        assert_eq!(attrs.get(&attr_key(0, "value")), None);
        assert_eq!(attrs.remove(&attr_key(11, "value")), Some((false,true,false)));
        assert_eq!(attrs.get(&attr_key(11, "value")), None);
    }
}
