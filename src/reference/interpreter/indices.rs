//! RegExp `d` flag (hasIndices) support: the `indices` match-result property.
//!
//! ES2022 `MakeIndicesArray` builds an array of length `ngroups + 1` where
//! element 0 is `[matchStart, matchEnd]` and element *i* is the
//! `[start, end]` pair of capture group *i* — or `undefined` when that group
//! did not participate in the match. When the pattern has named capture
//! groups, an additional `indices.groups` object maps each name to its pair.
//!
//! Indices are char indices, matching the `index`/`input` convention used by
//! the rest of this interpreter (identical to UTF-16 code units for ASCII;
//! documented approximation otherwise).
use super::{Interpreter, Value};
use crate::runtime::regexp::Match;

impl Interpreter {
    /// A two-element `[start, end]` array (used by `indices`).
    fn regex_index_pair(&mut self, a: usize, b: usize) -> Value {
        self.make_array(vec![Value::Number(a as f64), Value::Number(b as f64)])
    }

    /// Build the `indices` array for a match, or `None` when the `d` flag is
    /// not set.
    pub(crate) fn regex_match_indices(&mut self, m: &Match, has_indices: bool) -> Option<Value> {
        if !has_indices {
            return None;
        }
        let elems=crate::runtime::regexp_results::index_ranges(m).into_iter().map(|g|match g{
            Some((a,b))=>self.regex_index_pair(a,b),None=>Value::Undefined
        }).collect();
        let arr = self.make_array(elems);
        if !m.names.is_empty() {
            if let Value::Object(ao) = &arr {
                let pairs=crate::runtime::regexp_results::named_ranges(m).into_iter().map(|(name,range)|{
                    let v=range.map_or(Value::Undefined,|(a,b)|self.regex_index_pair(a,b));
                    (name,v)
                }).collect();
                let g = self.make_object_value(pairs);
                self.array_named
                    .entry(ao.0)
                    .or_default()
                    .insert("groups".to_string(), g);
            }
        }
        Some(arr)
    }
}