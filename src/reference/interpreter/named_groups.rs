//! Named capture group `.groups` object for RegExp match results.
//!
//! ES RegExpBuiltinExec adds a `groups` own property to the match array when
//! the pattern contains named capture groups: an object mapping each name to
//! its captured substring (or `undefined` when the group did not participate).
//! Patterns without named groups get no `groups` property at all.
//!
//! Duplicate names (legal across alternatives in non-unicode mode) resolve to
//! the last *participating* group's value: a group that did not take part in
//! the match leaves an earlier duplicate's captured value in place
//! (`/(?<x>a)|(?<x>b)/` on `"bab"` reports `groups.x === "b"`).
use super::{Interpreter, Value};
use crate::runtime::regexp::Match;

impl Interpreter {
    /// Build the `groups` object for a match, or `None` when the pattern has
    /// no named capture groups.
    pub(crate) fn regex_named_groups(&mut self, s: &str, m: &Match) -> Option<Value> {
        if m.names.is_empty() {
            return None;
        }
        let chars: Vec<char> = s.chars().collect();
        let sub = |a: usize, b: usize| -> Value {
            Value::String(chars[a..b].iter().collect())
        };
        self.regex_named_groups_with(m,sub)
    }
    pub(super) fn regex_named_groups_units(&mut self,u:&[u16],m:&Match)->Option<Value>{
        if m.names.is_empty(){return None;}
        self.regex_named_groups_with(m,|a,b|Value::from_utf16_units(u[a..b].to_vec()))
    }
    fn regex_named_groups_with(&mut self,m:&Match,sub:impl Fn(usize,usize)->Value)->Option<Value>{
        let pairs:Vec<(String,Value)>=crate::runtime::regexp_results::named_ranges(m).into_iter()
            .map(|(name,range)|(name,range.map_or(Value::Undefined,|(a,b)|sub(a,b)))).collect();
        // ES 22.2.5.2 step 24.a: groups is ObjectCreate(null) — a null-
        // prototype object whose named properties are ordinary data
        // properties (a group named `__proto__` must NOT touch the proto
        // setter: groups-object.js).
        let names: Vec<String> = pairs.iter().map(|(k, _)| k.clone()).collect();
        let shape = self.heap.create_shape(
            "Object".into(),
            names,
            vec![],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj_ref = self.heap.allocate(shape, pairs.len());
        for (i, (_, v)) in pairs.into_iter().enumerate() {
            self.heap.get_mut(obj_ref).fields[i] = v;
        }
        crate::vm::helpers::set_proto_link(self.heap.get_mut(obj_ref), None);
        self.null_prototype_objects.insert(obj_ref.0);
        Some(Value::Object(obj_ref))
    }
}