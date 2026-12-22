//! Staged RegExpBuiltinExec boundary, reusing the canonical matcher.
//! A caller must brand-check, ToString the input and Get/ToLength lastIndex
//! (even for non-global regexps) before executing. No guest call occurs here.
use jx_ir::ir::types::{ElemKind, Type};
use jx_ir::runtime::{
    object::set_proto_link,
    regexp::{Match, Regex},
    value::Value,
};
use jx_ir::vm::Interpreter;

pub struct ExecPlan {
    pub matched: Option<Match>,
    pub last_index_write: Option<usize>,
}
#[derive(Default)]
pub struct ExecScratch {
    units: Vec<u32>,
    captures: Vec<Option<(usize, usize)>>,
}

pub fn plan(
    rx: &Regex,
    subject: &[u16],
    last_index: u64,
    scratch: &mut ExecScratch,
) -> Result<ExecPlan, String> {
    let writes = rx.flags.global || rx.flags.sticky;
    let start = if writes { last_index } else { 0 };
    let matched = if start > subject.len() as u64 {
        None
    } else {
        rx.find_utf16_into(
            subject,
            start as usize,
            rx.flags.sticky,
            &mut scratch.units,
            &mut scratch.captures,
        )?
    };
    let last_index_write = if writes {
        Some(matched.as_ref().map_or(0, |m| m.end))
    } else {
        None
    };
    Ok(ExecPlan {
        matched,
        last_index_write,
    })
}
/// A parked builtin owns only native match data. Guest receiver and original
/// input are rooted in the canonical continuation frame, not in this object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecRequest {
    SetLastIndex(usize),
    RecordLegacy,
    Complete,
}
pub struct PendingExec {
    plan: ExecPlan,
    phase: ExecRequest,
}
impl PendingExec {
    pub fn new(plan: ExecPlan) -> Self {
        let phase = match plan.last_index_write {
            Some(i) => ExecRequest::SetLastIndex(i),
            None if plan.matched.is_some() => ExecRequest::RecordLegacy,
            None => ExecRequest::Complete,
        };
        Self { plan, phase }
    }
    pub fn request(&self) -> ExecRequest {
        self.phase
    }
    pub fn match_for_legacy(&self) -> Option<&Match> {
        if self.phase == ExecRequest::RecordLegacy {
            self.plan.matched.as_ref()
        } else {
            None
        }
    }
    /// Invoke only after successful completion of the requested operation.
    /// A rejected/throwing Set must discard this continuation, with no
    /// legacy update or match-result allocation.
    pub fn acknowledge(&mut self) -> Result<(), String> {
        self.phase = match self.phase {
            ExecRequest::SetLastIndex(_) if self.plan.matched.is_some() => {
                ExecRequest::RecordLegacy
            }
            ExecRequest::SetLastIndex(_) | ExecRequest::RecordLegacy => ExecRequest::Complete,
            ExecRequest::Complete => {
                return Err("InternalError: RegExp execution already complete".into())
            }
        };
        Ok(())
    }
    pub fn finish(
        self,
        vm: &mut Interpreter,
        subject: &[u16],
        indices: bool,
        boolean_only: bool,
    ) -> Result<Value, String> {
        if self.phase != ExecRequest::Complete {
            return Err("InternalError: incomplete RegExp execution".into());
        }
        if boolean_only {
            return Ok(Value::Bool(self.plan.matched.is_some()));
        }
        match self.plan.matched {
            Some(m) => materialize(vm, subject, &m, indices),
            None => Ok(Value::Null),
        }
    }
}

/// Convert only an already-coerced Number. Guest object coercion remains
/// outside this helper. ToLength uses the exact 2^53-1 ceiling.
pub fn to_length(n: f64) -> u64 {
    if n.is_nan() || n <= 0.0 {
        0
    } else {
        n.floor().min(9_007_199_254_740_991.0) as u64
    }
}
/// Preserve first name order, with the participating duplicate capture
/// replacing the previous value. Ported from reference named_groups.rs.
fn named(m: &Match) -> Vec<(String, Option<usize>)> {
    let mut pairs: Vec<(String, Option<usize>)> = Vec::new();
    for (name, idx) in &m.names {
        let capture = m.groups.get(*idx).and_then(|v| v.as_ref()).map(|_| *idx);
        if let Some(p) = pairs.iter_mut().find(|p| p.0 == *name) {
            if capture.is_some() {
                p.1 = capture;
            }
        } else {
            pairs.push((name.clone(), capture));
        }
    }
    pairs
}
fn array(vm: &mut Interpreter, values: Vec<Value>) -> Result<Value, String> {
    let a = vm.vm_new_array(0)?;
    vm.vm_array_push_multi(a.clone(), values)?;
    Ok(a)
}
fn named_object(vm: &mut Interpreter, pairs: Vec<(String, Value)>) -> Result<Value, String> {
    if pairs.is_empty() {
        return Ok(Value::Undefined);
    }
    let shape = vm.heap.create_shape(
        "Object".into(),
        pairs.iter().map(|p| p.0.clone()).collect(),
        vec![Type::JxValue; pairs.len()],
        0,
        ElemKind::PackedObject,
    );
    let o = vm.heap.try_allocate(shape, pairs.len())?;
    let h = vm.heap.get_mut(o);
    h.fields = pairs.into_iter().map(|p| p.1).collect();
    set_proto_link(h, None);
    Ok(Value::Object(o))
}
fn put(vm: &mut Interpreter, o: &Value, key: &str, val: Value) -> Result<(), String> {
    // All callers create fresh unexposed dense arrays. CreateDataProperty
    // must not invoke inherited setters. Reuse the canonical named sidecar.
    let r = o.as_object().ok_or("InternalError: match array expected")?;
    let h = vm.heap.get(r);
    let shape = vm
        .heap
        .get_shape(h.shape_id)
        .ok_or("InternalError: match array shape missing")?;
    if shape.name != "Array"
        || !shape.field_names.is_empty()
        || vm.heap.array_named_property(r, key).is_some()
    {
        return Err("InternalError: nonfresh match property".into());
    }
    vm.heap.set_array_named_property(
        r,
        key.into(),
        jx_ir::runtime::object::PropertyDesc {
            value: Some(val),
            writable: Some(true),
            enumerable: Some(true),
            configurable: Some(true),
            ..Default::default()
        },
    );
    Ok(())
}
/// Must be called only AFTER required lastIndex Set succeeds and legacy
/// RegExp statics are recorded. Never materialize on the boolean-only path.
pub fn materialize(
    vm: &mut Interpreter,
    subject: &[u16],
    m: &Match,
    indices: bool,
) -> Result<Value, String> {
    let mut captures = Vec::with_capacity(m.groups.len());
    for g in &m.groups {
        captures.push(match *g {
            Some((a, b)) => Value::from_utf16_units(
                subject
                    .get(a..b)
                    .ok_or("InternalError: invalid matcher range")?
                    .to_vec(),
            ),
            None => Value::Undefined,
        });
    }
    let names = named(m);
    let groups = named_object(
        vm,
        names
            .iter()
            .map(|(n, i)| {
                (
                    n.clone(),
                    i.map(|i| captures[i].clone()).unwrap_or(Value::Undefined),
                )
            })
            .collect(),
    )?;
    let arr = array(vm, captures)?;
    put(vm, &arr, "index", Value::Number(m.start as f64))?;
    put(vm, &arr, "input", Value::from_utf16_units(subject.to_vec()))?;
    put(vm, &arr, "groups", groups)?;
    if indices {
        let mut pairs = Vec::new();
        for g in &m.groups {
            pairs.push(match *g {
                Some((a, b)) => array(vm, vec![Value::Number(a as f64), Value::Number(b as f64)])?,
                None => Value::Undefined,
            });
        }
        // MakeIndicesArray aliases the corresponding indexed pair.
        let groups = named_object(
            vm,
            names
                .iter()
                .map(|(n, i)| {
                    (
                        n.clone(),
                        i.map(|i| pairs[i].clone()).unwrap_or(Value::Undefined),
                    )
                })
                .collect(),
        )?;
        let ix = array(vm, pairs)?;
        put(vm, &ix, "groups", groups)?;
        put(vm, &arr, "indices", ix)?;
    }
    Ok(arr)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn units(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }
    fn get(vm: &mut Interpreter, v: &Value, k: &str) -> Value {
        vm.vm_get_prop(v.clone(), Value::String(k.into())).unwrap()
    }
    #[test]
    fn global_sticky_and_reset() {
        let mut scratch = ExecScratch::default();
        let s = units("ba");
        let g = Regex::compile("a", "g").unwrap();
        assert_eq!(
            plan(&g, &s, 0, &mut scratch).unwrap().last_index_write,
            Some(2)
        );
        assert_eq!(
            plan(&g, &s, 3, &mut scratch).unwrap().last_index_write,
            Some(0)
        );
        let y = Regex::compile("a", "y").unwrap();
        assert!(plan(&y, &s, 0, &mut scratch).unwrap().matched.is_none());
        assert_eq!(
            plan(&y, &s, 1, &mut scratch).unwrap().last_index_write,
            Some(2)
        );
        let n = Regex::compile("a", "").unwrap();
        let p = plan(&n, &s, 99, &mut scratch).unwrap();
        assert_eq!(p.matched.unwrap().start, 1);
        assert_eq!(p.last_index_write, None);
    }
    #[test]
    fn utf16_offsets_and_named_indices() {
        let mut vm = Interpreter::new();
        let s = units("😀ab");
        let rx = Regex::compile("(?<x>a)(b)?", "du").unwrap();
        let p = plan(&rx, &s, 0, &mut ExecScratch::default()).unwrap();
        let arr = materialize(&mut vm, &s, &p.matched.unwrap(), true).unwrap();
        assert_eq!(get(&mut vm, &arr, "index"), Value::Number(2.0));
        let groups = get(&mut vm, &arr, "groups");
        assert_eq!(get(&mut vm, &groups, "x"), Value::String("a".into()));
        assert_eq!(vm.vm_get_proto(groups).unwrap(), Value::Null);
        let ix = get(&mut vm, &arr, "indices");
        let group_ix = get(&mut vm, &ix, "groups");
        assert_eq!(get(&mut vm, &group_ix, "x"), get(&mut vm, &ix, "1"));
    }
    #[test]
    fn non_unicode_half_surrogate_and_undefined_group() {
        let mut vm = Interpreter::new();
        let s = units("😀");
        let rx = Regex::compile(".(a)?", "d").unwrap();
        let m = plan(&rx, &s, 0, &mut ExecScratch::default())
            .unwrap()
            .matched
            .unwrap();
        let a = materialize(&mut vm, &s, &m, true).unwrap();
        assert_eq!(get(&mut vm, &a, "0"), Value::Utf16String(vec![0xd83d]));
        assert_eq!(get(&mut vm, &a, "1"), Value::Undefined);
        assert_eq!(get(&mut vm, &a, "groups"), Value::Undefined);
        let ix = get(&mut vm, &a, "indices");
        assert_eq!(get(&mut vm, &ix, "groups"), Value::Undefined);
    }
    #[test]
    fn length_bounds_and_duplicate_names() {
        assert_eq!(to_length(f64::INFINITY), 9_007_199_254_740_991);
        assert_eq!(to_length(-1.0), 0);
        assert_eq!(to_length(f64::NAN), 0);
        assert_eq!(to_length(1.9), 1);
        let m = Match {
            start: 0,
            end: 1,
            groups: vec![Some((0, 1)), Some((0, 1)), None],
            names: vec![("x".into(), 1), ("x".into(), 2)],
        };
        assert_eq!(named(&m), vec![("x".into(), Some(1))]);
    }
    #[test]
    fn write_and_legacy_before_result() {
        let mut vm = Interpreter::new();
        let rx = Regex::compile("a", "g").unwrap();
        let s = units("a");
        let mut pending = PendingExec::new(plan(&rx, &s, 0, &mut ExecScratch::default()).unwrap());
        let count = vm.heap.object_count();
        assert_eq!(pending.request(), ExecRequest::SetLastIndex(1));
        assert!(pending.match_for_legacy().is_none());
        pending.acknowledge().unwrap();
        assert_eq!(pending.request(), ExecRequest::RecordLegacy);
        assert_eq!(pending.match_for_legacy().unwrap().end, 1);
        pending.acknowledge().unwrap();
        assert_eq!(pending.request(), ExecRequest::Complete);
        assert_eq!(
            pending.finish(&mut vm, &s, false, true).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(vm.heap.object_count(), count);
        let p = PendingExec::new(plan(&rx, &s, 0, &mut ExecScratch::default()).unwrap());
        assert!(p.finish(&mut vm, &s, false, false).is_err());
        assert_eq!(vm.heap.object_count(), count);
    }
    #[test]
    fn failure_reset_before_null() {
        let mut vm = Interpreter::new();
        let rx = Regex::compile("a", "g").unwrap();
        let s = units("b");
        let mut p = PendingExec::new(plan(&rx, &s, 3, &mut ExecScratch::default()).unwrap());
        assert_eq!(p.request(), ExecRequest::SetLastIndex(0));
        p.acknowledge().unwrap();
        assert_eq!(p.request(), ExecRequest::Complete);
        assert_eq!(p.finish(&mut vm, &s, false, false).unwrap(), Value::Null);
    }
    #[test]
    fn result_named_properties_are_own_data() {
        let mut vm = Interpreter::new();
        let rx = Regex::compile("a", "").unwrap();
        let s = units("a");
        let m = plan(&rx, &s, 0, &mut ExecScratch::default())
            .unwrap()
            .matched
            .unwrap();
        let arr = materialize(&mut vm, &s, &m, false).unwrap();
        let o = arr.as_object().unwrap();
        for k in ["groups", "index", "input"] {
            let d = vm.heap.array_named_property(o, k).unwrap();
            assert_eq!(
                (d.writable, d.enumerable, d.configurable),
                (Some(true), Some(true), Some(true))
            );
            assert!(!d.accessor());
        }
    }
}
