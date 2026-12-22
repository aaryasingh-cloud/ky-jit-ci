//! Guarded register execution for closed, numeric counted-loop regions.
//! The semantic interpreter remains the fallback. No user code runs during
//! guard preparation; all operations in a selected region are non-reentrant.
//! This permits lexical reads, literal shapes and native method resolution to
//! be hoisted without observable changes to accessors, proxies or closures.
use super::{
    BinOp, Expr, Interpreter, ObjectProperty, ObjectRef, Stmt, UnOp, UpdateOp, Value,
    ARRAY_ELEM_CAP,
};
use crate::ir::types::ElemKind;
use crate::vm::helpers::{proto_of, set_proto_link};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Slot {
    Num(f64),
    Bool(bool),
    Obj(ObjectRef),
    Undef,
    Null,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Num,
    Bool,
    Obj,
    Undef,
    Null,
}
impl Slot {
    fn kind(self) -> Kind {
        match self {
            Self::Num(_) => Kind::Num,
            Self::Bool(_) => Kind::Bool,
            Self::Obj(_) => Kind::Obj,
            Self::Undef => Kind::Undef,
            Self::Null => Kind::Null,
        }
    }
    pub(super) fn value(self) -> Value {
        match self {
            Self::Num(n) => Value::Number(n),
            Self::Bool(b) => Value::Bool(b),
            Self::Obj(o) => Value::Object(o),
            Self::Undef => Value::Undefined,
            Self::Null => Value::Null,
        }
    }
    fn num(self) -> f64 {
        match self {
            Self::Num(n) => n,
            _ => unreachable!("proved numeric register"),
        }
    }
    fn obj(self) -> ObjectRef {
        match self {
            Self::Obj(o) => o,
            _ => unreachable!("proved object register"),
        }
    }
    pub(super) fn truth(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::Num(n) => n != 0.0 && !n.is_nan(),
            Self::Obj(_) => true,
            _ => false,
        }
    }
    // The reference evaluator normalizes numeric literals on evaluation.
    // Runtime slots from other representations must not silently change
    // their equality or completion behavior in the optimized executor.
    pub(super) fn from_runtime_value(i: &Interpreter, v: &Value) -> Option<Slot> {
        if matches!(v, Value::Int(_) | Value::Float(_)) {
            return None;
        }
        Self::from_value(i, v)
    }
    pub(super) fn from_value(i: &Interpreter, v: &Value) -> Option<Slot> {
        Some(match v {
            Value::Number(n) => Slot::Num(*n),
            Value::Int(n) => Slot::Num(*n as f64),
            Value::Float(n) => Slot::Num(*n),
            Value::Bool(b) => Slot::Bool(*b),
            Value::Undefined => Slot::Undef,
            Value::Null => Slot::Null,
            Value::Object(o)
                if i.heap
                    .get_shape(i.heap.get(*o).shape_id)
                    .is_some_and(|s| matches!(s.name.as_str(), "Object" | "Array" | "WeakMap")) =>
            {
                Slot::Obj(*o)
            }
            _ => return None,
        })
    }
}
type Reg = usize;
#[derive(Clone, Copy)]
struct Ref {
    r: Reg,
    k: Kind,
    external: bool,
}
enum Op {
    Move(Reg, Reg),
    Bin(Reg, BinOp, Reg, Reg),
    Neg(Reg, Reg),
    Not(Reg, Reg),
    Literal(Reg, u32, Box<[Reg]>),
    WeakMapSet(Reg, ObjectRef, Reg, Reg),
    Push(Reg, ObjectRef, Reg),
    Branch(Reg, usize),
    Jump(usize),
}
struct Plan {
    regs: Vec<Slot>,
    code: Vec<Op>,
    names: HashMap<String, Ref>,
    pending: std::collections::HashSet<String>,
    pushes: HashMap<ObjectRef, usize>,
    induction: Reg,
    last: Reg,
}
impl Plan {
    fn new(i: &str, start: f64) -> Self {
        let mut p = Self {
            regs: vec![Slot::Num(start), Slot::Undef],
            code: vec![],
            names: HashMap::new(),
            pending: Default::default(),
            pushes: HashMap::new(),
            induction: 0,
            last: 1,
        };
        p.names.insert(
            i.into(),
            Ref {
                r: 0,
                k: Kind::Num,
                external: false,
            },
        );
        p
    }
    fn reg(&mut self, k: Kind) -> Ref {
        let r = self.regs.len();
        self.regs.push(Slot::Undef);
        Ref {
            r,
            k,
            external: false,
        }
    }
    fn constant(&mut self, v: Slot) -> Ref {
        let r = self.regs.len();
        self.regs.push(v);
        Ref {
            r,
            k: v.kind(),
            external: true,
        }
    }
    fn var(&mut self, i: &Interpreter, n: &str) -> Option<Ref> {
        if self.pending.contains(n)
            || matches!(n, "this" | "arguments" | "import")
            || n.starts_with('«')
        {
            return None;
        }
        if let Some(r) = self.names.get(n) {
            return Some(*r);
        }
        // Only declarative records; no global object accessors, module
        // bindings, implicit arguments materialization, or with lookups.
        let mut e = Some(i.current_env);
        while let Some(id) = e {
            if id == 0 {
                return None;
            }
            let env = &i.envs[id];
            if env.with_obj.is_some() {
                return None;
            }
            if let Some(v) = env.vars.get(n) {
                if !env.lexical.contains(n) {
                    return None;
                }
                let slot = Slot::from_runtime_value(i, v)?;
                let r = self.constant(slot);
                self.names.insert(n.into(), r);
                return Some(r);
            }
            e = env.parent
        }
        None
    }
    fn expr(&mut self, i: &mut Interpreter, e: &Expr) -> Option<Ref> {
        match e {
            Expr::Const(v) => {
                let s = Slot::from_value(i, v)?;
                Some(self.constant(s))
            }
            Expr::Var(n) => self.var(i, n),
            Expr::Unary { op, arg } => {
                let a = self.expr(i, arg)?;
                match op {
                    UnOp::Neg if a.k == Kind::Num => {
                        let dst = self.reg(Kind::Num);
                        self.code.push(Op::Neg(dst.r, a.r));
                        Some(dst)
                    }
                    UnOp::Plus if a.k == Kind::Num => Some(a),
                    UnOp::Not => {
                        let dst = self.reg(Kind::Bool);
                        self.code.push(Op::Not(dst.r, a.r));
                        Some(dst)
                    }
                    _ => None,
                }
            }
            Expr::Binary { op, left, right } => {
                let l = self.expr(i, left)?;
                let r = self.expr(i, right)?;
                if l.k != Kind::Num || r.k != Kind::Num {
                    return None;
                }
                let k = match op {
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Mod => Kind::Num,
                    BinOp::Eq
                    | BinOp::Ne
                    | BinOp::LooseEq
                    | BinOp::LooseNe
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge => Kind::Bool,
                    _ => return None,
                };
                let dst = self.reg(k);
                self.code.push(Op::Bin(dst.r, *op, l.r, r.r));
                Some(dst)
            }
            Expr::Object { properties } => {
                let mut names = Vec::with_capacity(properties.len());
                let mut args = Vec::with_capacity(properties.len());
                for p in properties {
                    let ObjectProperty::KeyValue {
                        key: Expr::Const(Value::String(k)),
                        value,
                        computed: false,
                        method: false,
                        ..
                    } = p
                    else {
                        return None;
                    };
                    if k == "__proto__"
                        || k.starts_with('«')
                        || k.starts_with("@@sym:")
                        || names.iter().any(|n: &String| n == k.as_str())
                    {
                        return None;
                    }
                    names.push(k.to_string());
                    args.push(self.expr(i, value)?.r);
                }
                let shape =
                    i.heap
                        .create_shape("Object".into(), names, vec![], 0, ElemKind::PackedObject);
                let dst = self.reg(Kind::Obj);
                self.code
                    .push(Op::Literal(dst.r, shape, args.into_boxed_slice()));
                Some(dst)
            }
            Expr::Call { callee, args } => {
                let Expr::GetProp { obj, key } = callee.as_ref() else {
                    return None;
                };
                let Expr::Var(n) = obj.as_ref() else {
                    return None;
                };
                let Expr::Const(Value::String(method)) = key.as_ref() else {
                    return None;
                };
                let recv = self.var(i, n)?;
                if !recv.external || recv.k != Kind::Obj {
                    return None;
                }
                let o = self.regs[recv.r].obj();
                match (method.as_str(), args.as_slice()) {
                    ("set", [key, value]) if i.counted_native_weak_method(o, "set") => {
                        let k = self.expr(i, key)?;
                        let v = self.expr(i, value)?;
                        if k.k != Kind::Obj {
                            return None;
                        }
                        let dst = self.reg(Kind::Obj);
                        self.code.push(Op::WeakMapSet(dst.r, o, k.r, v.r));
                        Some(dst)
                    }
                    ("push", [value]) if i.counted_native_push(o) => {
                        let v = self.expr(i, value)?;
                        *self.pushes.entry(o).or_default() += 1;
                        let dst = self.reg(Kind::Num);
                        self.code.push(Op::Push(dst.r, o, v.r));
                        Some(dst)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
    fn stmt(&mut self, i: &mut Interpreter, s: &Stmt, decl: bool, want: bool) -> Option<()> {
        match s {
            Stmt::LexicalHoist { name, .. } if decl => {
                // Reject shadows, duplicate declarations and TDZ reads.
                if self.names.contains_key(name) || !self.pending.insert(name.clone()) {
                    return None;
                }
                if want {
                    let u = self.constant(Slot::Undef);
                    self.code.push(Op::Move(self.last, u.r));
                }
            }
            Stmt::Let { name, init } if decl => {
                if !self.pending.contains(name) {
                    return None;
                }
                let r = self.expr(i, init)?;
                self.pending.remove(name);
                // The admitted body cannot reassign a binding or invoke
                // user code. A local declaration can name its initializer's
                // immutable register directly.
                self.names.insert(
                    name.clone(),
                    Ref {
                        external: false,
                        ..r
                    },
                );
                if want {
                    self.code.push(Op::Move(self.last, r.r));
                }
            }
            Stmt::Expr(e) => {
                let r = self.expr(i, e)?;
                if want {
                    self.code.push(Op::Move(self.last, r.r));
                }
            }
            Stmt::Seq(ss) => {
                if want && ss.is_empty() {
                    let u = self.constant(Slot::Undef);
                    self.code.push(Op::Move(self.last, u.r));
                }
                for (n, s) in ss.iter().enumerate() {
                    self.stmt(i, s, decl, want && n + 1 == ss.len())?;
                }
            }
            Stmt::Block(ss) if !decl => {
                if want && ss.is_empty() {
                    let u = self.constant(Slot::Undef);
                    self.code.push(Op::Move(self.last, u.r));
                }
                for (n, s) in ss.iter().enumerate() {
                    self.stmt(i, s, false, want && n + 1 == ss.len())?;
                }
            }
            Stmt::If { cond, then, else_ } => {
                let c = self.expr(i, cond)?;
                let b = self.code.len();
                self.code.push(Op::Branch(c.r, 0));
                self.stmt(i, then, false, want)?;
                let j = self.code.len();
                self.code.push(Op::Jump(0));
                self.code[b] = Op::Branch(c.r, self.code.len());
                if let Some(s) = else_ {
                    self.stmt(i, s, false, want)?;
                } else if want {
                    let u = self.constant(Slot::Undef);
                    self.code.push(Op::Move(self.last, u.r));
                }
                self.code[j] = Op::Jump(self.code.len());
            }
            _ => return None,
        }
        Some(())
    }
    fn run(&mut self, i: &mut Interpreter, mut n: f64, delta: f64, count: usize) -> Value {
        let proto = i.object_prototype();
        for _ in 0..count {
            self.regs[self.induction] = Slot::Num(n);
            let mut pc = 0;
            while let Some(op) = self.code.get(pc) {
                pc += 1;
                match op {
                    Op::Move(d, r) => self.regs[*d] = self.regs[*r],
                    Op::Neg(d, r) => self.regs[*d] = Slot::Num(-self.regs[*r].num()),
                    Op::Not(d, r) => self.regs[*d] = Slot::Bool(!self.regs[*r].truth()),
                    Op::Bin(d, op, l, r) => {
                        let a = self.regs[*l].num();
                        let b = self.regs[*r].num();
                        self.regs[*d] = match op {
                            BinOp::Add => Slot::Num(a + b),
                            BinOp::Sub => Slot::Num(a - b),
                            BinOp::Mul => Slot::Num(a * b),
                            BinOp::Mod => {
                                Slot::Num(if a.is_finite() && b.is_finite() && b != 0.0 {
                                    a % b
                                } else {
                                    f64::NAN
                                })
                            }
                            BinOp::Eq | BinOp::LooseEq => Slot::Bool(a == b),
                            BinOp::Ne | BinOp::LooseNe => Slot::Bool(a != b),
                            BinOp::Lt => Slot::Bool(a < b),
                            BinOp::Le => Slot::Bool(a <= b),
                            BinOp::Gt => Slot::Bool(a > b),
                            BinOp::Ge => Slot::Bool(a >= b),
                            _ => unreachable!(),
                        };
                    }
                    Op::Literal(d, shape, fields) => {
                        let values = fields.iter().map(|r| self.regs[*r].value()).collect();
                        let o = i.heap.allocate_fields(*shape, values);
                        set_proto_link(i.heap.get_mut(o), Some(proto));
                        self.regs[*d] = Slot::Obj(o);
                    }
                    Op::WeakMapSet(d, o, k, v) => {
                        i.weak_map_object_values
                            .insert((o.0, self.regs[*k].obj().0), self.regs[*v].value());
                        self.regs[*d] = Slot::Obj(*o);
                    }
                    Op::Push(d, o, v) => {
                        let fields = &mut i.heap.get_mut(*o).fields;
                        fields.push(self.regs[*v].value());
                        self.regs[*d] = Slot::Num(fields.len() as f64);
                    }
                    Op::Branch(c, to) => {
                        if !self.regs[*c].truth() {
                            pc = *to;
                        }
                    }
                    Op::Jump(to) => pc = *to,
                }
            }
            n += delta;
        }
        self.regs[self.induction] = Slot::Num(n);
        self.regs[self.last].value()
    }
}
impl Interpreter {
    pub(super) fn counted_native_weak_method(&self, o: ObjectRef, method: &str) -> bool {
        let Some(p) = self.builtin_protos.get("WeakMap").copied() else {
            return false;
        };
        let data = self.heap.get(o);
        let prot = self.heap.get(p);
        self.heap
            .get_shape(data.shape_id)
            .is_some_and(|s| s.name == "WeakMap" && s.field_names == ["«entries»"])
            && self.collection_slots(o).is_some()
            && proto_of(data) == Some(p)
            && self
                .heap
                .get_shape(prot.shape_id)
                .is_some_and(|s| {
                    s.name == "WeakMapPrototype"
                        && s.field_names.iter().position(|k| k == method).is_some_and(|i|
                            matches!(&prot.fields[i], Value::BuiltinMethod{receiver,method:m}
                                if matches!(receiver.as_ref(),Value::Null)
                                && m.strip_prefix("WeakMapProto.")==Some(method)))
                })
            && proto_of(prot) == self.object_proto
            && self.object_proto.is_some_and(|base| {
                self.heap
                    .get_shape(self.heap.get(base).shape_id)
                    .is_some_and(|s| {
                        s.name == "ObjectPrototype"
                            && !s.field_names.iter().any(|k| {
                                k == method
                                    || k.strip_prefix("«get»") == Some(method)
                                    || k.strip_prefix("«set»") == Some(method)
                            })
                    })
                    && proto_of(self.heap.get(base)).is_none()
                    && self.null_prototype_objects.contains(&base.0)
            })
            && !self.array_named.contains_key(&o.0)
            && !self.array_named.contains_key(&p.0)
            && self.deleted_builtins.is_empty()
    }
    fn counted_native_push(&self, o: ObjectRef) -> bool {
        let Some(p) = self.builtin_protos.get("Array").copied() else {
            return false;
        };
        let Some(base) = self.object_proto else {
            return false;
        };
        let data = self.heap.get(o);
        let clean_keys = |k: &str| {
            super::canonical_index(
                k.strip_prefix("«get»")
                    .or_else(|| k.strip_prefix("«set»"))
                    .unwrap_or(k),
            )
            .is_none()
        };
        self.heap.get_shape(data.shape_id).is_some_and(|s|s.name=="Array"&&s.flags&0x10!=0&&s.field_names.is_empty())
        && self.heap.get_shape(self.heap.get(p).shape_id).is_some_and(|s|s.name=="ArrayPrototype"&&s.field_names.is_empty())
        && proto_of(data)==Some(p)&&proto_of(self.heap.get(p))==Some(base)
        && self.heap.get(p).fields.is_empty()
        && self.array_named.get(&p.0).is_some_and(|m|
            matches!(m.get("push"),Some(Value::BuiltinMethod{receiver,method}) if method=="ArrayProto.push"&&matches!(receiver.as_ref(),Value::Null))
            && !m.contains_key("«get»push")&&!m.contains_key("«set»push")&&m.keys().all(|k|clean_keys(k)))
        && self.heap.get_shape(self.heap.get(base).shape_id).is_some_and(|s|s.name=="ObjectPrototype"&&s.field_names.iter().all(|k|clean_keys(k)))
        && proto_of(self.heap.get(base)).is_none()&&self.null_prototype_objects.contains(&base.0)
        && !self.non_extensible.contains(&o.0)&&!self.array_named.contains_key(&o.0)
        && !self.array_logical_lengths.contains_key(&o.0)&&!self.array_holes.contains_key(&o.0)
        && self.own_attrs(&Value::Object(o),"length").0
        && !self.property_attrs.keys().any(|(id,k)|*id==o.0&&super::canonical_index(k).is_some())
    }
    pub(super) fn try_counted_region(
        &mut self,
        cond: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
    ) -> Option<Value> {
        if self.ever_with
            || !self.module_imports.is_empty()
            || !self.module_namespaces.is_empty()
            || std::env::var_os("JX_DISABLE_COUNTED_REGION").is_some()
        {
            return None;
        }
        let Expr::Binary { op, left, right } = cond? else {
            return None;
        };
        let Expr::Var(name) = left.as_ref() else {
            return None;
        };
        let Expr::Update { op: inc, arg, .. } = update? else {
            return None;
        };
        if !matches!(arg.as_ref(),Expr::Var(n) if n==name) {
            return None;
        }
        let env = self.current_env;
        let e = &self.envs[env];
        if e.captured
            || !e.lexical.contains(name)
            || e.constants.contains(name)
            || !e.dispose.is_empty()
        {
            return None;
        }
        let Value::Number(start) = *e.vars.get(name)? else {
            return None;
        };
        let mut plan = Plan::new(name, start);
        let bound = match right.as_ref() {
            Expr::Const(v) => Slot::from_value(self, v)?,
            Expr::Var(n) => {
                let r = plan.var(self, n)?;
                if !r.external {
                    return None;
                }
                plan.regs[r.r]
            }
            _ => return None,
        };
        let Slot::Num(bound) = bound else { return None };
        if !start.is_finite()
            || !bound.is_finite()
            || start.fract() != 0.0
            || bound.fract() != 0.0
            || start.abs() > 1e12
            || bound.abs() > 1e12
        {
            return None;
        }
        let (delta, count) = match (inc, op) {
            (UpdateOp::Inc, BinOp::Lt) => (1.0, (bound - start).max(0.0)),
            (UpdateOp::Inc, BinOp::Le) => (1.0, (bound - start + 1.0).max(0.0)),
            (UpdateOp::Dec, BinOp::Gt) => (-1.0, (start - bound).max(0.0)),
            (UpdateOp::Dec, BinOp::Ge) => (-1.0, (start - bound + 1.0).max(0.0)),
            _ => return None,
        };
        // This tier is for repeated, finite regions. Cap allocation and plan
        // compilation effort; short or larger loops use the normal executor.
        if !(64.0..=250_000.0).contains(&count) {
            return None;
        }
        let count = count as usize;
        let Stmt::Block(stmts) = body else {
            return None;
        };
        for (n, s) in stmts.iter().enumerate() {
            plan.stmt(self, s, true, n + 1 == stmts.len())?;
        }
        if !plan.pending.is_empty() || plan.code.len() > 512 {
            return None;
        }
        for (o, pushes) in &plan.pushes {
            if self
                .heap
                .get(*o)
                .fields
                .len()
                .checked_add(count.checked_mul(*pushes)?)?
                > ARRAY_ELEM_CAP
            {
                return None;
            }
        }
        // Reserve a bounded worst-case number of new records once rather than
        // repeatedly growing the arena/table in the hot loop. An allocation
        // refusal is still a pre-execution fallback, not a partial replay.
        let objects = count.checked_mul(
            plan.code
                .iter()
                .filter(|op| matches!(op, Op::Literal(..)))
                .count(),
        )?;
        let entries = count.checked_mul(
            plan.code
                .iter()
                .filter(|op| matches!(op, Op::WeakMapSet(..)))
                .count(),
        )?;
        if objects > 1_000_000 || entries > 1_000_000 {
            return None;
        }
        self.heap.try_reserve_objects(objects).ok()?;
        self.weak_map_object_values.try_reserve(entries).ok()?;
        if std::env::var_os("JX_TRACE_LOOP_PLAN").is_some() {
            eprintln!(
                "jx: counted region: {} iterations, {} ops",
                count,
                plan.code.len()
            );
        }
        let last = plan.run(self, start, delta, count);
        *self.envs[env].vars.get_mut(name).unwrap() = Value::Number(start + delta * count as f64);
        Some(last)
    }
}
