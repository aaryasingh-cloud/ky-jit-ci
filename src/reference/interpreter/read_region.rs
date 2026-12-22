//! Transactional read regions for ordinary array iteration. All reads are
//! own-data/native-slot reads; numeric declarative writes are staged in
//! registers. A failed guard or abrupt statement abandons the iteration
//! before any guest-visible effect, then the ordinary executor runs it once.
use super::counted_loop::Slot;
use super::iterator_protocols::IteratorRecord;
use super::{BinOp, Expr, Interpreter, ObjectRef, Stmt, UnOp, Value};
use std::collections::{HashMap, HashSet};

type Reg = usize;
enum Op {
    Copy(Reg, Reg),
    Own(Reg, Reg, String),
    WeakGet(Reg, ObjectRef, Reg),
    Binary(Reg, BinOp, Reg, Reg),
    Neg(Reg, Reg),
    Not(Reg, Reg),
    Branch(Reg, usize),
    Jump(usize),
    Bail,
}
pub(super) struct ReadRegion {
    regs: Vec<Slot>,
    code: Vec<Op>,
    names: HashMap<String, Reg>,
    external: HashMap<Reg, (usize, String)>,
    writes: HashSet<Reg>,
    pending: HashSet<String>,
    last: Reg,
}
impl ReadRegion {
    fn new(name: &str) -> Self {
        let mut r = Self {
            regs: vec![Slot::Undef, Slot::Undef],
            code: vec![],
            names: HashMap::new(),
            external: HashMap::new(),
            writes: HashSet::new(),
            pending: HashSet::new(),
            last: 1,
        };
        r.names.insert(name.into(), 0);
        r
    }
    fn reg(&mut self, v: Slot) -> Reg {
        let r = self.regs.len();
        self.regs.push(v);
        r
    }
    fn var(&mut self, i: &Interpreter, name: &str) -> Option<Reg> {
        if self.pending.contains(name)
            || matches!(name, "arguments" | "this" | "import")
            || name.starts_with('«')
        {
            return None;
        }
        if let Some(r) = self.names.get(name) {
            return Some(*r);
        }
        let mut scope = Some(i.current_env);
        while let Some(id) = scope {
            if id == 0 {
                return None;
            }
            let e = &i.envs[id];
            if e.with_obj.is_some() {
                return None;
            }
            if let Some(v) = e.vars.get(name) {
                if !e.lexical.contains(name) {
                    return None;
                }
                let r = self.reg(Slot::from_runtime_value(i, v)?);
                self.names.insert(name.into(), r);
                self.external.insert(r, (id, name.into()));
                return Some(r);
            }
            scope = e.parent;
        }
        None
    }
    fn expr(&mut self, i: &Interpreter, e: &Expr) -> Option<Reg> {
        match e {
            Expr::Const(v) => Some(self.reg(Slot::from_value(i, v)?)),
            Expr::Var(n) => self.var(i, n),
            Expr::GetProp { obj, key } => {
                let Expr::Const(Value::String(k)) = key.as_ref() else {
                    return None;
                };
                if k.starts_with('«') || k.starts_with("@@sym:") {
                    return None;
                }
                let o = self.expr(i, obj)?;
                let dst = self.reg(Slot::Undef);
                self.code.push(Op::Own(dst, o, k.to_string()));
                Some(dst)
            }
            Expr::Call { callee, args } => {
                let Expr::GetProp { obj, key } = callee.as_ref() else {
                    return None;
                };
                let Expr::Var(n) = obj.as_ref() else {
                    return None;
                };
                if !matches!(key.as_ref(),Expr::Const(Value::String(k)) if k=="get")
                    || args.len() != 1
                {
                    return None;
                }
                let recv = self.var(i, n)?;
                if !self.external.contains_key(&recv) || self.writes.contains(&recv) {
                    return None;
                }
                let Slot::Obj(map) = self.regs[recv] else {
                    return None;
                };
                if !i.counted_native_weak_method(map, "get") {
                    return None;
                }
                let k = self.expr(i, &args[0])?;
                let dst = self.reg(Slot::Undef);
                self.code.push(Op::WeakGet(dst, map, k));
                Some(dst)
            }
            Expr::Binary { op, left, right } => {
                let l = self.expr(i, left)?;
                if matches!(op, BinOp::And | BinOp::Or) {
                    let dst = self.reg(Slot::Undef);
                    self.code.push(Op::Copy(dst, l));
                    let c = if *op == BinOp::Or {
                        let n = self.reg(Slot::Undef);
                        self.code.push(Op::Not(n, l));
                        n
                    } else {
                        l
                    };
                    let branch = self.code.len();
                    self.code.push(Op::Branch(c, 0));
                    let r = self.expr(i, right)?;
                    self.code.push(Op::Copy(dst, r));
                    self.code[branch] = Op::Branch(c, self.code.len());
                    return Some(dst);
                }
                if !matches!(
                    op,
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::Mod
                        | BinOp::Eq
                        | BinOp::Ne
                        | BinOp::Lt
                        | BinOp::Le
                        | BinOp::Gt
                        | BinOp::Ge
                ) {
                    return None;
                }
                let r = self.expr(i, right)?;
                let dst = self.reg(Slot::Undef);
                self.code.push(Op::Binary(dst, *op, l, r));
                Some(dst)
            }
            Expr::Unary { op, arg } => {
                let a = self.expr(i, arg)?;
                let dst = self.reg(Slot::Undef);
                match op {
                    UnOp::Neg => self.code.push(Op::Neg(dst, a)),
                    UnOp::Not => self.code.push(Op::Not(dst, a)),
                    _ => return None,
                };
                Some(dst)
            }
            _ => None,
        }
    }
    fn assignment(&mut self, i: &Interpreter, e: &Expr) -> Option<Reg> {
        let Expr::Assign {
            target,
            op: Some(op),
            value,
        } = e
        else {
            return None;
        };
        let Expr::Var(name) = target.as_ref() else {
            return None;
        };
        if !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Mod) {
            return None;
        }
        let dst = self.var(i, name)?;
        let (env, n) = self.external.get(&dst)?;
        let e = &i.envs[*env];
        if !matches!(self.regs[dst], Slot::Num(_))
            || e.constants.contains(n)
            || e.name_binding.as_deref() == Some(n)
        {
            return None;
        }
        // RHS is read-only; keep the original numeric value in a register.
        let old = self.reg(Slot::Undef);
        self.code.push(Op::Copy(old, dst));
        let rhs = self.expr(i, value)?;
        self.code.push(Op::Binary(dst, *op, old, rhs));
        self.writes.insert(dst);
        let result = self.reg(Slot::Undef);
        self.code.push(Op::Copy(result, dst));
        Some(result)
    }
    fn stmt(&mut self, i: &Interpreter, s: &Stmt, decl: bool) -> Option<()> {
        match s {
            Stmt::LexicalHoist { name, .. } if decl => {
                if self.names.contains_key(name) || !self.pending.insert(name.clone()) {
                    return None;
                }
                let u = self.reg(Slot::Undef);
                self.code.push(Op::Copy(self.last, u));
            }
            Stmt::Let { name, init } if decl => {
                if !self.pending.contains(name) {
                    return None;
                }
                let r = self.expr(i, init)?;
                self.pending.remove(name);
                let dst = self.reg(Slot::Undef);
                self.code.push(Op::Copy(dst, r));
                self.names.insert(name.clone(), dst);
                self.code.push(Op::Copy(self.last, dst));
            }
            Stmt::Expr(e) => {
                let r = if matches!(e, Expr::Assign { .. }) {
                    self.assignment(i, e)?
                } else {
                    self.expr(i, e)?
                };
                self.code.push(Op::Copy(self.last, r));
            }
            Stmt::Seq(ss) => {
                let u = self.reg(Slot::Undef);
                self.code.push(Op::Copy(self.last, u));
                for s in ss {
                    self.stmt(i, s, decl)?;
                }
            }
            Stmt::Block(ss) if !decl => {
                let u = self.reg(Slot::Undef);
                self.code.push(Op::Copy(self.last, u));
                for s in ss {
                    self.stmt(i, s, false)?;
                }
            }
            Stmt::If { cond, then, else_ } => {
                let c = self.expr(i, cond)?;
                let b = self.code.len();
                self.code.push(Op::Branch(c, 0));
                self.stmt(i, then, false)?;
                let j = self.code.len();
                self.code.push(Op::Jump(0));
                self.code[b] = Op::Branch(c, self.code.len());
                if let Some(e) = else_ {
                    self.stmt(i, e, false)?;
                } else {
                    let u = self.reg(Slot::Undef);
                    self.code.push(Op::Copy(self.last, u));
                }
                self.code[j] = Op::Jump(self.code.len());
            }
            // Re-execute this iteration through the generic path, which
            // evaluates the throw/return and performs IteratorClose.
            Stmt::Throw(_) | Stmt::Return(_) | Stmt::Break(_) | Stmt::Continue(_) => {
                self.code.push(Op::Bail)
            }
            _ => return None,
        }
        Some(())
    }
    pub(super) fn run_one(&mut self, i: &mut Interpreter, item: &Value) -> Option<Value> {
        self.regs[0] = Slot::from_runtime_value(i, item)?;
        self.regs[self.last] = Slot::Undef;
        let mut pc = 0;
        while let Some(op) = self.code.get(pc) {
            pc += 1;
            match op {
                Op::Copy(d, r) => self.regs[*d] = self.regs[*r],
                Op::Own(d, r, k) => {
                    let Slot::Obj(o) = self.regs[*r] else {
                        return None;
                    };
                    if o == i.global_obj || i.arguments_maps.contains_key(&o.0) {
                        return None;
                    }
                    let data = i.heap.get(o);
                    let shape = i.heap.get_shape(data.shape_id)?;
                    if shape.name != "Object" || shape.flags & 0x10 != 0 {
                        return None;
                    }
                    let idx = shape.field_names.iter().position(|n| n == k)?;
                    self.regs[*d] = Slot::from_runtime_value(i, data.fields.get(idx)?)?;
                }
                Op::WeakGet(d, map, k) => {
                    let Slot::Obj(key) = self.regs[*k] else {
                        return None;
                    };
                    self.regs[*d] = match i.weak_map_object_values.get(&(map.0, key.0)) {
                        Some(v) => Slot::from_runtime_value(i, v)?,
                        None => Slot::Undef,
                    };
                }
                Op::Neg(d, r) => {
                    let Slot::Num(n) = self.regs[*r] else {
                        return None;
                    };
                    self.regs[*d] = Slot::Num(-n);
                }
                Op::Not(d, r) => self.regs[*d] = Slot::Bool(!self.regs[*r].truth()),
                Op::Binary(d, op, l, r) => {
                    let a = self.regs[*l];
                    let b = self.regs[*r];
                    self.regs[*d] = if matches!(op, BinOp::Eq | BinOp::Ne) {
                        Slot::Bool((a == b) == (*op == BinOp::Eq))
                    } else {
                        let (Slot::Num(a), Slot::Num(b)) = (a, b) else {
                            return None;
                        };
                        match op {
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
                            BinOp::Lt => Slot::Bool(a < b),
                            BinOp::Le => Slot::Bool(a <= b),
                            BinOp::Gt => Slot::Bool(a > b),
                            BinOp::Ge => Slot::Bool(a >= b),
                            _ => return None,
                        }
                    };
                }
                Op::Branch(c, to) => {
                    if !self.regs[*c].truth() {
                        pc = *to;
                    }
                }
                Op::Jump(to) => pc = *to,
                Op::Bail => return None,
            }
        }
        // Every write is to an existing mutable declarative Number slot.
        // No read, method lookup, or iterator step in an admitted iteration
        // can invoke guest code. Thus all writes may be committed together.
        for r in &self.writes {
            let (env, name) = &self.external[r];
            *i.envs[*env]
                .vars
                .get_mut(name)
                .expect("proved lexical binding") = self.regs[*r].value();
        }
        Some(self.regs[self.last].value())
    }
}
impl Interpreter {
    pub(super) fn prepare_read_region(
        &self,
        r: &IteratorRecord,
        name: &str,
        body: &Stmt,
    ) -> Option<ReadRegion> {
        if self.ever_with
            || !self.module_imports.is_empty()
            || !self.module_namespaces.is_empty()
            || std::env::var_os("JX_DISABLE_COUNTED_REGION").is_some()
        {
            return None;
        }
        let (Value::Object(iter), Value::BuiltinMethod { method, .. }) = (&r.iter, &r.next) else {
            return None;
        };
        let iter = self.heap.get(*iter);
        if method != "LiveArrayIterator.next"
            || !self
                .heap
                .get_shape(iter.shape_id)
                .is_some_and(|s| s.name == "LiveArrayIterator")
        {
            return None;
        }
        let Value::Object(array) = iter.fields.first()? else {
            return None;
        };
        if !matches!(iter.fields.get(2),Some(Value::String(s)) if s=="values") {
            return None;
        }
        let data = self.heap.get(*array);
        if !self
            .heap
            .get_shape(data.shape_id)
            .is_some_and(|s| s.name == "Array" && s.flags & 0x10 != 0)
            || self.array_named.contains_key(&array.0)
            || self.arguments_maps.contains_key(&array.0)
            || self.array_holes.contains_key(&array.0)
            || self.array_logical_length(*array) != data.fields.len()
            || data.fields.len() < 64
        {
            return None;
        }
        let Stmt::Block(stmts) = body else {
            return None;
        };
        let mut p = ReadRegion::new(name);
        for s in stmts {
            p.stmt(self, s, true)?;
        }
        if !p.pending.is_empty()
            || p.code.len() > 512
            || !p
                .code
                .iter()
                .any(|o| matches!(o, Op::Own(..) | Op::WeakGet(..)))
        {
            return None;
        }
        if std::env::var_os("JX_TRACE_LOOP_PLAN").is_some() {
            eprintln!(
                "jx: guarded read region: {} elements, {} ops",
                data.fields.len(),
                p.code.len()
            );
        }
        Some(p)
    }
}
