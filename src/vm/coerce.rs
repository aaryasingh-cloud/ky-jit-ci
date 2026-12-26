//! Parked ES ToPrimitive for the arithmetic / comparison opcode families.
//!
//! The numeric opcodes (`add`, `sub`, `bit_and`, `to_number`, `eq`, …) run
//! ToPrimitive on their operands before the primitive algorithm applies. A
//! primitive-wrapper object (`new Number(5)`) is unwrapped inline — the VM
//! cannot carry own properties on those shapes, so its [[PrimitiveValue]] IS
//! its ToPrimitive result. An ordinary object needs a *re-entrant* guest call
//! (`@@toPrimitive` / `valueOf` / `toString`), which the opcode cannot run
//! synchronously: it parks the instruction and resumes through the same
//! Reflect-continuation machinery the relational operators already use
//! (`vm_relational_*` in `ops_async.rs`), so the observable order of the
//! callbacks, their abrupt completions and their GC visibility are identical.
//!
//! The plan itself is the shared, backend-independent one in
//! `runtime::coercion` (`primitive_lookup`): stage 0 is `@@toPrimitive`, then
//! the hint-ordered method pair. Nothing here guesses a conversion: a value
//! that is still an object after the last method is a TypeError, exactly as
//! OrdinaryToPrimitive specifies.

use crate::runtime::coercion::{self, PrimitiveHint};
use crate::runtime::value::Value;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::helpers::{BitOp, NumOp};
use crate::vm::interpreter::Interpreter;
use crate::vm::opcodes::Reg;
use crate::vm::ops_async::{BuiltinOutcome, ReflectContinuation};

/// Which opcode a parked coercion finishes. The operands are already
/// ToPrimitive'd when `finish` runs; only the primitive algorithm remains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoerceKind {
    /// `+` after ToPrimitive(hint "default") on both operands.
    Add,
    /// `-`, `*`, `/`, `%` after ToPrimitive(hint "number").
    Num(NumOp),
    /// `&`, `|`, `^`, `<<`, `>>`, `>>>` after ToPrimitive(hint "number").
    Bit(BitOp),
    /// `**` after ToPrimitive(hint "number").
    Pow,
    /// Unary `-` after ToPrimitive(hint "number").
    Neg,
    /// `~x` after ToPrimitive(hint "number").
    BitNot,
    /// `to_number` / `Number(x)` after ToPrimitive(hint "number"): the
    /// result is always a Number (a BigInt converts, node: `Number(1n) === 1`).
    ToNumber,
    /// `to_numeric` after ToPrimitive(hint "number"): a BigInt result is
    /// preserved, everything else becomes a Number.
    ToNumeric,
    /// `==` (`false`) / `!=` (`true`) after ToPrimitive(hint "default").
    LooseEq(bool),
}

/// Parked coercion state. Every value stays reachable from the frame's
/// `pending_reflect` list while a guest callback runs, so a moving GC
/// rebinds the operands rather than collecting them.
#[derive(Debug, Clone)]
pub(crate) struct CoerceState {
    pub kind: CoerceKind,
    pub dst: Reg,
    /// Left operand (already coerced once `side > 0`).
    pub a: Value,
    /// Right operand (already coerced once `side > 1`); `Undefined` for the
    /// unary kinds.
    pub b: Value,
    /// 0 = coerce `a` next, 1 = coerce `b` next, 2 = both done.
    pub side: u8,
    /// 0 = `@@toPrimitive`, 1 = first hint method, 2 = second hint method.
    pub stage: u8,
    pub hint: PrimitiveHint,
    /// When set, this is not an arithmetic/comparison coercion: once `a` is
    /// reduced to a primitive the parked op finishes by re-entering the named
    /// Intl builtin (`method`) on `receiver` with that primitive as its sole
    /// argument. This lets a synchronous native Intl method (e.g.
    /// `Intl.NumberFormat.prototype.format`) observe a guest `@@toPrimitive` /
    /// `valueOf` / `toString` on its argument through the exact same
    /// re-entrant, GC-safe, abrupt-completion-preserving machinery the
    /// arithmetic opcodes use — instead of refusing with "requires VM
    /// continuation".
    pub intl: Option<(Value, String, Vec<Value>)>,
}

impl CoerceState {
    pub(crate) fn visit_values(&self, mut f: impl FnMut(&Value)) {
        f(&self.a);
        f(&self.b);
        if let Some((recv, _, rest)) = &self.intl {
            f(recv);
            for v in rest { f(v); }
        }
    }
    pub(crate) fn visit_values_mut(&mut self, mut f: impl FnMut(&mut Value)) {
        f(&mut self.a);
        f(&mut self.b);
        if let Some((recv, _, rest)) = &mut self.intl {
            f(recv);
            for v in rest { f(v); }
        }
    }
}

/// True when `v` is the VM's BigInt box.
///
/// A BigInt is a *primitive* in ES (§6.1.6.2) that this VM carries as a heap
/// object with a `«digits»` slot. It therefore NEVER runs ToPrimitive: node
/// does not consult a patched `BigInt.prototype.valueOf` for `+1n`, it applies
/// ToNumber to the primitive directly. Every coercion below treats it as the
/// primitive it is; only `ToNumber` rejects it (ES §7.1.4: "If Type(argument)
/// is BigInt, throw a TypeError").
#[inline]
pub(crate) fn is_bigint_box(heap: &crate::runtime::value::Heap, v: &Value) -> bool {
    matches!(v, Value::Object(_)) && crate::vm::helpers::bigint_digits(heap, v).is_some()
}

/// True when `v` is an ORDINARY object: an `Object` that is neither a
/// primitive wrapper (unwrapped inline by `to_prim_wrapper`) nor a BigInt box
/// (a primitive, see [`is_bigint_box`]). This is the only shape whose
/// ToPrimitive is a *guest call*, i.e. the only one that must park.
pub(crate) fn needs_object_coercion(heap: &crate::runtime::value::Heap, v: &Value) -> bool {
    match v {
        Value::Object(_) => crate::vm::helpers::wrapper_prim(Some(heap), v).is_none()
            && !is_bigint_box(heap, v),
        _ => false,
    }
}

/// True when `v` must enter the coercion machinery: an ordinary object (its
/// ToPrimitive is a guest call), a BigInt box (unary `+` must reject it with
/// the spec's TypeError), or a **Symbol**.
///
/// A Symbol is a primitive, so it never runs ToPrimitive — but it is the one
/// primitive that makes the `+` algorithm THROW (ES §7.1.17 ToString and
/// §7.1.4 ToNumber both reject it, and `+` reaches one of them for every
/// operand pair that is not two numbers). The opcode lanes below answer that
/// by entering this machinery, whose `coerce_finish` has the exact messages
/// (see [`crate::vm::helpers::SYMBOL_TO_STRING_ERROR`] /
/// [`crate::vm::helpers::SYMBOL_TO_NUMBER_ERROR`]); answering `false` here
/// instead sent `sym + ""` and `"" + sym` into the heap-free
/// `helpers::concat_text` lane, which cannot throw and rendered the engine's
/// internal symbol id — `Symbol(1)`, `Symbol(18446744073709551613)` — as if it
/// were a guest-visible string. That is both a swallowed abrupt completion
/// and an internals leak, so a Symbol must park here.
pub(crate) fn needs_coercion(heap: &crate::runtime::value::Heap, v: &Value) -> bool {
    match v {
        Value::Object(_) => crate::vm::helpers::wrapper_prim(Some(heap), v).is_none(),
        Value::Symbol(_) => true,
        _ => false,
    }
}

/// The hint each opcode family uses for ToPrimitive (ES: the abstract
/// operators name it explicitly; `+` and `==` use "default").
pub(crate) fn hint_for(kind: CoerceKind) -> PrimitiveHint {
    match kind {
        CoerceKind::Add | CoerceKind::LooseEq(_) => PrimitiveHint::Default,
        CoerceKind::Num(_)
        | CoerceKind::Bit(_)
        | CoerceKind::Pow
        | CoerceKind::Neg
        | CoerceKind::BitNot
        | CoerceKind::ToNumber
        | CoerceKind::ToNumeric => PrimitiveHint::Number,
    }
}

/// Start the coercion of the operands of `kind`. Returns `Pushed` when a
/// guest callback frame is on the stack — the opcode must then leave its pc
/// untouched; `Direct(v)` when the op's result is ready.
pub(crate) fn coerce_start(
    interp: &mut Interpreter,
    module: &BytecodeModule,
    kind: CoerceKind,
    dst: Reg,
    a: Value,
    b: Value,
) -> Result<BuiltinOutcome, String> {
    let hint = hint_for(kind);
    // ES §7.2.15 IsLooselyEqual step 1: when Type(x) is Type(y) and both are
    // Objects the answer is IsStrictlyEqual — pure identity, no ToPrimitive.
    // Coercing both operands instead turns every pair of ordinary objects into
    // the same "[object Object]" string, so `new Object() == new Object()`,
    // `[] == []` and `new Date() == new Date()` all answered `true`.
    //
    // A BigInt box is an `Object` here but a BigInt PRIMITIVE in ES, so it is
    // excluded: `1n == 1n` must compare the values (true), not the two box
    // identities (false).
    if matches!(kind, CoerceKind::LooseEq(_))
        && matches!(a, Value::Object(_))
        && matches!(b, Value::Object(_))
        && !is_bigint_box(&interp.heap, &a)
        && !is_bigint_box(&interp.heap, &b)
    {
        let eq = crate::vm::helpers::abstract_eq(&a, &b);
        let v = Value::Bool(match kind {
            CoerceKind::LooseEq(negate) => eq != negate,
            _ => false,
        });
        return Ok(BuiltinOutcome::Direct(v));
    }
    let state = CoerceState { kind, dst, a, b, side: 0, stage: 0, hint, intl: None };
    coerce_next(interp, module, state)
}

/// Start a re-entrant ToPrimitive of a synchronous native Intl builtin's
/// argument, then re-enter that builtin with the resulting primitive. The
/// hint is the ECMA-402 conversion the builtin performs on its argument
/// (`"number"` for `Intl.NumberFormat`/`PluralRules`/`RelativeTimeFormat`,
/// `"string"` for `Intl.Collator`, …). When the argument is already a
/// primitive the builtin runs directly with no parking.
pub(crate) fn coerce_intl_start(
    interp: &mut Interpreter,
    module: &BytecodeModule,
    method: String,
    receiver: Value,
    arg: Value,
    rest: Vec<Value>,
    hint: PrimitiveHint,
) -> Result<BuiltinOutcome, String> {
    if !needs_coercion(&interp.heap, &arg) {
        let mut args=vec![arg];args.extend(rest);
        let result = interp.intl_builtin(&method, receiver, &args)?;
        return Ok(BuiltinOutcome::Direct(result));
    }
    let state = CoerceState {
        kind: CoerceKind::ToNumber,
        dst: 0,
        a: arg,
        b: Value::Undefined,
        side: 0,
        stage: 0,
        hint,
        intl: Some((receiver, method, rest)),
    };
    coerce_next(interp, module, state)
}

fn coerce_next(
    interp: &mut Interpreter,
    module: &BytecodeModule,
    mut state: CoerceState,
) -> Result<BuiltinOutcome, String> {
    loop {
        if state.side >= 2 {
            return coerce_finish(interp, state);
        }
        let operand = if state.side == 0 { state.a.clone() } else { state.b.clone() };
        // A BigInt box is the primitive the operator wants: it never runs
        // ToPrimitive (node does not call a patched
        // `BigInt.prototype.valueOf` for `+1n`), so it is accepted as-is —
        // EXCEPT for `ToNumber`, which rejects a BigInt per ES §7.1.4 with
        // this exact TypeError. That rejection is the whole reason a BigInt
        // box enters this path (unary `+` must throw a CATCHABLE TypeError,
        // never terminate the process).
        if is_bigint_box(&interp.heap, &operand) {
            if matches!(state.kind, CoerceKind::ToNumber) {
                return Err("TypeError: Cannot convert a BigInt value to a number".into());
            }
            state.side += 1;
            state.stage = 0;
            continue;
        }
        if !needs_object_coercion(&interp.heap, &operand) {
            state.side += 1;
            state.stage = 0;
            continue;
        }
        // OrdinaryToPrimitive: `@@toPrimitive` first (any hint name), then
        // the hint-ordered method pair.
        let Some(step) = coercion::primitive_lookup(state.hint, state.stage) else {
            return Err("TypeError: Cannot convert object to primitive value".into());
        };
        let key = coercion::primitive_lookup_key(step);
        let receiver = operand.clone();
        let found = match interp.vm_get_until_proxy(receiver.clone(), &key, receiver.clone())? {
            Ok(v) => v,
            Err(_) => {
                // The receiver's chain meets a Proxy: the `get` trap is a
                // guest call, so park the LOOKUP (not the method call) and
                // resume the chain with whatever the trap returns.
                let cont = ReflectContinuation::CoerceGet(state);
                return interp.reflect_suboperation(module, cont, "Reflect.get", vec![receiver, key]);
            }
        };
        match found {
            crate::vm::ops_classes::PropOutcome::Value(f) => {
                return coerce_call(interp, module, state, f, receiver);
            }
            crate::vm::ops_classes::PropOutcome::Getter(f, recv) => {
                return coerce_call(interp, module, state, f, recv);
            }
        }
    }
}

/// Call one ToPrimitive method, parking `state` for its return.
fn coerce_call(
    interp: &mut Interpreter,
    module: &BytecodeModule,
    state: CoerceState,
    f: Value,
    recv: Value,
) -> Result<BuiltinOutcome, String> {
    let callable = matches!(f, Value::Closure { .. } | Value::BuiltinMethod { .. })
        || matches!(f, Value::Object(o) if crate::vm::helpers::is_closure(&interp.heap, o));
    if !callable {
        // A non-callable `@@toPrimitive` is a TypeError; a non-callable
        // `valueOf`/`toString` just falls through to the next stage.
        if state.stage == 0 && !matches!(f, Value::Undefined | Value::Null) {
            return Err("TypeError: @@toPrimitive is not callable".into());
        }
        let mut state = state;
        state.stage += 1;
        return coerce_next(interp, module, state);
    }
    let argv = if state.stage == 0 {
        vec![Value::String(
            coercion::primitive_hint_name(state.hint).to_string().into(),
        )]
    } else {
        Vec::new()
    };
    let cont = ReflectContinuation::Coerce(state);
    interp.reflect_callback(module, cont, f, recv, argv)
}

/// A parked ToPrimitive property LOOKUP returned: the receiver's chain met a
/// Proxy and its `get` trap has now answered, so `v` is the METHOD the chain
/// found (or `undefined` when the target carries none) — call it, or advance
/// the stage when it is not callable. Treating it as a ToPrimitive RESULT
/// (what `coerce_accept` does) accepted the raw trap value as the coerced
/// operand, so `"" + new Proxy({}, {})` answered `"undefined"`.
pub(crate) fn coerce_get_accept(
    interp: &mut Interpreter,
    module: &BytecodeModule,
    state: CoerceState,
    v: Value,
) -> Result<BuiltinOutcome, String> {
    let receiver = if state.side == 0 {
        state.a.clone()
    } else {
        state.b.clone()
    };
    let callable = matches!(v, Value::Closure { .. } | Value::BuiltinMethod { .. })
        || matches!(v, Value::Object(o) if crate::vm::helpers::is_closure(&interp.heap, o));
    if callable {
        return coerce_call(interp, module, state, v, receiver);
    }
    // A non-callable `@@toPrimitive` is a TypeError; a non-callable
    // `valueOf`/`toString` just falls through to the next stage.
    if state.stage == 0 && !matches!(v, Value::Undefined | Value::Null) {
        return Err("TypeError: @@toPrimitive is not callable".into());
    }
    let mut state = state;
    state.stage += 1;
    coerce_next(interp, module, state)
}

/// A ToPrimitive method returned. A primitive completes that operand; an
/// object advances the chain (or is a TypeError once exhausted).
pub(crate) fn coerce_accept(
    interp: &mut Interpreter,
    module: &BytecodeModule,
    mut state: CoerceState,
    v: Value,
) -> Result<BuiltinOutcome, String> {
    // OrdinaryToPrimitive accepts a method result only when it is NOT an
    // Object (ES step 3), so a primitive *wrapper* (`Object(12345)`) must
    // advance the chain to the next method exactly like a plain `{}` does —
    // `needs_coercion` deliberately answers `false` for wrappers (they are
    // unwrapped inline by `to_prim_wrapper`), which is the wrong test here.
    // A BigInt box is a heap object in this VM but a primitive in ES, so it
    // stays an acceptable result.
    let still_object = matches!(v, Value::Object(_))
        && crate::vm::helpers::bigint_digits(&interp.heap, &v).is_none();
    if still_object {
        if state.stage == 0 {
            // ES §7.1.1 step 2.b: `@@toPrimitive` answered an Object. node
            // v22.24.0's text is V8's `cannot_convert_to_primitive`
            // ("Cannot convert object to primitive value"), measured for
            // `-{[Symbol.toPrimitive]:()=>({})}`, `+[Symbol.toPrimitive]` and
            // `'' + {[Symbol.toPrimitive]:()=>({})}`; the error KIND stays
            // TypeError, so only the text changes. (The same text is produced
            // by ops_arrays.rs / ops_iterator_helpers.rs, which this lane does
            // not own — see the lane STATUS for that follow-up.)
            return Err("TypeError: Cannot convert object to primitive value".into());
        }
        state.stage += 1;
        return coerce_next(interp, module, state);
    }
    if state.side == 0 {
        state.a = v;
    } else {
        state.b = v;
    }
    state.side += 1;
    state.stage = 0;
    coerce_next(interp, module, state)
}

/// Both operands are primitives: run the op's own algorithm.
fn coerce_finish(
    interp: &mut Interpreter,
    state: CoerceState,
) -> Result<BuiltinOutcome, String> {
    use crate::runtime::bigint::Binary;
    use crate::vm::helpers::{add, bit_binop, num_binop, pow};
    let CoerceState { kind, a, b, intl, .. } = state;
    // Intl re-entry: `a` is now the ToPrimitive result of the builtin's
    // argument. Re-enter the synchronous native Intl method with it; that
    // method's own `intl_to_primitive` sees a primitive and returns it
    // unchanged (no guest code), then applies the ECMA-402 conversion.
    if let Some((receiver, method, rest)) = intl {
        let mut args=vec![a];args.extend(rest);
        let result = interp.intl_builtin(&method, receiver, &args)?;
        return Ok(BuiltinOutcome::Direct(result));
    }
    let v = match kind {
        CoerceKind::Add => {
            // ES §13.15.3 step 7-8: once both operands are primitives and
            // either is a String, the result is `ToString(l) + ToString(r)` —
            // and ToString(Symbol) throws (only `String(sym)` and
            // `sym.toString()` are allowed to spell a symbol). The other
            // branch is numeric addition, whose ToNumber(Symbol) throws with
            // the number message. Rendering the symbol instead (`Symbol(3)`)
            // reported engine identity AND swallowed an abrupt completion.
            let concat = matches!(a, Value::String(_) | Value::Utf16String(_))
                || matches!(b, Value::String(_) | Value::Utf16String(_));
            if matches!(a, Value::Symbol(_)) || matches!(b, Value::Symbol(_)) {
                return Err(if concat {
                    crate::vm::helpers::SYMBOL_TO_STRING_ERROR.into()
                } else {
                    crate::vm::helpers::SYMBOL_TO_NUMBER_ERROR.into()
                });
            }
            // `+`: string concat when either coerced operand is a string
            // (node: `1n + "a" === "1a"`), else numeric addition, with the
            // exact BigInt path when both sides are BigInt.
            if matches!(a, Value::Utf16String(_)) || matches!(b, Value::Utf16String(_)) {
                // A Utf16String may hold lone surrogates, which are legal
                // UTF-16 code units. Concatenate the raw units rather than
                // round-tripping through lossy UTF-8 (which would replace
                // each lone surrogate with U+FFFD).
                let mut units = a.string_units()
                    .unwrap_or_else(|| interp.render_val(&a).encode_utf16().collect());
                units.extend(b.string_units()
                    .unwrap_or_else(|| interp.render_val(&b).encode_utf16().collect()));
                Value::from_utf16_units(units)
            } else if matches!(a, Value::String(_)) || matches!(b, Value::String(_)) {
                Value::String(format!(
                    "{}{}",
                    interp.render_val(&a),
                    interp.render_val(&b)
                ).into())
            } else if let Some(v) = interp.vm_bigint_bin(Binary::Add, &a, &b)? {
                v
            } else {
                add(a, b)?
            }
        }
        CoerceKind::Num(op) => {
            if let Some(v) = interp.vm_bigint_bin(num_bigint_op(op), &a, &b)? {
                v
            } else {
                num_binop(op, a, b)?
            }
        }
        CoerceKind::Bit(op) => {
            if let Some(v) = interp.vm_bigint_bin(bit_bigint_op(op), &a, &b)? {
                v
            } else {
                bit_binop(op, a, b)?
            }
        }
        CoerceKind::Pow => {
            if let Some(v) = interp.vm_bigint_bin(Binary::Pow, &a, &b)? {
                v
            } else {
                pow(a, b)?
            }
        }
        CoerceKind::Neg => {
            if let Some(n) = crate::vm::helpers::bigint_value(&interp.heap, &a) {
                interp.vm_make_bigint((-n).to_string())
            } else {
                crate::vm::helpers::neg(a)?
            }
        }
        CoerceKind::BitNot => {
            // `~x` is ToInt32(ToNumber(x)) complemented, or the exact BigInt
            // complement when the operand is a BigInt.
            if let Some(n) = crate::vm::helpers::bigint_value(&interp.heap, &a) {
                interp.vm_make_bigint((!n).to_string())
            } else {
                Value::Int(!crate::vm::helpers::to_int32(&a)?)
            }
        }
        CoerceKind::ToNumber => {
            // `ToNumber` (unary `+`, and the `++`/`--` lowering's numeric
            // step) REJECTS a BigInt: ES §7.1.4 step 2, node v22's
            // "TypeError: Cannot convert a BigInt value to a number".
            // The `Number(x)` builtin is a different algorithm (ES §21.1.1.1
            // applies ToNumeric and CONVERTS: `Number(1n) === 1`); it never
            // reaches this kind (see `ops_async::call_builtin`'s "Number"
            // arm), so nothing here may convert a BigInt to a Number.
            if crate::vm::helpers::bigint_digits(&interp.heap, &a).is_some() {
                return Err("TypeError: Cannot convert a BigInt value to a number".into());
            }
            Value::Float(crate::vm::helpers::as_f64(&a)?)
        }
        CoerceKind::ToNumeric => {
            // ToNumeric keeps a BigInt as-is and numbers everything else.
            if crate::vm::helpers::bigint_digits(&interp.heap, &a).is_some() {
                a
            } else {
                Value::Float(crate::vm::helpers::as_f64(&a)?)
            }
        }
        CoerceKind::LooseEq(negate) => {
            // The shared primitive comparison handles BigInt operands and
            // the number/string cross cases exactly as the fast path does.
            let op = if negate {
                crate::vm::helpers::CmpOp::Ne
            } else {
                crate::vm::helpers::CmpOp::Eq
            };
            Value::Bool(interp.vm_compare_primitive_values(op, &a, &b)?)
        }
    };
    Ok(BuiltinOutcome::Direct(v))
}

fn num_bigint_op(op: NumOp) -> crate::runtime::bigint::Binary {
    use crate::runtime::bigint::Binary;
    match op {
        NumOp::Add => Binary::Add,
        NumOp::Sub => Binary::Sub,
        NumOp::Mul => Binary::Mul,
        NumOp::Div => Binary::Div,
        NumOp::Mod => Binary::Rem,
    }
}

fn bit_bigint_op(op: BitOp) -> crate::runtime::bigint::Binary {
    use crate::runtime::bigint::Binary;
    match op {
        BitOp::And => Binary::And,
        BitOp::Or => Binary::Or,
        BitOp::Xor => Binary::Xor,
        BitOp::Shl => Binary::Shl,
        BitOp::Shr => Binary::Shr,
        BitOp::UShr => Binary::UShr,
    }
}