//! BigInt operator hot path.
//!
//! A BigInt primitive is a heap box whose single `«digits»` field holds the
//! canonical decimal text (`vm::helpers::bigint_digits` is the recogniser).
//! Every operator used to decode BOTH operands into `num_bigint`, compute, and
//! render the result back to decimal — and `create_shape` then rebuilt and
//! re-interned the box descriptor, three allocations plus a hash of that
//! descriptor per result.
//!
//! The generic pipeline stays here verbatim as the correctness floor. These
//! paths skip it only when the exact-`i64` answer is provable (the digits fit
//! and the operation cannot overflow), and they hand out the already-interned
//! box shape while it still names the expected descriptor.

use crate::runtime::bigint::Binary;
use crate::runtime::value::Value;
use crate::vm::helpers::{bigint_digits, CmpOp};
use crate::vm::interpreter::Interpreter;

/// Exact `i64` value of a canonical decimal digit string.
///
/// The box text is always `num_bigint`'s decimal rendering, so only that
/// canonical form is accepted (an optional `-`, then no sign, no leading zero).
/// Anything else — an exotic or hand-built box — declines the fast path and
/// takes the generic pipeline.
#[inline]
fn parse_small(digits: &str) -> Option<i64> {
    let (negative, body) = match digits.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, digits),
    };
    if body.is_empty() || body.len() > 19 {
        return None;
    }
    let bytes = body.as_bytes();
    if bytes.len() > 1 && bytes[0] == b'0' {
        return None;
    }
    let mut acc: i64 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as i64)?;
    }
    if negative {
        acc.checked_neg()
    } else {
        Some(acc)
    }
}

/// Interned `BigInt`/`«digits»` shape id for the primitive box.
///
/// Cached on the interpreter (the house pattern the promise and iterator-result
/// builders use) and re-verified against the descriptor on every use: a cached
/// id that a shape reclamation pass retired, or that another heap uses for a
/// different descriptor, is simply rebuilt. A stale cache can therefore only
/// cost a rebuild — never a wrong slot layout.
fn box_shape(vm: &mut Interpreter) -> u32 {
    if let Some(id) = vm.bigint_shape_id {
        if let Some(s) = vm.heap.get_shape(id) {
            if s.name == "BigInt"
                && s.field_names.len() == 1
                && s.field_names[0] == "«digits»"
                && s.field_types.is_empty()
                && s.flags == 0
                && s.elem_kind == crate::ir::types::ElemKind::PackedObject
            {
                return id;
            }
        }
    }
    let id = vm.heap.create_shape(
        "BigInt".into(),
        vec!["«digits»".into()],
        vec![],
        0,
        crate::ir::types::ElemKind::PackedObject,
    );
    vm.bigint_shape_id = Some(id);
    id
}

/// Build the VM's BigInt primitive box around already-rendered digits.
pub(crate) fn make_bigint(vm: &mut Interpreter, digits: String) -> Value {
    let shape = box_shape(vm);
    let o = vm.heap.allocate(shape, 1);
    vm.heap.get_mut(o).fields[0] = Value::String(digits.into());
    Value::Object(o)
}

/// `Binary` on an exact `i64` pair.
///
/// `None` means "the generic pipeline must answer": division by zero, a result
/// outside `i64`, `**` and `>>>` — every case whose semantics, size ceiling or
/// error text belongs to `runtime::bigint::binary`.
fn small_binop(op: Binary, a: i64, b: i64) -> Option<i64> {
    match op {
        Binary::Add => a.checked_add(b),
        Binary::Sub => a.checked_sub(b),
        Binary::Mul => a.checked_mul(b),
        // `checked_div`/`checked_rem` answer `None` for a zero divisor, and
        // `checked_rem` also for `i64::MIN % -1` — whose exact answer, unlike
        // the quotient's, still fits. Division by zero and the overflowing
        // quotient belong to the generic pipeline (range error / wider type).
        Binary::Div => a.checked_div(b),
        Binary::Rem => {
            if b == -1 {
                Some(0)
            } else {
                a.checked_rem(b)
            }
        }
        Binary::And => Some(a & b),
        Binary::Or => Some(a | b),
        Binary::Xor => Some(a ^ b),
        Binary::Shl => shift_left(a, b),
        Binary::Shr => shift_right(a, b),
        Binary::Pow | Binary::UShr => None,
    }
}

/// `a << b`, with `runtime::bigint::binary`'s rule that a negative shift count
/// shifts right instead.
fn shift_left(a: i64, b: i64) -> Option<i64> {
    // The generic core answers a zero operand before it looks at the count.
    if a == 0 {
        return Some(0);
    }
    if b < 0 {
        return match b.checked_neg() {
            Some(count) => shift_right(a, count),
            // |i64::MIN| is past every operand width, and the core's
            // "shift past the width" rule answers exactly this.
            None => Some(if a < 0 { -1 } else { 0 }),
        };
    }
    if b >= 64 {
        // The result is past `i64` (or past the core's own size ceiling).
        return None;
    }
    i64::try_from((a as i128) << (b as u32)).ok()
}

/// `a >> b`: an arithmetic shift, sign-extended once the count reaches the
/// operand width, and a left shift for a negative count.
fn shift_right(a: i64, b: i64) -> Option<i64> {
    if a == 0 {
        return Some(0);
    }
    if b < 0 {
        // `a >> -n` is `a << n`; |i64::MIN| is past the core's size ceiling,
        // where the generic path raises.
        return b.checked_neg().and_then(|count| shift_left(a, count));
    }
    if b >= 64 {
        return Some(if a < 0 { -1 } else { 0 });
    }
    Some(a >> (b as u32))
}

/// The `Add`/`Sub`/`Mul`/`Div`/`Mod`/bitwise/power BigInt arm.
///
/// `Ok(None)` means "not a BigInt operation — answer with the numeric path";
/// `Err` is the guest-visible TypeError the operator's ToNumeric raises when
/// exactly one operand is a BigInt.
pub(crate) fn binary(
    vm: &mut Interpreter,
    op: Binary,
    x: &Value,
    y: &Value,
) -> Result<Option<Value>, String> {
    // The common primitive Number path performs no heap lookup or allocation.
    if !matches!(x, Value::Object(_)) && !matches!(y, Value::Object(_)) {
        return Ok(None);
    }
    // A value the digits recogniser accepts is never a primitive wrapper (that
    // has another shape), so `to_prim_wrapper` would answer it unchanged and
    // the generic arm below cannot disagree.
    //
    // The borrow ends before the result box is built: that allocation may
    // collect, and the digits live in the heap it would move.
    let small = {
        let dx = bigint_digits(&vm.heap, x);
        let dy = bigint_digits(&vm.heap, y);
        match (dx, dy) {
            (Some(a), Some(b)) => parse_small(a)
                .zip(parse_small(b))
                .and_then(|(a, b)| small_binop(op, a, b)),
            _ => None,
        }
    };
    if let Some(v) = small {
        return Ok(Some(make_bigint(vm, v.to_string())));
    }
    let x = crate::vm::helpers::wrapper_prim(Some(&vm.heap), x).unwrap_or_else(|| x.clone());
    let y = crate::vm::helpers::wrapper_prim(Some(&vm.heap), y).unwrap_or_else(|| y.clone());
    let a = crate::vm::helpers::bigint_value(&vm.heap, &x);
    let b = crate::vm::helpers::bigint_value(&vm.heap, &y);
    match (a, b) {
        (None, None) => Ok(None),
        (Some(a), Some(b)) => {
            let r = crate::runtime::bigint::binary(op, a, b)?;
            Ok(Some(make_bigint(vm, r.to_string())))
        }
        // Exactly one operand is a BigInt: the operator's ToNumeric on the
        // OTHER operand is what throws. A Symbol fails ToNumber with its
        // own message first (node: `1n * Symbol()` →
        // "Cannot convert a Symbol value to a number"); every other mix
        // uses node v22.24.0's exact text, including the
        // ", use explicit conversions" suffix.
        _ => Err(
            if matches!(x, Value::Symbol(_)) || matches!(y, Value::Symbol(_)) {
                "TypeError: Cannot convert a Symbol value to a number".into()
            } else {
                "TypeError: Cannot mix BigInt and other types, use explicit conversions".into()
            },
        ),
    }
}

/// `x++`/`x--` (`Instr::NumericStep`) on a non-Int/Float operand.
pub(crate) fn numeric_step(vm: &mut Interpreter, v: &Value, inc: bool) -> Result<Value, String> {
    let step = if inc { 1 } else { -1 };
    let small = bigint_digits(&vm.heap, v)
        .and_then(parse_small)
        .and_then(|n| n.checked_add(step));
    if let Some(r) = small {
        return Ok(make_bigint(vm, r.to_string()));
    }
    let n = crate::vm::helpers::bigint_value(&vm.heap, v)
        .ok_or("TypeError: numeric step requires numeric value")?;
    Ok(make_bigint(
        vm,
        (n + if inc { 1i32 } else { -1i32 }).to_string(),
    ))
}

/// A comparison whose two operands are both BigInt boxes, by decimal text.
///
/// Equality is text equality (the rendering is canonical, so that is exact);
/// ordering declines to `num_bigint` whenever either side is outside `i64`.
pub(crate) fn relational_digits(op: CmpOp, a: &str, b: &str) -> Result<bool, String> {
    match op {
        CmpOp::Eq | CmpOp::StrictEq => Ok(a == b),
        CmpOp::Ne | CmpOp::StrictNe => Ok(a != b),
        _ => {
            if let (Some(x), Some(y)) = (parse_small(a), parse_small(b)) {
                return Ok(match op {
                    CmpOp::Lt => x < y,
                    CmpOp::Le => x <= y,
                    CmpOp::Gt => x > y,
                    _ => x >= y,
                });
            }
            let x = num_bigint::BigInt::parse_bytes(a.as_bytes(), 10).ok_or("invalid BigInt")?;
            let y = num_bigint::BigInt::parse_bytes(b.as_bytes(), 10).ok_or("invalid BigInt")?;
            Ok(match op {
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                _ => x >= y,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::ToPrimitive;

    #[test]
    fn small_parse_accepts_only_the_canonical_rendering() {
        for (text, want) in [
            ("0", 0i64),
            ("7", 7),
            ("-1", -1),
            ("9223372036854775807", i64::MAX),
            ("-9223372036854775808", i64::MIN),
        ] {
            assert_eq!(parse_small(text), Some(want), "{text:?}");
        }
        for text in [
            "",
            "-",
            "--1",
            "+1",
            "007",
            "1_0",
            "1 ",
            " 1",
            "9223372036854775808",
            "-9223372036854775809",
            "0x10",
        ] {
            assert_eq!(parse_small(text), None, "{text:?}");
        }
    }

    /// Soundness of the fast path: every `i64` it answers must be the generic
    /// core's own answer, and coverage: whenever the core's answer is an
    /// `i64`, the fast path must answer it too (except `**`/`>>>`, which it
    /// always declines).
    #[test]
    fn small_binop_agrees_with_the_generic_core() {
        use Binary::*;
        let ops = [Add, Sub, Mul, Div, Rem, And, Or, Xor, Shl, Shr, Pow, UShr];
        for a in [-37i64, -3, -1, 0, 1, 2, 5, 41, i64::MAX, i64::MIN] {
            for b in [-70i64, -1, 0, 1, 3, 63, 64, i64::MAX, i64::MIN] {
                for (k, op) in ops.into_iter().enumerate() {
                    let want = crate::runtime::bigint::binary(
                        op,
                        num_bigint::BigInt::from(a),
                        num_bigint::BigInt::from(b),
                    );
                    match (small_binop(op, a, b), want) {
                        (Some(got), Ok(want)) => assert_eq!(
                            want,
                            num_bigint::BigInt::from(got),
                            "op#{k}({a},{b})"
                        ),
                        (Some(got), Err(e)) => {
                            panic!("op#{k}({a},{b}) answered {got}, core raised {e}")
                        }
                        (None, Ok(want)) if !matches!(op, Pow | UShr) => {
                            if let Some(w) = want.to_i64() {
                                panic!("op#{k}({a},{b}) declined the exact answer {w}")
                            }
                        }
                        (None, _) => {}
                    }
                }
            }
        }
    }

    #[test]
    fn relational_agrees_with_num_bigint() {
        let values = [
            "0",
            "1",
            "-1",
            "42",
            "-42",
            "9223372036854775807",
            "-9223372036854775808",
            "9223372036854775808",
            "-9223372036854775809",
            "123456789012345678901234567890",
        ];
        let ops = [
            CmpOp::Eq,
            CmpOp::Ne,
            CmpOp::StrictEq,
            CmpOp::StrictNe,
            CmpOp::Lt,
            CmpOp::Le,
            CmpOp::Gt,
            CmpOp::Ge,
        ];
        for a in values {
            for b in values {
                let x = num_bigint::BigInt::parse_bytes(a.as_bytes(), 10).unwrap();
                let y = num_bigint::BigInt::parse_bytes(b.as_bytes(), 10).unwrap();
                for op in ops {
                    let want = match op {
                        CmpOp::Eq | CmpOp::StrictEq => x == y,
                        CmpOp::Ne | CmpOp::StrictNe => x != y,
                        CmpOp::Lt => x < y,
                        CmpOp::Le => x <= y,
                        CmpOp::Gt => x > y,
                        CmpOp::Ge => x >= y,
                    };
                    assert_eq!(relational_digits(op, a, b).unwrap(), want, "{op:?} {a} {b}");
                }
            }
        }
    }
}
