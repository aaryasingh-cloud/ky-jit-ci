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
//! paths skip it only when the exact `i64`/`i128` answer is provable (the
//! digits fit and the operation cannot overflow), or when ordering two
//! canonical renderings directly, and they hand out the already-interned box
//! shape while it still names the expected descriptor.

use crate::runtime::bigint::Binary;
use crate::runtime::value::Value;
use crate::vm::helpers::{bigint_digits, CmpOp};
use crate::vm::interpreter::Interpreter;
use std::cmp::Ordering;

/// `JX_BIGINT_FAST=0` reverts the `fast_binary` widen-shortcut and the
/// single-pass `parse_wide`, so one binary can A/B the two arms.
fn bigint_fast_legacy() -> bool {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| {
        std::env::var_os("JX_BIGINT_FAST").as_deref() == Some(std::ffi::OsStr::new("0"))
    })
}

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
        let digit = (b - b'0') as i64;
        acc = if negative {
            acc.checked_mul(10)?.checked_sub(digit)?
        } else {
            acc.checked_mul(10)?.checked_add(digit)?
        };
    }
    Some(acc)
}

/// Canonical decimal body and sign. `-0` is not canonical and declines.
#[inline]
fn canonical_body(digits: &str) -> Option<(bool, &str)> {
    let (negative, body) = match digits.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, digits),
    };
    if body.is_empty() || (body.len() > 1 && body.as_bytes()[0] == b'0') {
        return None;
    }
    if !body.bytes().all(|b| b.is_ascii_digit()) || (negative && body == "0") {
        return None;
    }
    Some((negative, body))
}

/// Exact `i128` value of a canonical decimal digit string.
///
/// This is the same representation check as [`parse_small`], widened so the
/// common multi-limb operands up to 39 digits avoid `num_bigint` entirely.
#[inline]
fn parse_wide(digits: &str) -> Option<i128> {
    if bigint_fast_legacy() {
        return parse_wide_legacy(digits);
    }
    // Same acceptance as `canonical_body`, fused into the accumulation loop so
    // the body is scanned once (validate + accumulate) instead of validated and
    // then re-scanned. This is the hot parse for every 20-39 digit operand.
    let (negative, body) = match digits.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, digits),
    };
    if body.is_empty() || (body.len() > 1 && body.as_bytes()[0] == b'0') {
        return None;
    }
    if negative && body == "0" {
        return None;
    }
    let mut acc: i128 = 0;
    for &b in body.as_bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        let digit = (b - b'0') as i128;
        acc = if negative {
            acc.checked_mul(10)?.checked_sub(digit)?
        } else {
            acc.checked_mul(10)?.checked_add(digit)?
        };
    }
    Some(acc)
}

fn parse_wide_legacy(digits: &str) -> Option<i128> {
    let (negative, body) = canonical_body(digits)?;
    let mut acc: i128 = 0;
    for &b in body.as_bytes() {
        let digit = (b - b'0') as i128;
        acc = if negative {
            acc.checked_mul(10)?.checked_sub(digit)?
        } else {
            acc.checked_mul(10)?.checked_add(digit)?
        };
    }
    Some(acc)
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

/// `Binary` on an exact `i128` pair. The rules mirror [`small_binop`]; the
/// result must fit `i128` or the generic pipeline answers.
fn wide_binop(op: Binary, a: i128, b: i128) -> Option<i128> {
    match op {
        Binary::Add => a.checked_add(b),
        Binary::Sub => a.checked_sub(b),
        Binary::Mul => a.checked_mul(b),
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
        Binary::Shl => shift_left_wide(a, b),
        Binary::Shr => shift_right_wide(a, b),
        Binary::Pow => pow_wide(a, b),
        Binary::UShr => None,
    }
}

fn shift_left_wide(a: i128, b: i128) -> Option<i128> {
    if a == 0 {
        return Some(0);
    }
    if b < 0 {
        // |i128::MIN| is past every operand width, and the core answers the
        // sign before it tries to convert that count.
        if b == i128::MIN {
            return Some(if a < 0 { -1 } else { 0 });
        }
        return b.checked_neg().and_then(|count| shift_right_wide(a, count));
    }
    if b >= 128 {
        return None;
    }
    if b == 127 {
        return if a == -1 { Some(i128::MIN) } else { None };
    }
    a.checked_mul(1i128 << (b as u32))
}

fn shift_right_wide(a: i128, b: i128) -> Option<i128> {
    if a == 0 {
        return Some(0);
    }
    if b < 0 {
        return b.checked_neg().and_then(|count| shift_left_wide(a, count));
    }
    if b >= 128 {
        return Some(if a < 0 { -1 } else { 0 });
    }
    Some(a >> (b as u32))
}

fn pow_wide(a: i128, b: i128) -> Option<i128> {
    if b < 0 {
        return None;
    }
    if b == 0 {
        return Some(1);
    }
    if a == 0 || a == 1 {
        return Some(a);
    }
    if a == -1 {
        return Some(if b & 1 == 0 { 1 } else { -1 });
    }
    let exp = u32::try_from(b).ok()?;
    a.checked_pow(exp)
}

/// Fast answer for two already-recognised BigInt boxes, rendered as decimal.
fn fast_binary(op: Binary, a: &str, b: &str) -> Option<String> {
    if let (Some(x), Some(y)) = (parse_small(a), parse_small(b)) {
        if let Some(v) = small_binop(op, x, y) {
            return Some(v.to_string());
        }
        // i64 operands whose result overflows i64 (or an op `small_binop`
        // defers, like `**`): the values already parsed widen exactly to i128,
        // so answer from them instead of re-parsing the same text with
        // `parse_wide`. Any case `wide_binop` still declines falls through to
        // the generic pipeline exactly as the re-parse did.
        if !bigint_fast_legacy() {
            return wide_binop(op, x as i128, y as i128).map(|v| v.to_string());
        }
    }
    if let (Some(x), Some(y)) = (parse_wide(a), parse_wide(b)) {
        if let Some(v) = wide_binop(op, x, y) {
            return Some(v.to_string());
        }
        // An `i128` result that overflowed, or an op the `i128` tier defers,
        // is still exact in the four-limb tier below.
    }
    if bigint_fast_legacy() {
        return None;
    }
    wider_binop(op, a, b)
}

/// Four `u64` limbs: every operand up to 78 digits, four past the `i128` tier.
const WIDE_LIMBS: usize = 4;
/// 10^19, the largest power of ten a `u64` holds, so each render step divides
/// once per 19 digits.
const DEC_CHUNK: u64 = 10_000_000_000_000_000_000;

#[derive(Clone, Copy)]
struct Wide256 {
    negative: bool,
    mag: [u64; WIDE_LIMBS],
}

fn wide_is_zero(mag: &[u64; WIDE_LIMBS]) -> bool {
    mag.iter().all(|&l| l == 0)
}

fn wide_cmp_mag(a: &[u64; WIDE_LIMBS], b: &[u64; WIDE_LIMBS]) -> Ordering {
    for i in (0..WIDE_LIMBS).rev() {
        match a[i].cmp(&b[i]) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    Ordering::Equal
}

fn wide_add_mag(a: &[u64; WIDE_LIMBS], b: &[u64; WIDE_LIMBS]) -> Option<[u64; WIDE_LIMBS]> {
    let mut r = [0u64; WIDE_LIMBS];
    let mut carry = 0u64;
    for i in 0..WIDE_LIMBS {
        let (s1, c1) = a[i].overflowing_add(b[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        r[i] = s2;
        carry = u64::from(c1) + u64::from(c2);
    }
    if carry != 0 {
        None
    } else {
        Some(r)
    }
}

/// `a - b` for `a >= b`; the caller establishes the order.
fn wide_sub_mag(a: &[u64; WIDE_LIMBS], b: &[u64; WIDE_LIMBS]) -> [u64; WIDE_LIMBS] {
    let mut r = [0u64; WIDE_LIMBS];
    let mut borrow = 0u64;
    for i in 0..WIDE_LIMBS {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        r[i] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    r
}

fn wide_mul_mag(a: &[u64; WIDE_LIMBS], b: &[u64; WIDE_LIMBS]) -> Option<[u64; WIDE_LIMBS]> {
    let mut r = [0u64; WIDE_LIMBS];
    for i in 0..WIDE_LIMBS {
        if a[i] == 0 {
            continue;
        }
        let mut carry: u128 = 0;
        for j in 0..WIDE_LIMBS - i {
            let cur = r[i + j] as u128 + (a[i] as u128) * (b[j] as u128) + carry;
            r[i + j] = cur as u64;
            carry = cur >> 64;
        }
        if carry != 0 || b[WIDE_LIMBS - i..].iter().any(|&l| l != 0) {
            return None;
        }
    }
    Some(r)
}

fn wide_div_chunk(mag: &mut [u64; WIDE_LIMBS]) -> u64 {
    let mut rem: u128 = 0;
    for i in (0..WIDE_LIMBS).rev() {
        let cur = (rem << 64) | mag[i] as u128;
        mag[i] = (cur / DEC_CHUNK as u128) as u64;
        rem = cur % DEC_CHUNK as u128;
    }
    rem as u64
}

/// Divide a 4-limb magnitude by a single `u64`, returning `(quotient, remainder)`.
/// One `u128` accumulator over the four limbs - exact for any non-zero divisor.
fn wide_divmod_u64(mag: &[u64; WIDE_LIMBS], divisor: u64) -> ([u64; WIDE_LIMBS], u64) {
    let mut rem: u128 = 0;
    let mut q = [0u64; WIDE_LIMBS];
    let d = divisor as u128;
    for i in (0..WIDE_LIMBS).rev() {
        let cur = (rem << 64) | mag[i] as u128;
        q[i] = (cur / d) as u64;
        rem = cur % d;
    }
    (q, rem as u64)
}

fn wide_render(w: &Wide256) -> String {
    if wide_is_zero(&w.mag) {
        return "0".to_string();
    }
    let mut mag = w.mag;
    let mut chunks: Vec<u64> = Vec::with_capacity(5);
    while !wide_is_zero(&mag) {
        chunks.push(wide_div_chunk(&mut mag));
    }
    let mut out = String::with_capacity(chunks.len() * 19 + 1);
    if w.negative {
        out.push('-');
    }
    out.push_str(&chunks[chunks.len() - 1].to_string());
    for c in chunks.iter().rev().skip(1) {
        out.push_str(&format!("{:019}", c));
    }
    out
}

fn parse_wider(digits: &str) -> Option<Wide256> {
    let (negative, body) = canonical_body(digits)?;
    let mut mag = [0u64; WIDE_LIMBS];
    for &b in body.as_bytes() {
        let mut carry = (b - b'0') as u128;
        for limb in mag.iter_mut() {
            let cur = (*limb as u128) * 10 + carry;
            *limb = cur as u64;
            carry = cur >> 64;
        }
        if carry != 0 {
            return None;
        }
    }
    Some(Wide256 {
        negative: negative && !wide_is_zero(&mag),
        mag,
    })
}

/// `Add`/`Sub`/`Mul` (and non-negative bitwise ops) on operands past `i128`.
///
/// Every rule mirrors the tiers above and `runtime::bigint::binary`: the
/// magnitude arithmetic is exact, the sign is carried separately, and `0` is
/// never negative. Anything this cannot answer exactly — division, a negative
/// bitwise operand, `**`, a result past 78 digits — answers `None`, which sends
/// the operation to `num_bigint` exactly as it went before this tier existed.
fn wider_binop(op: Binary, a: &str, b: &str) -> Option<String> {
    let x = parse_wider(a)?;
    let y = parse_wider(b)?;
    match op {
        Binary::Add | Binary::Sub => {
            let y = if matches!(op, Binary::Sub) {
                Wide256 {
                    negative: !y.negative,
                    mag: y.mag,
                }
            } else {
                y
            };
            let (mag, negative) = if x.negative == y.negative {
                (wide_add_mag(&x.mag, &y.mag)?, x.negative)
            } else if wide_cmp_mag(&x.mag, &y.mag) == Ordering::Less {
                (wide_sub_mag(&y.mag, &x.mag), y.negative)
            } else {
                (wide_sub_mag(&x.mag, &y.mag), x.negative)
            };
            Some(wide_render(&Wide256 { negative, mag }))
        }
        Binary::Mul => {
            let mag = wide_mul_mag(&x.mag, &y.mag)?;
            Some(wide_render(&Wide256 {
                negative: x.negative != y.negative,
                mag,
            }))
        }
        Binary::And | Binary::Or | Binary::Xor if !x.negative && !y.negative => {
            let mut mag = [0u64; WIDE_LIMBS];
            for i in 0..WIDE_LIMBS {
                mag[i] = match op {
                    Binary::And => x.mag[i] & y.mag[i],
                    Binary::Or => x.mag[i] | y.mag[i],
                    _ => x.mag[i] ^ y.mag[i],
                };
            }
            Some(wide_render(&Wide256 {
                negative: false,
                mag,
            }))
        }
        Binary::Div | Binary::Rem => {
            // Only a divisor that fits one `u64` limb; a wider divisor (or a
            // zero divisor) defers to the generic pipeline, which also owns the
            // divide-by-zero error.
            if (y.mag[1] | y.mag[2] | y.mag[3]) != 0 || y.mag[0] == 0 {
                return None;
            }
            let (q, r) = wide_divmod_u64(&x.mag, y.mag[0]);
            if matches!(op, Binary::Div) {
                // Truncated toward zero: negative iff the signs differ and the
                // quotient is non-zero.
                Some(wide_render(&Wide256 {
                    negative: (x.negative != y.negative) && !wide_is_zero(&q),
                    mag: q,
                }))
            } else {
                // The remainder takes the dividend's sign, only when non-zero.
                let mut mag = [0u64; WIDE_LIMBS];
                mag[0] = r;
                Some(wide_render(&Wide256 {
                    negative: x.negative && r != 0,
                    mag,
                }))
            }
        }
        _ => None,
    }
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
    let fast = {
        let dx = bigint_digits(&vm.heap, x);
        let dy = bigint_digits(&vm.heap, y);
        match (dx, dy) {
            (Some(a), Some(b)) => fast_binary(op, a, b),
            _ => None,
        }
    };
    if let Some(digits) = fast {
        return Ok(Some(make_bigint(vm, digits)));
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

/// Numeric order of two canonical decimal renderings, without parsing or
/// allocating. A non-canonical box (never produced by the VM) declines.
fn decimal_cmp(a: &str, b: &str) -> Option<Ordering> {
    let (a_negative, a_body) = canonical_body(a)?;
    let (b_negative, b_body) = canonical_body(b)?;
    if a_negative != b_negative {
        return Some(if a_negative {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    let magnitude = a_body.len().cmp(&b_body.len()).then_with(|| a_body.cmp(b_body));
    Some(if a_negative {
        magnitude.reverse()
    } else {
        magnitude
    })
}

/// A comparison whose two operands are both BigInt boxes, by decimal text.
///
/// Equality is text equality (the rendering is canonical, so that is exact);
/// ordering compares sign, digit count and digits directly. Only an exotic
/// hand-built box falls back to `num_bigint`.
pub(crate) fn relational_digits(op: CmpOp, a: &str, b: &str) -> Result<bool, String> {
    match op {
        CmpOp::Eq | CmpOp::StrictEq => Ok(a == b),
        CmpOp::Ne | CmpOp::StrictNe => Ok(a != b),
        _ => {
            if let Some(ord) = decimal_cmp(a, b) {
                return Ok(match op {
                    CmpOp::Lt => ord == Ordering::Less,
                    CmpOp::Le => ord != Ordering::Greater,
                    CmpOp::Gt => ord == Ordering::Greater,
                    _ => ord != Ordering::Less,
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

    #[test]
    fn wide_parse_accepts_only_canonical_i128_range() {
        for (text, want) in [
            ("0", 0i128),
            ("9223372036854775808", 9223372036854775808),
            ("123456789012345678901234567890", 123456789012345678901234567890),
            ("170141183460469231731687303715884105727", i128::MAX),
            ("-170141183460469231731687303715884105728", i128::MIN),
        ] {
            assert_eq!(parse_wide(text), Some(want), "{text:?}");
        }
        for text in [
            "",
            "-",
            "-0",
            "+1",
            "007",
            "1_0",
            "170141183460469231731687303715884105728",
            "-170141183460469231731687303715884105729",
        ] {
            assert_eq!(parse_wide(text), None, "{text:?}");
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
                for (k, op) in ops.iter().copied().enumerate() {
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
    fn wide_binop_agrees_with_the_generic_core() {
        use Binary::*;
        let ops = [Add, Sub, Mul, Div, Rem, And, Or, Xor, Shl, Shr, Pow, UShr];
        let values = [
            i128::MIN,
            i128::MIN + 1,
            -123456789012345678901234567890,
            -9223372036854775809,
            -9223372036854775808,
            -1,
            0,
            1,
            2,
            5,
            9223372036854775807,
            9223372036854775808,
            123456789012345678901234567890,
            i128::MAX,
        ];
        let counts = [-200i128, -128, -127, -1, 0, 1, 63, 64, 127, 128, 200];
        for &a in &values {
            for &b in &values {
                for (k, op) in ops.iter().copied().enumerate() {
                    let want = crate::runtime::bigint::binary(
                        op,
                        num_bigint::BigInt::from(a),
                        num_bigint::BigInt::from(b),
                    );
                    match (wide_binop(op, a, b), want) {
                        (Some(got), Ok(want)) => assert_eq!(
                            want,
                            num_bigint::BigInt::from(got),
                            "op#{k}({a},{b})"
                        ),
                        (Some(got), Err(e)) => {
                            panic!("op#{k}({a},{b}) answered {got}, core raised {e}")
                        }
                        (None, Ok(want)) if !matches!(op, UShr) => {
                            if let Some(w) = want.to_i128() {
                                panic!("op#{k}({a},{b}) declined the exact answer {w}")
                            }
                        }
                        (None, _) => {}
                    }
                }
            }
        }
        for &a in &values {
            for &b in &counts {
                for (k, op) in [Shl, Shr, Pow].iter().copied().enumerate() {
                    let want = crate::runtime::bigint::binary(
                        op,
                        num_bigint::BigInt::from(a),
                        num_bigint::BigInt::from(b),
                    );
                    match (wide_binop(op, a, b), want) {
                        (Some(got), Ok(want)) => {
                            assert_eq!(want, num_bigint::BigInt::from(got), "op#{k}({a},{b})")
                        }
                        (Some(got), Err(e)) => panic!("op#{k}({a},{b}) answered {got}: {e}"),
                        (None, Ok(want)) => {
                            if let Some(w) = want.to_i128() {
                                panic!("op#{k}({a},{b}) declined the exact answer {w}")
                            }
                        }
                        (None, Err(_)) => {}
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
                    assert_eq!(
                        decimal_cmp(a, b),
                        Some(x.cmp(&y)),
                        "decimal_cmp {a} {b}"
                    );
                }
            }
        }
        for (a, b) in [("01", "1"), ("-0", "0"), ("+1", "1"), ("1 ", "1")] {
            assert_eq!(decimal_cmp(a, b), None, "{a:?} {b:?}");
        }
    }
}
