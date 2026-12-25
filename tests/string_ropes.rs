// Lazy rope concatenation for `SharedString` (src/runtime/shared_string.rs).
//
// These tests pin the *observable* semantics of the rope: every string
// operation must be byte-identical to the eager copy. They cover:
//   * length stays O(1) and correct across a chained build;
//   * flatten-on-first-read is exact and cached (same pointer on re-read);
//   * code-unit indexing, `code_point_at`, `slice_units`, equality and hashing;
//   * Latin1/UTF16 promotion across a rope (bare + surrogate-pair wide parts);
//   * a deep single-character chain is flattened exactly and cannot overflow
//     the stack (the depth cap keeps the tree shallow);
//   * a VM differential: the rope path (`String.prototype.concat`) and the
//     eager path (the `+` opcode, which still uses `concat_text`) must agree.

use jx_ir::runtime::shared_string::{SharedString, SharedUtf16};
use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

fn s(x: &str) -> SharedString {
    SharedString::from(x)
}

fn units_of(v: &SharedString) -> Vec<u16> {
    v.units().collect()
}

fn hash_of(v: &SharedString) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

#[test]
fn chained_concat_length_and_text_are_exact() {
    let mut acc = s("");
    let mut oracle = String::new();
    for i in 0..300 {
        let part = format!("{i},");
        acc = acc.concat(&s(&part));
        oracle.push_str(&part);
        assert_eq!(acc.len_units(), oracle.encode_utf16().count());
    }
    assert_eq!(acc.as_str(), oracle.as_str());
    assert_eq!(units_of(&acc), oracle.encode_utf16().collect::<Vec<_>>());
}

#[test]
fn empty_concat_returns_the_other_operand_unchanged() {
    let empty = s("");
    let a = s(&"z".repeat(50));
    assert!(empty.concat(&a).is_shared_with(&a));
    assert!(a.concat(&empty).is_shared_with(&a));
}

#[test]
fn flatten_is_cached_across_reads() {
    let a = s(&"a".repeat(40));
    let b = s(&"b".repeat(40));
    let rope = a.concat(&b);
    // A long result is a rope only if it exceeds the small-string limit.
    assert!(rope.len_units() == 80);
    let p1 = rope.as_str().as_ptr();
    let p2 = rope.as_str().as_ptr();
    assert_eq!(p1, p2, "flatten must be cached, not re-run");
    let mut expected = "a".repeat(40);
    expected.push_str(&"b".repeat(40));
    assert_eq!(rope.as_str(), expected.as_str());
}

#[test]
fn deep_single_char_chain_flattens_exactly() {
    let mut acc = s("");
    let mut oracle = String::new();
    for _ in 0..5_000 {
        acc = acc.concat(&s("x"));
        oracle.push('x');
    }
    assert_eq!(acc.len_units(), 5_000);
    assert_eq!(acc.as_str(), oracle.as_str());
    for i in [0usize, 1, 2_500, 4_999] {
        assert_eq!(acc.unit(i), Some(b'x' as u16));
    }
    assert_eq!(acc.unit(5_000), None);
    assert_eq!(acc.code_point_at(4_999), Some(b'x' as u32));
}

#[test]
fn rope_equality_and_hash_match_flat_and_str() {
    let a = s(&"ab".repeat(40)); // 80 ASCII units
    let b = s(&"cd".repeat(40));
    let rope = a.concat(&b);
    let flat = s(&format!("{}{}", "ab".repeat(40), "cd".repeat(40)));

    assert_eq!(rope, flat);
    assert_eq!(flat, rope);
    assert_eq!(hash_of(&rope), hash_of(&flat));

    let mut h = DefaultHasher::new();
    flat.as_str().hash(&mut h);
    assert_eq!(hash_of(&rope), h.finish());

    assert_ne!(rope, s("nope"));
    assert_ne!(rope, flat.slice_units(0..10).unwrap());
}

#[test]
fn rope_spanning_latin1_and_utf16_promotes_exactly() {
    let latin = "é".repeat(40); // 40 Latin-1 code units
    let wide = "😀".repeat(20); // 40 code units (10 surrogate pairs)
    let a = s(&latin);
    let b = s(&wide);
    let rope = a.concat(&b); // 80 units -> rope
    assert_eq!(rope.len_units(), 80);

    let mut oracle = latin.clone();
    oracle.push_str(&wide);
    assert_eq!(rope.as_str(), oracle.as_str());
    assert_eq!(units_of(&rope), oracle.encode_utf16().collect::<Vec<_>>());

    assert_eq!(rope.code_point_at(39), Some('é' as u32));
    assert_eq!(rope.code_point_at(40), Some(0x1f600));
    assert_eq!(rope.code_point_at(41), Some(0xde00));
    assert_eq!(rope.unit(40), Some(0xd83d));
    assert_eq!(rope.unit(41), Some(0xde00));

    // The rope must equal an eagerly built copy of the same text.
    assert_eq!(rope, s(&oracle));
}

#[test]
fn rope_of_wide_strings_equals_flat() {
    let a = s(&"😀".repeat(20));
    let b = s(&"😁".repeat(20));
    let rope = a.concat(&b);
    let mut oracle = "😀".repeat(20);
    oracle.push_str(&"😁".repeat(20));
    assert_eq!(rope.as_str(), oracle.as_str());
    assert_eq!(rope.len_units(), 80);
    assert_eq!(rope, s(&oracle));
}

#[test]
fn rope_slice_is_exact_and_rejects_split_surrogate() {
    let a = s(&"A".repeat(40));
    let b = s("😀😀"); // 4 code units
    let rope = a.concat(&b); // 44 units
    assert_eq!(rope.len_units(), 44);

    assert_eq!(rope.slice_units(0..10).unwrap().as_str(), "A".repeat(10).as_str());
    // A full-range slice is the same rope (cheap clone), not a copy.
    assert!(rope.slice_units(0..44).unwrap().is_shared_with(&rope));
    // A range that splits the first surrogate pair is rejected exactly as an
    // eager copy would reject it.
    let err = rope.slice_units(40..41).unwrap_err();
    assert_eq!(&*err, &[0xd83d]);
    // A range covering a whole surrogate pair is well-formed.
    assert_eq!(rope.slice_units(40..42).unwrap().as_str(), "😀");
    // A tail that starts on a pair boundary stays well-formed.
    assert_eq!(rope.slice_units(38..44).unwrap().as_str(), "AA😀😀");
}

#[test]
fn rope_serializes_as_flat_text() {
    let a = s(&"x".repeat(40));
    let b = s("é😀");
    let rope = a.concat(&b);
    let mut oracle = "x".repeat(40);
    oracle.push_str("é😀");
    assert_eq!(
        serde_json::to_string(&rope).unwrap(),
        serde_json::to_string(&oracle).unwrap()
    );
}

#[test]
fn add_operator_uses_rope_and_matches_eager() {
    // `Add<&SharedString>` routes through `concat`; a long chain must equal the
    // eagerly built flat string.
    let mut acc = s("");
    let mut oracle = String::new();
    for i in 0..50 {
        let piece = s(&format!("[{}]", i));
        acc = acc + &piece;
        oracle.push_str(&format!("[{}]", i));
    }
    assert_eq!(acc.as_str(), oracle.as_str());
    assert_eq!(acc, s(&oracle));
}

// ---------------------------------------------------------------------------
// VM differential: the rope path (`String.prototype.concat`) must agree with
// the eager path (the `+` opcode, which still uses `concat_text`) for every
// observable operation. `s` is the rope result; `e` is the eager result.
// ---------------------------------------------------------------------------

#[test]
fn vm_rope_concat_matches_eager_plus() {
    let src = r#"
        // ASCII chain: rope (String.prototype.concat) vs eager (`+`).
        var r = "";
        for (var i = 0; i < 500; i++) r = r.concat("x");
        var e = "";
        for (var i = 0; i < 500; i++) e = e + "x";

        if (r.length !== e.length) return false;
        if (r !== e) return false;
        if (r.charCodeAt(0) !== e.charCodeAt(0)) return false;
        if (r.charCodeAt(499) !== e.charCodeAt(499)) return false;
        if (r.indexOf("y") !== e.indexOf("y")) return false;
        if (r.indexOf("x", 250) !== e.indexOf("x", 250)) return false;
        if (r.slice(1, 5) !== e.slice(1, 5)) return false;
        if (r.slice(-3) !== e.slice(-3)) return false;
        if (e.indexOf("x") !== 0) return false;
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true));
}

#[test]
fn vm_rope_mixed_latin1_utf16_matches_eager() {
    let src = r#"
        // Latin-1 prefix (40 units) then a surrogate-pair wide suffix: the rope
        // spans both representations and must flatten to the eager copy.
        // Escapes keep the source ASCII-clean while still producing U+00E9 and
        // U+1F600 (a surrogate pair) in the strings.
        var a = "";
        for (var i = 0; i < 40; i++) a = a + "\u00e9";
        var rope = a.concat("\uD83D\uDE00\uD83D\uDE00");
        var eager = a + "\uD83D\uDE00\uD83D\uDE00";
        if (rope !== eager) return false;
        if (rope.length !== 44) return false;
        if (eager.length !== 44) return false;
        if (rope.charCodeAt(40) !== 0xD83D) return false;
        if (rope.charCodeAt(41) !== 0xDE00) return false;
        if (eager.charCodeAt(40) !== 0xD83D) return false;
        if (rope.indexOf("\uD83D\uDE00") !== eager.indexOf("\uD83D\uDE00")) return false;
        if (rope.slice(39, 42) !== eager.slice(39, 42)) return false;
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true));
}

#[test]
fn vm_rope_concat_multi_argument_matches_eager() {
    let src = r#"
        var head = "";
        for (var i = 0; i < 30; i++) head = head + "ab";
        var rope = head.concat("cd", "ef", "gh", "ij");
        var eager = head + "cd" + "ef" + "gh" + "ij";
        if (rope !== eager) return false;
        if (rope.length !== eager.length) return false;
        if (rope.length !== 68) return false;
        if (rope.charCodeAt(67) !== eager.charCodeAt(67)) return false;
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true));
}

#[test]
fn shared_utf16_unchanged() {
    // Sanity: the ill-formed-UTF-16 sibling type is untouched by the rope.
    let u = SharedUtf16::from(vec![0xd800, 65, 0xdc00]);
    assert_eq!(&*u, &[0xd800, 65, 0xdc00]);
}
