//! Ported, callback-free ECMAScript String prototype operations for the
//! register VM. Keeps UTF-16 code units (including lone surrogates) intact.
//! Guest ToPrimitive / IsRegExp cases fail closed; they must be implemented
//! through a resumable guest-call continuation, never AST execution.
use crate::reference::interpreter::Value;
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_strings::{
    try_copy_str, try_copy_units, try_extend_units, try_extend_utf8, try_push_unit,
    try_push_value, try_reserve_units, units_from_str, vm_str_len, TOO_LONG,
};

/// Longest string the VM will build, in UTF-16 code units.
///
/// This is node/V8's own `String::kMaxLength` (2**29 - 24), measured on
/// node v22.24.0: `"a".repeat(536870888)` returns a string and
/// `repeat(536870889)` throws `RangeError: Invalid string length`. The limit
/// is on code units, not bytes, so a two-code-unit subject hits it at half
/// the repeat count (`"\u{1F600}".repeat(268435444)` is 536870888 units and
/// succeeds, `+1` throws). The VM used to stop at 2**26 (64 Mi units), so
/// `"a".repeat(80*1024*1024)` — which node runs — threw
/// `RangeError: repeated string too long`.
///
/// The same bound governs `padStart`/`padEnd`, `replace`/`replaceAll`,
/// `concat` and the case mappings (all measured on node), so it is shared with
/// `ops_strings` instead of being duplicated.
///
/// This is a *policy* bound, never a Rust-stack bound: no code below recurses
/// in the string length, and every allocation is made with `try_reserve`, so
/// an out-of-memory failure surfaces as a catchable `RangeError` rather than
/// an abort.
const MAX_VM_STRING_UNITS: usize = crate::vm::ops_strings::MAX_STRING_UNITS;

/// Unicode transforms are performed over runs of scalar values. An unpaired
/// surrogate is a code unit, not U+FFFD: retain it and break the casing or
/// normalization context at exactly that boundary.
///
/// Case mapping is context-free per scalar — Rust's `str::to_lowercase` is
/// itself `chars().flat_map(char::to_lowercase)` — so it needs neither a run
/// buffer nor an intermediate `String`; each scalar's mapping is appended
/// directly. Normalization *is* context-sensitive across a run, so the run is
/// still materialized, but its buffer is reserved once with `try_reserve`, and
/// the result is appended through a non-aborting reservation. A guest-sized
/// receiver can therefore never reach the aborting allocator.
fn vm_string_unicode_map(input: &[u16], form: &str) -> Result<Vec<u16>, String> {
    use unicode_normalization::UnicodeNormalization;
    let normalize = matches!(form, "NFC" | "NFD" | "NFKC" | "NFKD");
    if !normalize && form != "lower" && form != "upper" {
        return Err("RangeError: The normalization form should be one of NFC, NFD, NFKC, NFKD.".into());
    }
    let mut output: Vec<u16> = Vec::new();
    try_reserve_units(&mut output, input.len())?;
    if !normalize {
        for item in char::decode_utf16(input.iter().copied()) {
            match item {
                Ok(c) => {
                    // A scalar's full case mapping is at most 3 code points of
                    // at most 2 units each, so 6 units cannot be exceeded and
                    // the appends below never reallocate.
                    try_reserve_units(&mut output, 6)?;
                    let mut buf = [0u16; 2];
                    if form == "lower" {
                        for m in c.to_lowercase() {
                            output.extend_from_slice(m.encode_utf16(&mut buf));
                        }
                    } else {
                        for m in c.to_uppercase() {
                            output.extend_from_slice(m.encode_utf16(&mut buf));
                        }
                    }
                }
                Err(surrogate) => try_push_unit(&mut output, surrogate.unpaired_surrogate())?,
            }
        }
        // node throws for a case mapping that exceeds `String::kMaxLength`
        // (measured: `"\u00df".repeat(268435444).toUpperCase()` is 536870888
        // units, `+1` is `RangeError: Invalid string length`).
        vm_string_size_check(output.len())?;
        return Ok(output);
    }
    let mut run = String::new();
    // The UTF-8 encoding of a UTF-16 sequence is at most 3 bytes per code
    // unit (a surrogate pair is 4 bytes for 2 units), so `push` below can
    // never reallocate.
    run.try_reserve_exact(input.len().saturating_mul(3))
        .map_err(|_| TOO_LONG.to_string())?;
    let flush = |run: &mut String, output: &mut Vec<u16>| -> Result<(), String> {
        let mapped: String = match form {
            "NFC" => run.nfc().collect(),
            "NFD" => run.nfd().collect(),
            "NFKC" => run.nfkc().collect(),
            _ => run.nfkd().collect(),
        };
        let result = try_extend_utf8(output, &mapped);
        run.clear();
        result
    };
    for item in char::decode_utf16(input.iter().copied()) {
        match item {
            Ok(c) => run.push(c),
            Err(surrogate) => {
                flush(&mut run, &mut output)?;
                try_push_unit(&mut output, surrogate.unpaired_surrogate())?;
            }
        }
    }
    flush(&mut run, &mut output)?;
    // Same bound for a normalization that expands past node's kMaxLength.
    vm_string_size_check(output.len())?;
    Ok(output)
}

/// GetSubstitution for a string search: there are zero captures and no
/// named-capture object. '$1' and '$<name>' are therefore literal text.
/// Resolve position-independent GetSubstitution tokens for a String search.
/// Dollar-prefix and dollar-suffix require a match position and return None,
/// preserving the existing UTF-16 implementation for those templates.
///
/// The replacement is bounded by the caller (4096 bytes), so the reservation
/// below cannot be guest-sized.
fn vm_string_fixed_substitution<'a>(
    replacement:&'a str, needle:&str
)->Option<std::borrow::Cow<'a,str>>{
    if !replacement.contains('$'){
        return Some(std::borrow::Cow::Borrowed(replacement));
    }
    // Keep large expansions on the canonical bounded UTF-16 path.
    if needle.len()>4096 || replacement.len()>4096 {return None;}
    let mut out=String::with_capacity(replacement.len());
    let mut chars=replacement.chars().peekable();
    while let Some(c)=chars.next(){
        if c=='$' {
            match chars.peek().copied(){
                Some('$')=>{chars.next();out.push('$');continue;}
                Some('&')=>{chars.next();out.push_str(needle);continue;}
                Some(c) if (c as u32)==0x60 || (c as u32)==0x27=>return None,
                _=>{}
            }
        }
        out.push(c);
    }
    Some(std::borrow::Cow::Owned(out))
}

/// `GetSubstitution` for one match of a string search.
///
/// `$&`, ``$` `` and `$'` copy the match, the prefix and the suffix, so a
/// single expansion can be as large as the whole subject. `budget` is the
/// largest expansion that can still fit in node's `kMaxLength`; exceeding it
/// is node's catchable `RangeError: Invalid string length`, and every append
/// reserves without the aborting allocator.
fn vm_string_substitution(
    replacement: &[u16], match_units: &[u16], source: &[u16], pos: usize, budget: usize,
) -> Result<Vec<u16>, String> {
    let mut result: Vec<u16> = Vec::new();
    try_reserve_units(&mut result, replacement.len())?;
    let mut i = 0;
    while i < replacement.len() {
        if replacement[i] == 36 && i + 1 < replacement.len() {
            match replacement[i + 1] {
                36 => { try_push_unit(&mut result, 36)?; i += 2; continue; }
                38 => { try_extend_units(&mut result, match_units)?; i += 2; continue; }
                96 => { try_extend_units(&mut result, &source[..pos])?; i += 2; continue; }
                39 => {
                    try_extend_units(&mut result, &source[pos + match_units.len()..])?;
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        try_push_unit(&mut result, replacement[i])?;
        i += 1;
        if result.len() > budget {
            return Err(TOO_LONG.to_string());
        }
    }
    // A token branch above skips the in-loop check, so re-check here: the
    // caller relies on `result.len() <= budget` to keep the running total
    // inside node's `kMaxLength`.
    if result.len() > budget {
        return Err(TOO_LONG.to_string());
    }
    Ok(result)
}

fn vm_string_size_check(len: usize) -> Result<(), String> {
    if len > MAX_VM_STRING_UNITS {
        Err(TOO_LONG.into())
    } else {
        Ok(())
    }
}

/// `base` repeated `n` times, without `str::repeat`'s aborting `reserve`.
///
/// `str::repeat` reserves the whole result with `reserve`, which *aborts the
/// process* when the allocation fails. The VM must instead surface node's
/// catchable `RangeError: Invalid string length`. The exact final size is
/// reserved once with `try_reserve_exact`; the buffer is then filled by
/// doubling the already-copied prefix with `copy_within`, so every `resize`
/// stays inside that reservation and the result is a byte-exact repetition.
fn repeat_utf8(base: &str, n: usize) -> Result<String, String> {
    const TOO_LONG: &str = "RangeError: Invalid string length";
    let need = base.len().checked_mul(n).ok_or(TOO_LONG)?;
    if need == 0 {
        return Ok(String::new());
    }
    let mut buf: Vec<u8> = Vec::new();
    buf.try_reserve_exact(need).map_err(|_| TOO_LONG.to_string())?;
    buf.extend_from_slice(base.as_bytes());
    while buf.len() < need {
        let have = buf.len();
        let take = (need - have).min(have);
        buf.resize(have + take, 0);
        buf.copy_within(0..take, have);
    }
    // Every copied span starts on a `base` boundary and `base` is well-formed
    // UTF-8 (it is a `&str`), so the buffer is exactly `base` repeated and is
    // well-formed by construction — no validation pass over a result that can
    // be hundreds of megabytes.
    Ok(unsafe { String::from_utf8_unchecked(buf) })
}

/// `String.prototype.repeat` over UTF-16 code units (lone surrogates kept).
/// Same abort-free construction as [`repeat_utf8`].
fn repeat_units(base: &[u16], n: usize) -> Result<Vec<u16>, String> {
    const TOO_LONG: &str = "RangeError: Invalid string length";
    let need = base.len().checked_mul(n).ok_or(TOO_LONG)?;
    if need == 0 {
        return Ok(Vec::new());
    }
    let mut buf: Vec<u16> = Vec::new();
    buf.try_reserve_exact(need).map_err(|_| TOO_LONG.to_string())?;
    buf.extend_from_slice(base);
    while buf.len() < need {
        let have = buf.len();
        let take = (need - have).min(have);
        buf.resize(have + take, 0);
        buf.copy_within(0..take, have);
    }
    Ok(buf)
}

/// The collation `String.prototype.localeCompare` uses for
/// `s.localeCompare(other)` — no locale, no options.
///
/// The reference path builds `Intl.Collator()` with no arguments, which
/// resolves to `en-US`, `sensitivity: "variant"`, `numeric: false` and the
/// CLDR defaults for case-first and ignore-punctuation, then compares through
/// `runtime::intl::collate` (backed by a cached ICU4X collator). That tuple is
/// a pure function of one compile-time constant, so
/// `runtime::intl::collate_default` resolves it **once per thread** and keeps
/// the collator in a single slot: a default compare does no locale
/// canonicalization, no tag `parse` and no key allocation. The comparison
/// itself is unchanged, so the ordering is byte-identical to the object path.
pub fn vm_locale_compare_default_str(left: &str, right: &str) -> Option<std::cmp::Ordering> {
    crate::runtime::intl::collate_default(left, right).ok()
}

/// [`vm_locale_compare_default_str`] over guest values.
///
/// `None` means "not provably the default string path": the caller must take
/// the full `Intl.Collator` path, which also covers ill-formed input. This is
/// exact rather than conservative — `Value::String` is only ever well-formed
/// UTF-16 (`SharedString::from_units` fails over to `Value::Utf16String` for
/// an unpaired surrogate, and keeps every well-formed string, including
/// non-Latin-1, in `String`), and an unpaired surrogate has no ICU4X
/// representation, so it must never be replaced by U+FFFD. Falling back can
/// never produce a wrong ordering.
pub fn vm_locale_compare_default(left: &Value, right: &Value) -> Option<std::cmp::Ordering> {
    match (left, right) {
        (Value::String(a), Value::String(b)) => {
            vm_locale_compare_default_str(a.as_str(), b.as_str())
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The result the current `Intl.Collator` object path produces: construct
    /// with no arguments, then compare through `boundCompare`.
    fn object_path_order(
        vm: &mut Interpreter,
        collator: &Value,
        left: &str,
        right: &str,
    ) -> std::cmp::Ordering {
        let out = vm
            .intl_collator_method(
                "Intl.Collator.boundCompare",
                collator.clone(),
                &[Value::String(left.into()), Value::String(right.into())],
            )
            .unwrap();
        match out {
            Value::Number(n) if n < 0.0 => std::cmp::Ordering::Less,
            Value::Number(n) if n > 0.0 => std::cmp::Ordering::Greater,
            Value::Number(_) => std::cmp::Ordering::Equal,
            other => panic!("unexpected boundCompare result {other:?}"),
        }
    }

    #[test]
    fn default_locale_compare_matches_the_collator_object_path() {
        let mut vm = Interpreter::new();
        let collator = vm.intl_collator_construct(&[]).unwrap();
        let pairs = [
            ("a", "b"), ("b", "a"), ("a", "a"), ("", ""), ("", "a"), ("a", ""),
            ("A", "a"), ("a", "A"), ("Z", "z"), ("z", "Z"),
            ("ä", "a"), ("a", "ä"), ("é", "e"), ("e", "é"), ("ß", "ss"), ("ss", "ß"),
            ("file10", "file9"), ("file9", "file10"), ("co-op", "coop"),
            ("coop", "co-op"), ("résumé", "resume"), ("naïve", "naive"),
            ("Straße", "Strasse"), ("a b", "ab"), ("日本", "にほん"), ("😀", "😁"),
            ("abc", "abd"), ("abd", "abc"),
        ];
        for (left, right) in pairs {
            let expected = object_path_order(&mut vm, &collator, left, right);
            assert_eq!(
                vm_locale_compare_default_str(left, right),
                Some(expected),
                "default localeCompare ordering changed for {left:?} vs {right:?}"
            );
        }
    }

    #[test]
    fn default_locale_compare_is_not_code_unit_order() {
        // Guard against silently replacing the locale-sensitive compare with
        // `str::cmp`: UCA orders these differently from UTF-16 code units.
        let pairs = [("ä", "z"), ("é", "f"), ("a", "B")];
        let mut saw_locale_difference = false;
        for (left, right) in pairs {
            if vm_locale_compare_default_str(left, right)
                != Some(left.cmp(right))
            {
                saw_locale_difference = true;
            }
        }
        assert!(saw_locale_difference, "helper looks like a code-unit compare");
    }

    #[test]
    fn default_locale_compare_fails_closed() {
        // Ill-formed UTF-16 must not be compared (no U+FFFD substitution).
        let lone = Value::from_utf16_units(vec![0xD800]);
        assert!(matches!(&lone, Value::Utf16String(_)));
        let text = Value::String("a".into());
        assert_eq!(vm_locale_compare_default(&lone, &text), None);
        assert_eq!(vm_locale_compare_default(&text, &lone), None);
        // Non-strings and other primitives are not the default string path.
        assert_eq!(vm_locale_compare_default(&Value::Int(1), &text), None);
        assert_eq!(vm_locale_compare_default(&Value::Undefined, &Value::Null), None);
        assert_eq!(vm_locale_compare_default(&Value::Symbol(1), &text), None);
        // Well-formed values still compare.
        assert_eq!(
            vm_locale_compare_default(&text, &Value::String("b".into())),
            Some(std::cmp::Ordering::Less)
        );
    }

    /// The single-slot default collator must be the collator the general
    /// `COLLATOR_CACHE` builds for the same option tuple (a different collator
    /// is a different ordering), and it must not touch that general cache.
    #[test]
    fn default_locale_compare_is_the_general_cache_tuple() {
        let (locale, case_first, ignore_punctuation) =
            crate::runtime::intl::default_collation_tuple()
                .expect("the default collation tuple must resolve");
        crate::runtime::intl::collate(
            &locale, "x", "y", "variant", ignore_punctuation, false, case_first,
        )
        .unwrap();
        let before = crate::runtime::intl::collator_cache_len();
        for (left, right) in [
            ("a", "b"), ("b", "a"), ("A", "a"), ("ä", "a"), ("ß", "ss"),
            ("file10", "file9"), ("co-op", "coop"), ("", "a"),
        ] {
            let fast = vm_locale_compare_default_str(left, right).unwrap();
            let general = crate::runtime::intl::collate(
                &locale, left, right, "variant", ignore_punctuation, false, case_first,
            )
            .unwrap();
            assert_eq!(fast, general, "default compare != general cache for {left:?} vs {right:?}");
        }
        assert_eq!(
            crate::runtime::intl::collator_cache_len(),
            before,
            "the default path must not insert into the general collator cache"
        );
    }

    #[test]
    fn default_locale_compare_is_stable_across_repeated_calls() {
        // The cache must return the same ordering on every call, in both
        // directions, and be exactly antisymmetric.
        let mut vm = Interpreter::new();
        let collator = vm.intl_collator_construct(&[]).unwrap();
        for _ in 0..4 {
            for (left, right) in [("a", "ä"), ("ä", "a"), ("a", "a"), ("B", "a")] {
                let first = vm_locale_compare_default_str(left, right).unwrap();
                let again = vm_locale_compare_default_str(left, right).unwrap();
                assert_eq!(first, again, "cache changed the ordering for {left:?} vs {right:?}");
                assert_eq!(first, object_path_order(&mut vm, &collator, left, right));
                let reverse = vm_locale_compare_default_str(right, left).unwrap();
                assert_eq!(reverse, first.reverse(), "ordering not antisymmetric");
            }
        }
    }

    /// `ToIntegerOrInfinity` + ToLength clamp for an `includes`/`startsWith`/
    /// `endsWith` position: `undefined` keeps the method default, NaN and
    /// negative clamp to +0, +∞ to the length, −∞ to +0, and a fraction
    /// truncates. A Symbol is §7.1.4's catchable TypeError.
    #[test]
    fn position_conversion_clamps_and_fails_closed() {
        let vm = Interpreter::new();
        let len = 5;
        let position = |value: &Value| vm.compat_string_position(value, len, 0);
        assert_eq!(position(&Value::Undefined).unwrap(), 0);
        assert_eq!(position(&Value::Number(f64::NAN)).unwrap(), 0);
        assert_eq!(position(&Value::Number(-1.0)).unwrap(), 0);
        assert_eq!(position(&Value::Number(f64::INFINITY)).unwrap(), len);
        assert_eq!(position(&Value::Number(f64::NEG_INFINITY)).unwrap(), 0);
        assert_eq!(position(&Value::Number(1.9)).unwrap(), 1);
        assert_eq!(position(&Value::Int(3)).unwrap(), 3);
        assert_eq!(position(&Value::String("2".into())).unwrap(), 2);
        assert_eq!(position(&Value::Null).unwrap(), 0);
        assert!(position(&Value::Symbol(1)).is_err());
    }
}

impl Interpreter {
    /// ES §7.1.4 `ToNumber` for a String-method index/count argument.
    ///
    /// # Why this is a method and not a free function
    ///
    /// A BigInt is a *primitive* (§6.1.6.2) that this VM carries as a heap
    /// object, so the heap is needed to recognise it. Recognising it matters:
    /// §7.1.4 step 2 makes `ToNumber(BigInt)` an abrupt completion
    /// (`TypeError: Cannot convert a BigInt value to a number`), and node
    /// raises exactly that. A helper that instead answered "this needs a
    /// continuation" handed the driver an internal `Err`, which terminated
    /// the process — `try { "abc".repeat(1n) } catch (e) {}` killed the VM
    /// while node caught a TypeError and carried on.
    ///
    /// # Ordinary objects
    ///
    /// An object argument whose `ToPrimitive` is a *guest call* is parked by
    /// the builtin dispatcher on `ReflectContinuation::Key`
    /// (`StringIndex…`, `StringSubstrToNumber…`, `«InstantRoundNumber»`)
    /// **before** any of these helpers run, so `@@toPrimitive`/`valueOf`/
    /// `toString` have already executed and only their primitive result
    /// arrives here. Nothing in this file executes guest code. If an object
    /// still reaches this point it is the §7.1.1 step-5 exhaustion (or an
    /// unpatched primitive wrapper, which is unwrapped inline below), and the
    /// spec's answer is a *catchable* `TypeError` — never a fatal escape.
    ///
    /// Every arm returns either a number or a JS error-kind prefixed message
    /// (`vm::helpers::js_exception` turns the latter into a real, catchable
    /// error object), so no index/count conversion can end the process.
    pub(crate) fn vm_string_arg_number(&self, value: &Value) -> Result<f64, String> {
        // ToNumber(BigInt) is the §7.1.4 abrupt completion. The box never
        // runs ToPrimitive: node does not consult a patched
        // `BigInt.prototype.valueOf` for it either.
        if crate::vm::coerce::is_bigint_box(&self.heap, value) {
            return Err("TypeError: Cannot convert a BigInt value to a number".into());
        }
        if let Some(result) = crate::runtime::coercion::primitive_to_number(value) {
            // Int/Float/Number/Bool/Null/Undefined/String/Utf16String, and
            // Symbol → the spec's §7.1.4 TypeError.
            return result;
        }
        // `new Number(2)` / `new String("2")` / `new Boolean(true)`: the
        // wrapped primitive is the `valueOf` answer with no observable call
        // while the prototype is unpatched. Unwrap through the **heap's**
        // registry — the legacy global one keys on arena-local object ids.
        if let Some(primitive) = crate::vm::helpers::wrapper_prim(Some(&self.heap), value) {
            return self.vm_string_arg_number(&primitive);
        }
        match value {
            // A function's ToPrimitive (number hint) is its own source text,
            // which never parses as a number: NaN is exact, not a guess.
            Value::Closure { .. } | Value::BuiltinMethod { .. } => Ok(f64::NAN),
            // Unreachable behind `CheckTDZ`, but never a panic and never a
            // silently fabricated index.
            Value::TdzSentinel => {
                Err("ReferenceError: Cannot access uninitialized variable".into())
            }
            // ES §7.1.1 step 5: OrdinaryToPrimitive exhausted its method pair.
            _ => Err("TypeError: Cannot convert object to primitive value".into()),
        }
    }

    /// ES §7.1.5 `ToIntegerOrInfinity`: `ToNumber`, then NaN → +0, else
    /// truncate toward zero (which leaves ±∞ alone).
    pub(crate) fn vm_string_arg_integer(&self, value: &Value) -> Result<f64, String> {
        let number = self.vm_string_arg_number(value)?;
        Ok(if number.is_nan() { 0.0 } else { number.trunc() })
    }

    fn compat_string_units(&self, value: &Value) -> Result<Vec<u16>, String> {
        // Every arm reserves without aborting: the size here is the guest's.
        if let Some(digits) = crate::vm::helpers::bigint_digits(&self.heap, value) {
            return units_from_str(digits);
        }
        match value {
            Value::String(s) => units_from_str(s.as_str()),
            Value::Utf16String(u) => try_copy_units(u),
            Value::Symbol(_) => Err("TypeError: Cannot convert a Symbol value to a string".into()),
            Value::Object(_) | Value::BuiltinMethod { .. } | Value::Closure { .. } | Value::TdzSentinel =>
                Err("TypeError: String conversion requires a continuation".into()),
            other => units_from_str(&crate::vm::helpers::render(other)),
        }
    }

    fn compat_string_position(&self, value: &Value, len: usize, default: usize) -> Result<usize, String> {
        if matches!(value, Value::Undefined) { return Ok(default); }
        // ToIntegerOrInfinity + ToLength clamp: NaN → +0, negative → +0,
        // +∞ → len, −∞ → +0, else min(trunc(n), len). A BigInt or Symbol is a
        // catchable TypeError from `vm_string_arg_integer`, never a fatal Err.
        let num = self.vm_string_arg_integer(value)?;
        if num < 0.0 { return Ok(0); }
        if num.is_infinite() { return Ok(len); }
        Ok((num.min(len as f64)) as usize)
    }

    pub(crate) fn vm_ported_string_method(
        &mut self,
        method: &str,
        receiver: Value,
        argv: &[Value],
    ) -> Result<Value, String> {
        if matches!(receiver, Value::Null | Value::Undefined) {
            return Err("TypeError: String method receiver cannot be nullish".into());
        }
        // Observable IsRegExp, string coercion and position evaluation are
        // handled by the ported effect continuation. Only well-formed
        // primitive Strings can use the allocation-free UTF-8 checks.
        if matches!(method,"String.includes"|"String.startsWith"|"String.endsWith") {
            if let (Value::String(haystack),Some(Value::String(needle)))=
                (&receiver,argv.first()) {
                let default=if method=="String.endsWith"{usize::MAX}else{0};
                let pos=self.compat_string_position(
                    argv.get(1).unwrap_or(&Value::Undefined),usize::MAX,default)?;
                let result=match method {
                    "String.includes"=>crate::runtime::string::utf8_contains_units(haystack,needle,pos),
                    "String.startsWith"=>crate::runtime::string::utf8_starts_with_units(haystack,needle,pos),
                    _=>crate::runtime::string::utf8_ends_with_units(haystack,needle,pos),
                };
                return Ok(Value::Bool(result));
            }
        }
        // Canonical String-only operations avoid constructing a temporary
        // UTF-16 buffer. All observable argument coercions have already run
        // through the string effect continuation before this method.
        if method=="String.concat" {
            if let Value::String(base)=&receiver {
                if argv.iter().all(|arg|matches!(arg,Value::String(_))) {
                    if argv.is_empty(){return Ok(Value::String(base.clone()));}
                    // Exact UTF-16 code-unit length check, O(1) per operand:
                    // `len_units` is the cached unit count for a rope and the
                    // storage length for a flat string, so the bound is exact
                    // and nothing is flattened. (The previous form compared
                    // UTF-8 byte lengths as a lower-bound proxy, which would
                    // have forced a flatten of a rope receiver on every call.)
                    let mut units=base.len_units();
                    for arg in argv {
                        let Value::String(part)=arg else{unreachable!()};
                        units=units.checked_add(part.len_units())
                            .ok_or(TOO_LONG)?;
                        if units>MAX_VM_STRING_UNITS {
                            return Err(TOO_LONG.into());
                        }
                    }
                    // Build the result lazily: `SharedString::concat` returns a
                    // rope node (O(1), sharing the operands) past the small-string
                    // threshold and an eager copy below it, so building a long
                    // chain no longer re-copies the running prefix on every call.
                    // The rope is byte-identical to the eager copy for every
                    // code-unit sequence (it flattens to the same text).
                    let mut acc = base.clone();
                    for arg in argv {
                        let Value::String(part)=arg else{unreachable!()};
                        acc = acc.concat(part);
                    }
                    return Ok(Value::String(acc));
                }
            }
        }
        if method=="String.repeat" {
            if let Value::String(base)=&receiver {
                let count=argv.first().unwrap_or(&Value::Undefined);
                let number=self.vm_string_arg_integer(count)?;
                if number<0.0||number.is_infinite() {
                    return Err("RangeError: invalid repeat count".into());
                }
                let n=number as usize;
                // node's limit is on the RESULT's code-unit length
                // (`String::kMaxLength`), independent of the encoding, so the
                // exact bound is `units * n <= MAX_VM_STRING_UNITS`.
                let units=vm_str_len(base) as usize;
                if n>0&&units>MAX_VM_STRING_UNITS/n {
                    return Err("RangeError: Invalid string length".into());
                }
                return Ok(Value::String(repeat_utf8(base.as_str(),n)?.into()));
            }
        }
        // ASCII is fixed under all four Unicode normalization forms.
        // The observable argument ToString continuation has already run;
        // invalid forms must still reach the generic validation.
        if method=="String.normalize" {
            if matches!(&receiver,Value::String(t) if t.is_ascii()) {
                let form=argv.first().unwrap_or(&Value::Undefined);
                if matches!(form,Value::Undefined)
                    || matches!(form,Value::String(f)
                        if matches!(f.as_str(),"NFC"|"NFD"|"NFKC"|"NFKD"))
                {
                    // ASCII is fixed under all four forms, so the receiver is
                    // its own normalization — returned as-is rather than copied
                    // (a guest-sized copy would be an aborting allocation).
                    return Ok(receiver);
                }
            }
        }
        // Locale-sensitive case conversion is deliberately excluded;
        // for example Turkish locale rules change ASCII 'I'.
        if matches!(method,"String.toLowerCase"|"String.toUpperCase") {
            if let Value::String(text)=&receiver {
                if text.is_ascii() {
                    // ASCII case mapping is byte-for-byte and 1:1, so the
                    // result length is known: reserve it once instead of
                    // `to_ascii_lowercase`'s aborting allocation.
                    let lower=method=="String.toLowerCase";
                    let mut out=String::new();
                    out.try_reserve_exact(text.len())
                        .map_err(|_|TOO_LONG.to_string())?;
                    for &b in text.as_bytes() {
                        out.push(char::from(if lower {
                            b.to_ascii_lowercase()
                        }else{
                            b.to_ascii_uppercase()
                        }));
                    }
                    return Ok(Value::String(out.into()));
                }
            }
        }
        // Nonempty, well-formed primitive separators can split UTF-8
        // directly: valid Unicode matches cannot begin inside a surrogate.
        // Preserve ToUint32 and VM array creation; Object/RegExp, empty
        // separators, and lone-surrogate strings use the lossless generic path.
        if method=="String.split" {
            if let (Value::String(text),Some(Value::String(separator)))=
                (&receiver,argv.first()) {
                if !separator.is_empty() {
                    let limit=match argv.get(1) {
                        None|Some(Value::Undefined)=>u32::MAX,
                        Some(arg)=>{
                            let n=self.vm_string_arg_integer(arg)?;
                            crate::runtime::number::to_int32(n) as u32
                        }
                    } as usize;
                    if limit==0{return self.vm_array_from_values(Vec::new());}
                    let mut parts:Vec<Value>=Vec::new();
                    for piece in text.split(separator.as_str()).take(limit) {
                        try_push_value(&mut parts,
                            Value::String(try_copy_str(piece)?.into()))?;
                    }
                    return self.vm_array_from_values(parts);
                }
            }
        }
        // Only primitive well-formed Strings with nonempty literal searches
        // and position-independent replacement templates may bypass UTF-16.
        // String.replace/replaceAll observable @@replace and coercion have
        // already completed in the VM effect continuation.
        if matches!(method,"String.replace"|"String.replaceAll") {
            if let (Value::String(text),Some(Value::String(needle)),
                Some(Value::String(replacement)))=
                    (&receiver,argv.first(),argv.get(1)) {
                if !needle.is_empty() {
                    let all=method=="String.replaceAll";
                    let source_units=vm_str_len(text) as usize;
                    let needle_units=vm_str_len(needle) as usize;
                    if let Some(expanded)=vm_string_fixed_substitution(replacement,needle) {
                    let replacement_units=vm_str_len(expanded.as_ref()) as usize;
                    // Growth only happens while the replacement is wider
                    // than the needle, and a single replacement needs no
                    // occurrence scan at all: neither case warrants the
                    // extra pass the size bound used to force.
                    let hits=if !all {usize::from(text.contains(needle.as_str()))}
                        else if replacement_units>needle_units {text.match_indices(needle.as_str()).count()}
                        else {0};
                    if hits==0 && !all {return Ok(Value::String(text.clone().into()));}
                    let target_units=source_units
                        .checked_sub(needle_units.checked_mul(hits)
                            .ok_or(TOO_LONG)?)
                        .and_then(|v|replacement_units.checked_mul(hits)
                            .and_then(|n|v.checked_add(n)))
                        .ok_or(TOO_LONG)?;
                    vm_string_size_check(target_units)?;
                    // `str::replace`/`str::replacen` grow their `String` with
                    // the aborting allocator. The exact result length is known
                    // here, so it is reserved once and the pieces are copied
                    // into it: same non-overlapping left-to-right replacement,
                    // but an out-of-memory result is a catchable RangeError.
                    // When the replacement is not wider than the needle
                    // (`hits==0`) the result only shrinks, so the source byte
                    // length is an upper bound.
                    let reserve_bytes=if hits==0{text.len()}
                        else{text.len()
                            .saturating_sub(needle.len().saturating_mul(hits))
                            .saturating_add(expanded.len().saturating_mul(hits))};
                    let mut output=String::new();
                    output.try_reserve_exact(reserve_bytes)
                        .map_err(|_|TOO_LONG.to_string())?;
                    let mut cursor=0usize;
                    for (at,_) in text.match_indices(needle.as_str()) {
                        output.push_str(&text[cursor..at]);
                        output.push_str(expanded.as_ref());
                        cursor=at+needle.len();
                        if !all {break;}
                    }
                    output.push_str(&text[cursor..]);
                    return Ok(Value::String(output.into()));
                    }
                }
            }
        }
        let input = self.compat_string_units(&receiver)?;
        match method {
            "String.concat" => {
                let mut result=input;
                for arg in argv {
                    let units=self.compat_string_units(arg)?;
                    let size=result.len().checked_add(units.len()).ok_or(TOO_LONG)?;
                    if size > MAX_VM_STRING_UNITS {
                        return Err(TOO_LONG.into());
                    }
                    // The bound is exact, so the append only needs a
                    // non-aborting reservation for the grown buffer.
                    try_extend_units(&mut result,&units)?;
                }
                Ok(Value::from_utf16_units(result))
            }
            "String.split" => {
                let separator=argv.first().unwrap_or(&Value::Undefined);
                // @@split is looked up before separator ToString. Do not turn
                // RegExp or custom symbol hooks into a literal string match.
                if self.reflect_object(separator) {
                    return Err("TypeError: String.prototype.split separator requires a continuation".into());
                }
                let limit=match argv.get(1) {
                    None | Some(Value::Undefined) => u32::MAX,
                    Some(arg) => {
                        let n=self.vm_string_arg_integer(arg)?;
                        crate::runtime::number::to_int32(n) as u32
                    }
                } as usize;
                if limit==0 { return self.vm_array_from_values(Vec::new()); }
                if matches!(separator,Value::Undefined) {
                    return self.vm_array_from_values(vec![Value::from_utf16_units(input)]);
                }
                let needle=self.compat_string_units(separator)?;
                // One output value per piece: the result vector and every
                // piece are reserved without the aborting allocator, so a
                // `split("")` of a huge subject is a catchable RangeError
                // rather than a process kill.
                let mut parts:Vec<Value>=Vec::new();
                if needle.is_empty() {
                    for &code_unit in input.iter().take(limit) {
                        try_push_value(&mut parts,Value::from_utf16_units(vec![code_unit]))?;
                    }
                } else {
                    let mut cursor=0;
                    while cursor<=input.len() {
                        let Some(at)=crate::runtime::string::search(&input,&needle,cursor,false)
                            else {break};
                        try_push_value(&mut parts,Value::from_utf16_units(
                            try_copy_units(&input[cursor..at])?))?;
                        if parts.len()==limit { return self.vm_array_from_values(parts); }
                        cursor=at+needle.len();
                    }
                    try_push_value(&mut parts,Value::from_utf16_units(
                        try_copy_units(&input[cursor..])?))?;
                }
                self.vm_array_from_values(parts)
            }
            "String.replace" | "String.replaceAll" => {
                let search=argv.first().unwrap_or(&Value::Undefined);
                // RegExp flags, @@replace, and callable replacement are
                // observable. They must use guest-call continuation, never
                // this intentionally non-calling string/string algorithm.
                if self.reflect_object(search) {
                    return Err("TypeError: String.prototype.replace search requires a continuation".into());
                }
                let needle=self.compat_string_units(search)?;
                let all=method=="String.replaceAll";
                let replacement=argv.get(1).unwrap_or(&Value::Undefined);
                if self.reflect_object(replacement) {
                    return Err("TypeError: String.prototype.replace replacement requires a continuation".into());
                }
                let text=self.compat_string_units(replacement)?;
                // One pass, no materialized match-position vector:
                // `replaceAll("")` has one position per code unit, so a
                // `Vec<usize>` of them would reach gigabytes on a huge subject.
                // Every append reserves without aborting and the running total
                // is bounded by node's `String::kMaxLength`, so an
                // over-long result is a catchable RangeError.
                let mut output:Vec<u16>=Vec::new();
                try_reserve_units(&mut output,input.len())?;
                let mut cursor=0usize;
                let mut hits=0usize;
                if needle.is_empty() {
                    let positions=if all{input.len()+1}else{1};
                    for at in 0..positions {
                        try_extend_units(&mut output,&input[cursor..at])?;
                        let rest=input.len().saturating_sub(at);
                        let budget=MAX_VM_STRING_UNITS
                            .saturating_sub(output.len())
                            .saturating_sub(rest);
                        let expanded=vm_string_substitution(
                            &text,&needle,&input,at,budget)?;
                        try_extend_units(&mut output,&expanded)?;
                        cursor=at;
                        hits+=1;
                    }
                } else {
                    while let Some(at)=crate::runtime::string::search(
                        &input,&needle,cursor,false
                    ) {
                        try_extend_units(&mut output,&input[cursor..at])?;
                        let rest=input.len().saturating_sub(at+needle.len());
                        let budget=MAX_VM_STRING_UNITS
                            .saturating_sub(output.len())
                            .saturating_sub(rest);
                        let expanded=vm_string_substitution(
                            &text,&needle,&input,at,budget)?;
                        try_extend_units(&mut output,&expanded)?;
                        cursor=at+needle.len();
                        hits+=1;
                        if !all {break;}
                    }
                }
                if hits==0 { return Ok(Value::from_utf16_units(input)); }
                vm_string_size_check(
                    output.len().saturating_add(input.len().saturating_sub(cursor)))?;
                try_extend_units(&mut output,&input[cursor..])?;
                Ok(Value::from_utf16_units(output))
            }
            "String.normalize" => {
                let form=match argv.first() {
                    None | Some(Value::Undefined) => "NFC".to_string(),
                    Some(arg) => {
                        let units=self.compat_string_units(arg)?;
                        String::from_utf16(&units).unwrap_or_else(|_|String::from("\u{FFFD}"))
                    }
                };
                if !matches!(form.as_str(),"NFC"|"NFD"|"NFKC"|"NFKD") {
                    return Err("RangeError: The normalization form should be one of NFC, NFD, NFKC, NFKD.".into());
                }
                Ok(Value::from_utf16_units(vm_string_unicode_map(&input,&form)?))
            }
            "String.includes" | "String.startsWith" | "String.endsWith" => {
                let search = argv.first().unwrap_or(&Value::Undefined);
                // ES IsRegExp consults @@match, and may invoke guest getters.
                // In particular, a RegExp cannot be treated as an ordinary
                // string argument even if its textual pattern would match.
                if self.reflect_object(search) {
                    // Respect the observable @@match value first; only use
                    // internal RegExp slots when @@match is undefined.
                    let key=Value::Symbol(crate::runtime::symbol::well_known_symbol("match")
                        .expect("known symbol"));
                    let outcome=self.vm_get_prop_or_accessor(search.clone(),key)?;
                    match outcome {
                        crate::vm::ops_classes::PropOutcome::Getter(..)=>
                            return Err("TypeError: String search @@match lookup requires a continuation".into()),
                        crate::vm::ops_classes::PropOutcome::Value(value)=>{
                            let is_regexp=if matches!(value,Value::Undefined){
                                matches!(search,Value::Object(o) if self.regexp_slots.contains_key(&o.0))
                            }else{crate::vm::helpers::to_boolean_heap(&self.heap,&value)};
                            if is_regexp {
                                return Err("TypeError: RegExp String search argument".into());
                            }
                        }
                    }
                    return Err("TypeError: String search argument conversion requires a continuation".into());
                }
                let needle=self.compat_string_units(search)?;
                let raw_position=argv.get(1).unwrap_or(&Value::Undefined);
                let pos=self.compat_string_position(
                    raw_position,input.len(), if method=="String.endsWith" { input.len() } else { 0 }
                )?;
                let found = match method {
                    "String.startsWith" => input.get(pos..).is_some_and(|tail|tail.starts_with(&needle)),
                    "String.endsWith" => pos >= needle.len()
                        && input.get(pos-needle.len()..pos).is_some_and(|s|s==needle.as_slice()),
                    _ => crate::runtime::string::search(&input,&needle,pos,false).is_some(),
                };
                Ok(Value::Bool(found))
            }
            "String.repeat" => {
                let count=argv.first().unwrap_or(&Value::Undefined);
                let n=self.vm_string_arg_integer(count)?;
                if n < 0.0 || n.is_infinite() {
                    return Err("RangeError: invalid repeat count".into());
                }
                let n=n as usize;
                if n>0 && input.len()>MAX_VM_STRING_UNITS/n {
                    return Err("RangeError: Invalid string length".into());
                }
                Ok(Value::from_utf16_units(repeat_units(&input,n)?))
            }
            "String.toLowerCase" | "String.toUpperCase"
            | "String.toLocaleLowerCase" | "String.toLocaleUpperCase" => {
                let upper=method.ends_with("UpperCase");
                if !method.starts_with("String.toLocale") {
                    return Ok(Value::from_utf16_units(vm_string_unicode_map(
                        &input,if upper{"upper"}else{"lower"})?));
                }
                // String locale case mapping is locale-sensitive, unlike the
                // root Unicode casing used by toLowerCase(). Migrate the
                // established reference interpreter's ICU4X algorithm,
                // retaining UTF-16 lone surrogate code units verbatim.
                let mut tags=Vec::new();
                match argv.first().cloned().unwrap_or(Value::Undefined){
                    Value::Undefined=>{},
                    Value::String(tag)=>tags.push(tag),
                    Value::Utf16String(units)=>tags.push(String::from_utf16(&units)
                        .map_err(|_|"RangeError: ill-formed locale tag")?.into()),
                    Value::Object(o) if crate::vm::helpers::is_array(&self.heap,o)
                            && !self.vm_is_proxy(&Value::Object(o))=>{
                        let length=self.vm_get_prop(Value::Object(o),Value::String("length".into()))?;
                        let n=crate::vm::helpers::to_number(&length)?;
                        if !n.is_finite() || n<0.0 || n>256.0 {
                            return Err("RangeError: locale list too long".into());
                        }
                        for i in 0..n as usize {
                            let value=match self.vm_get_prop_or_accessor(
                                Value::Object(o),Value::String(i.to_string().into()))?{
                                crate::vm::ops_classes::PropOutcome::Value(v)=>v,
                                _=>return Err("TypeError: locale array accessor requires VM continuation".into()),
                            };
                            match value {
                                Value::String(tag)=>tags.push(tag),
                                Value::Utf16String(u)=>tags.push(String::from_utf16(&u)
                                    .map_err(|_|"RangeError: ill-formed locale tag")?.into()),
                                _=>return Err("TypeError: locale list must contain strings".into()),
                            }
                        }
                    }
                    Value::Null=>return Err("TypeError: locale list cannot be null".into()),
                    // CanonicalizeLocaleList's ToObject + `length` read for a
                    // non-array object. node answers a plain object with no
                    // observable `length` as an EMPTY locale list (the default
                    // locale is used), so only an object whose `length` really
                    // has to run guest code is refused.
                    Value::Object(o)=>{
                        let length=match self.vm_get_prop_or_accessor(
                            Value::Object(o),Value::String("length".into()))?{
                            crate::vm::ops_classes::PropOutcome::Value(v)=>v,
                            crate::vm::ops_classes::PropOutcome::Getter(..)=>
                                return Err("TypeError: locale list requires a continuation".into()),
                        };
                        if !matches!(length,Value::Undefined){
                            let n=crate::vm::helpers::to_number(&length)?;
                            if !n.is_finite() || n<0.0 || n>256.0 {
                                return Err("RangeError: locale list too long".into());
                            }
                            if n!=0.0 {
                                // Enumerating indices of a non-array object is
                                // observable; the resumable Intl path owns it.
                                return Err("TypeError: locale list requires a continuation".into());
                            }
                        }
                    }
                    _=>return Err("TypeError: invalid Intl locale list".into()),
                }
                // Canonicalize *all* requested locale identifiers before
                // selecting the first, even if a later locale is invalid.
                let mut locale_id=None;
                for tag in &tags {
                    let locale=crate::runtime::intl::parse(tag)?;
                    if locale_id.is_none(){locale_id=Some(locale.id);}
                }
                let locale=locale_id.unwrap_or_else(||
                    "en-US".parse::<icu_locale::LanguageIdentifier>()
                        .expect("known valid default locale"));
                let mapper=icu_casemap::CaseMapper::new();
                // Guest-sized buffers, reserved without the aborting
                // allocator: the UTF-8 run is at most 3 bytes per code unit
                // and every result append reserves through `try_reserve`.
                let mut result:Vec<u16>=Vec::new();
                try_reserve_units(&mut result,input.len())?;
                let mut run=String::new();
                run.try_reserve_exact(input.len().saturating_mul(3))
                    .map_err(|_|TOO_LONG.to_string())?;
                for c in char::decode_utf16(input.iter().copied()) {
                    match c {
                        Ok(c)=>run.push(c),
                        Err(e)=>{
                            let mapped=if upper{
                                mapper.uppercase_to_string(&run,&locale).into_owned()
                            }else{mapper.lowercase_to_string(&run,&locale).into_owned()};
                            try_extend_utf8(&mut result,&mapped)?;
                            run.clear();
                            try_push_unit(&mut result,e.unpaired_surrogate())?;
                        }
                    }
                }
                let mapped=if upper{
                    mapper.uppercase_to_string(&run,&locale).into_owned()
                }else{mapper.lowercase_to_string(&run,&locale).into_owned()};
                try_extend_utf8(&mut result,&mapped)?;
                vm_string_size_check(result.len())?;
                Ok(Value::from_utf16_units(result))
            }
            _ => Err(format!("TypeError: String method {method} is not supported by this path")),
        }
    }
}
