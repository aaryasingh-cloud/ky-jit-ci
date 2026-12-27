//! Canonical flag ordering and source rendering from the reference interpreter.
/// Canonical flag order. `RegExp.prototype.flags` rebuilds the string from
/// the eight boolean accessors, so the result is always in this order no
/// matter what order the flags were written in (`new RegExp("", "yusmigd")
/// .flags === "dgimsuy"` — `return-order.js`). `u` and `v` are mutually
/// exclusive, so at most one of them ever appears.
pub fn canonical_regexp_flags(fl: &str) -> String {
    let mut out = String::new();
    for code in ['d', 'g', 'i', 'm', 's', 'u', 'v', 'y'] {
        if fl.contains(code) {
            out.push(code);
        }
    }
    out
}

/// RegExp.prototype.toString joins observable source/flags as UTF-16
/// code units, including unpaired surrogates, without normalizing either.
pub fn regexp_to_string_units(source:&[u16],flags:&[u16])->Vec<u16>{
    let mut out=Vec::with_capacity(source.len().saturating_add(flags.len()).saturating_add(2));
    out.push(0x002f);
    out.extend_from_slice(source);
    out.push(0x002f);
    out.extend_from_slice(flags);
    out
}

/// Escape the characters that must not appear literally in a `/…/` literal or
/// that would break source round-tripping: `/`, LF, CR, LS and PS. Everything
/// else (including TAB, VT, FF and NUL) is emitted verbatim, matching V8.
pub fn escape_regexp_source(s:&str)->String{
    // Preserve the common no-escaping fast path.
    if !s.contains(['/', '\n','\r','\u{2028}','\u{2029}']){return s.to_owned();}
    String::from_utf16(&escape_regexp_source_units(&s.encode_utf16().collect::<Vec<_>>())).expect("valid scalar pattern")
}
pub fn escape_regexp_source_units(units:&[u16])->Vec<u16>{
    let mut out=Vec::with_capacity(units.len());
    let mut escaped=false;let mut in_class=false;
    for &u in units{
        match u{
            0x5c=>{out.push(u);escaped=!escaped;continue;},
            0x5b if !escaped=>{in_class=true;out.push(u);},
            0x5d if !escaped=>{in_class=false;out.push(u);},
            0x2f=>{if !escaped&&!in_class{out.push(0x5c);}out.push(u);},
            10|13|0x2028|0x2029=>{
                if !escaped{out.push(0x5c);}
                out.extend(match u{10=>"n",13=>"r",0x2028=>"u2028",_=>"u2029"}.encode_utf16());
            }
            _=>out.push(u),
        }
        escaped=false;
    }
    out
}

/// Validate flags before canonicalization; duplicates and u+v are invalid.
///
/// node v22.24.0 reports all three failures with one text —
/// `Invalid flags supplied to RegExp constructor '<flags>'` — so this answers
/// that exact sentence rather than three engine-specific ones. The *kind*
/// (SyntaxError) and the trigger set are unchanged: only a flag letter outside
/// `dgimsuvy`, a repeated letter, or `u` together with `v`.
pub fn validate_flags(fl: &str) -> Result<String,String> {
    let invalid=||format!("SyntaxError: Invalid flags supplied to RegExp constructor '{fl}'");
    let mut seen=0u16;
    for c in fl.chars() {
        let i="dgimsuvy".find(c).ok_or_else(invalid)?;
        let bit=1u16<<i;
        if seen&bit!=0 {return Err(invalid());}
        seen|=bit;
    }
    if fl.contains('u')&&fl.contains('v'){return Err(invalid());}
    Ok(canonical_regexp_flags(fl))
}
/// RegExp.escape accepts already-validated UTF-16 code units.
pub fn regexp_escape(units: &[u16]) -> String {
        let mut out=String::new();
        let mut first=true;
        for c in char::decode_utf16(units.iter().copied()){
            let c=match c{Ok(c)=>c,Err(e)=>{push_hex_escape(&mut out,e.unpaired_surrogate()as u32);first=false;continue;}};
            let cp = c as u32;
            if matches!(
                c,
                '^' | '$' | '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{'
                    | '}' | '|'
            ) || cp == 0x2F
            {
                out.push('\\');
                out.push(c);
            } else if matches!(cp, 0x09 | 0x0A | 0x0B | 0x0C | 0x0D) {
                out.push_str(match cp {
                    0x09 => "\\t",
                    0x0A => "\\n",
                    0x0B => "\\v",
                    0x0C => "\\f",
                    _ => "\\r",
                });
            } else if cp < 0x80 && !(c.is_ascii_alphanumeric() || c == '_') {
                push_hex_escape(&mut out, cp);
            } else if is_white_space_or_line_terminator(cp) {
                push_hex_escape(&mut out, cp);
            } else if first && cp < 0x80 && c.is_ascii_alphanumeric() {
                push_hex_escape(&mut out, cp);
            } else {
                out.push(c);
            }
            first = false;
        }
    out
}

/// `\xHH` for code points ≤ 0xFF, `\uHHHH` above that (lowercase hex, the
/// form V8 emits).
fn push_hex_escape(out: &mut String, cp: u32) {
    if cp <= 0xFF {
        out.push_str(&format!("\\x{cp:02x}"));
    } else {
        out.push_str(&format!("\\u{cp:04x}"));
    }
}

/// WhiteSpace (TAB/VT/FF are handled by their two-character escapes, so they
/// are absent here) plus LineTerminator, plus the surrogate range which the
/// spec also escapes.
fn is_white_space_or_line_terminator(cp: u32) -> bool {
    matches!(
        cp,
        0x20 | 0xA0 | 0xFEFF | 0x1680 | 0x202F | 0x205F | 0x3000 | 0x2028 | 0x2029
    ) || matches!(cp, 0x2000..=0x200A)
        || matches!(cp, 0xD800..=0xDFFF)
}

#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn escaped_pattern_units() {
   let esc=|s:&str|regexp_escape(&s.encode_utf16().collect::<Vec<_>>());
   assert_eq!(esc("a.b/c"),r"\x61\.b\/c");
   assert_eq!(esc("-_"),r"\x2d_");
   assert_eq!(esc("😀"),"😀");
   assert_eq!(esc("\n\u{2028}"),r"\n\u2028");
   assert_eq!(regexp_escape(&[0xd800,0x61,0xdc00]),r"\ud800a\udc00");
 }
 #[test] fn flag_validation() {
   assert_eq!(validate_flags("ygd").unwrap(),"dgy");
   assert!(validate_flags("gg").is_err());
   assert!(validate_flags("uv").is_err());
   assert_eq!(validate_flags("v").unwrap(),"v");
   assert_eq!(escape_regexp_source("[/]"),"[/]");
   assert_eq!(escape_regexp_source(r"\/"),r"\/");
 }
}

// Staged extraction of reference observable RegExp flag and empty-match
// protocols. All Get/ToBoolean/Set calls are owned by the backend.
const READS: [(&str, char, usize); 8] = [
    ("hasIndices", 'd', 0),
    ("global", 'g', 1),
    ("ignoreCase", 'i', 2),
    ("multiline", 'm', 3),
    ("dotAll", 's', 4),
    ("unicode", 'u', 5),
    ("sticky", 'y', 7),
    ("unicodeSets", 'v', 6),
];

#[derive(Default, Debug)]
pub struct FlagsGetter {
    next: usize,
    set: [bool; 8],
}
impl FlagsGetter {
    pub fn request(&self) -> Option<&'static str> {
        READS.get(self.next).map(|x| x.0)
    }
    pub fn accept(&mut self, truth: bool) -> Result<(), String> {
        let (_, _, slot) = READS
            .get(self.next)
            .ok_or("InternalError: flags getter already complete")?;
        self.set[*slot] = truth;
        self.next += 1;
        Ok(())
    }
    pub fn finish(self) -> Result<String, String> {
        if self.next != READS.len() {
            return Err("InternalError: incomplete flags getter".into());
        }
        Ok("dgimsuvy"
            .chars()
            .zip(self.set)
            .filter_map(|(c, b)| b.then_some(c))
            .collect())
    }
}
/// Reference adapter preserves exact error values and does not read ahead.
pub fn flags_with<E: From<String>>(
    mut get_bool: impl FnMut(&str) -> Result<bool, E>,
) -> Result<String, E> {
    let mut state = FlagsGetter::default();
    while let Some(key) = state.request() {
        state.accept(get_bool(key)?)?;
    }
    Ok(state.finish()?)
}
/// AdvanceStringIndex after ToLength. Do not clamp at end of input.
/// A valid JS ToLength result is <= 2^53-1.
pub fn advance_string_index(s: &[u16], index: u64, unicode: bool) -> Result<u64, String> {
    if index > 9_007_199_254_740_991 {
        return Err("InternalError: invalid ToLength input".into());
    }
    let paired = unicode
        && usize::try_from(index).ok().is_some_and(|i| {
            s.get(i).is_some_and(|x| (0xd800..=0xdbff).contains(x))
                && i.checked_add(1)
                    .and_then(|j| s.get(j))
                    .is_some_and(|x| (0xdc00..=0xdfff).contains(x))
        });
    Ok(index + if paired { 2 } else { 1 })
}
#[cfg(test)]
mod observable_protocol_tests {
    use super::*;
    #[test]
    fn reads_and_output_have_different_orders() {
        let mut trace = Vec::new();
        let flags = flags_with::<String>(|k| {
            trace.push(k.to_owned());
            Ok(true)
        })
        .unwrap();
        assert_eq!(
            trace,
            [
                "hasIndices",
                "global",
                "ignoreCase",
                "multiline",
                "dotAll",
                "unicode",
                "sticky",
                "unicodeSets"
            ]
        );
        assert_eq!(flags, "dgimsuvy"); // getter permits both u and v on generic receiver
    }
    #[test]
    fn abrupt_completion_stops_exactly() {
        #[derive(Debug, PartialEq)]
        enum E {
            Guest(u64),
            Internal(String),
        }
        impl From<String> for E {
            fn from(s: String) -> Self {
                Self::Internal(s)
            }
        }
        let mut trace = Vec::new();
        let r = flags_with::<E>(|k| {
            trace.push(k.to_owned());
            if k == "multiline" {
                Err(E::Guest(17))
            } else {
                Ok(true)
            }
        });
        assert_eq!(r, Err(E::Guest(17)));
        assert_eq!(trace, ["hasIndices", "global", "ignoreCase", "multiline"]);
    }
    #[test]
    fn suspend_and_resume() {
        let mut s = FlagsGetter::default();
        for (i, (key, _, _)) in READS.iter().enumerate() {
            assert_eq!(s.request(), Some(*key));
            assert_eq!(s.request(), Some(*key));
            s.accept(i % 2 == 0).unwrap();
        }
        assert_eq!(s.request(), None);
        assert!(s.accept(true).is_err());
        assert_eq!(s.finish().unwrap(), "disy");
        assert!(FlagsGetter::default().finish().is_err());
    }
    #[test]
    fn advance_units_not_scalar_indices() {
        let s = [0xd83d, 0xde00, 0xd800, 0x61, 0xdc00];
        for (i, u, expected) in [
            (0, true, 2),
            (0, false, 1),
            (1, true, 2),
            (2, true, 3),
            (4, true, 5),
            (5, true, 6),
        ] {
            assert_eq!(advance_string_index(&s, i, u).unwrap(), expected);
        }
        assert_eq!(
            advance_string_index(&s, 9_007_199_254_740_991, true).unwrap(),
            9_007_199_254_740_992
        );
    }
}

use crate::runtime::regexp::{Match,Regex};
pub struct ExecPlan {
    pub matched: Option<Match>,
    pub last_index_write: Option<usize>,
}
#[derive(Default)]
pub struct ExecScratch {
    units: Vec<u32>,
    captures: Vec<Option<(usize, usize)>>,
}

/// `RegExpBuiltinExec`'s match step over a **pre-materialised** `u16 -> u32`
/// view of `subject`.
///
/// `view` must be exactly `subject` mapped through `u16 as u32` (same length,
/// same order) — the shape `crate::vm::ops_classes`'s identity-keyed subject
/// cache hands out. A global `exec`/`replace` loop attempts a match per match,
/// so re-widening the whole subject on every call is what makes it
/// quadratic/linear-per-match in the subject length; passing the view in makes
/// each attempt O(match) instead.
///
/// **Fail-closed on a view that is not this subject's widening**: the length
/// check below rejects it and the subject is re-widened through the original
/// path. This is mandatory, not an optimisation: `find_view_into` answers
/// `None` for a view whose length differs from the subject, so *trusting* a
/// stale view would turn a match into "no match" — a wrong answer.
pub fn plan_utf16_exec_view(
    rx: &Regex,
    subject: &[u16],
    view: &[u32],
    last_index: u64,
    advance: bool,
    scratch: &mut ExecScratch,
) -> Result<ExecPlan, String> {
    let writes = rx.flags.global || rx.flags.sticky;
    let start = if advance && writes { last_index } else { 0 };
    let matched = if start > subject.len() as u64 {
        None
    } else if view.len() == subject.len() {
        rx.find_view_into(
            subject,
            view,
            start as usize,
            rx.flags.sticky,
            &mut scratch.captures,
        )?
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

/// [`plan_utf16_exec_view`] without a hoisted view: the subject is widened by
/// the matcher itself, exactly as before. Kept as a `&[]` delegate so the two
/// paths can never drift and existing callers are untouched.
pub fn plan_utf16_exec(
    rx: &Regex,
    subject: &[u16],
    last_index: u64,
    advance: bool,
    scratch: &mut ExecScratch,
) -> Result<ExecPlan, String> {
    plan_utf16_exec_view(rx, subject, &[], last_index, advance, scratch)
}

thread_local! {
    /// The thread's reusable exec scratch buffers.
    ///
    /// It must outlive a single `exec` call: every iteration of
    /// `while (re.exec(s))` builds a fresh continuation state, so per-call
    /// buffers would still re-allocate and re-widen once per match. Holds only
    /// `Vec<u32>`/`Vec<Option<(usize,usize)>>` — no heap handles, no GC roots —
    /// so keeping it across a collection or a guest callback is safe.
    static EXEC_SCRATCH: std::cell::RefCell<ExecScratch> =
        std::cell::RefCell::new(ExecScratch::default());
}

/// [`plan_utf16_exec_view`] with the thread's reusable scratch buffers.
///
/// Re-entrancy: a guest `lastIndex` getter can call `exec` again while the
/// outer call is still borrowing the buffers (the borrow is released before
/// any guest code runs, but a *nested* plan can still find it taken). The
/// nested call gets a fresh scratch rather than an aliased buffer or a panic —
/// fail-closed, never shared state.
pub fn plan_utf16_exec_cached(
    rx: &Regex,
    subject: &[u16],
    view: &[u32],
    last_index: u64,
    advance: bool,
) -> Result<ExecPlan, String> {
    // `try_with` as well as `try_borrow_mut`: during thread-local teardown the
    // buffers are gone, and neither case may panic — both degrade to a fresh
    // scratch, which answers identically, only slower.
    let reused = EXEC_SCRATCH.try_with(|cell| match cell.try_borrow_mut() {
        Ok(mut scratch) => {
            Some(plan_utf16_exec_view(rx, subject, view, last_index, advance, &mut scratch))
        }
        Err(_) => None,
    });
    if let Ok(Some(plan)) = reused {
        return plan;
    }
    let mut fresh = ExecScratch::default();
    plan_utf16_exec_view(rx, subject, view, last_index, advance, &mut fresh)
}

#[cfg(test)]
mod exec_view_tests {
    use super::*;
    use crate::runtime::shared_string::SharedString;

    /// A plan is fully described by its match spans and the observable
    /// `lastIndex` write, so this is the whole comparison surface.
    fn summary(p: &ExecPlan) -> (Option<(usize, usize, Vec<Option<(usize, usize)>>, Vec<(String, usize)>)>, Option<usize>) {
        (
            p.matched
                .as_ref()
                .map(|m| (m.start, m.end, m.groups.clone(), m.names.clone())),
            p.last_index_write,
        )
    }

    /// Subject code units for the battery: flat, astral, ill-formed (lone
    /// surrogates) and a rope flattened through its cached buffer.
    fn subjects() -> Vec<Vec<u16>> {
        let mut rope = SharedString::from("");
        for i in 0..300usize {
            rope = rope.concat(&SharedString::from(&format!("{i:x}X,")));
        }
        vec![
            "abcXabcXabc".encode_utf16().collect(),
            "X".encode_utf16().collect(),
            "a\u{1F600}bX\u{1F600}c".encode_utf16().collect(),
            vec![0xd800u16, 0x58, 0x61, 0xdc00, 0x58],
            Vec::new(),
            rope.units().collect(),
        ]
    }

    fn patterns() -> Vec<(&'static str, &'static str)> {
        vec![
            ("X", "g"),
            ("X", "gy"),
            ("X", "y"),
            ("X", ""),
            ("(X)(a)", "g"),
            ("", "g"),
            ("a|X", "g"),
            ("(?<n>X)", "g"),
            ("(?<n>X)(?<m>a)?", "gu"),
            ("x", "gi"),
            ("\u{1F600}", "gu"),
            ("[\\s\\S]", "g"),
            ("^a", "gm"),
            ("X$", "gm"),
        ]
    }

    fn last_indices(len: usize) -> Vec<u64> {
        let mut v = vec![0u64, 1, 3, 9_007_199_254_740_991];
        v.push(len as u64);
        v.push(len as u64 + 1);
        if len > 2 {
            v.push((len / 2) as u64);
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    /// The hoisted-view plan is **exactly** the subject-widening plan: same
    /// match, same capture spans, same names, same `lastIndex` write — for
    /// flat/astral/ill-formed/rope subjects, sticky and not, unicode, captures,
    /// empty matches, and every interesting `lastIndex` (in range, at the end,
    /// past the end).
    #[test]
    fn view_plan_is_identical_to_subject_plan() {
        let mut checked = 0usize;
        let mut compiled_patterns = 0usize;
        for subject in subjects() {
            let view: Vec<u32> = subject.iter().map(|u| *u as u32).collect();
            for (pattern, flags) in patterns() {
                // A pattern this engine cannot parse is not this test's
                // subject; the count assert below keeps the battery honest.
                let Ok(rx) = Regex::compile(pattern, flags) else {
                    continue;
                };
                compiled_patterns += 1;
                for advance in [true, false] {
                    for last_index in last_indices(subject.len()) {
                        let mut a = ExecScratch::default();
                        let mut b = ExecScratch::default();
                        let plain =
                            plan_utf16_exec(&rx, &subject, last_index, advance, &mut a).unwrap();
                        let hoisted =
                            plan_utf16_exec_view(&rx, &subject, &view, last_index, advance, &mut b)
                                .unwrap();
                        assert_eq!(
                            summary(&plain),
                            summary(&hoisted),
                            "pattern={pattern:?} flags={flags:?} advance={advance} \
                             last_index={last_index} subject_len={}",
                            subject.len()
                        );
                        // The reusable-scratch entry point agrees as well.
                        let cached = plan_utf16_exec_cached(&rx, &subject, &view, last_index, advance)
                            .unwrap();
                        assert_eq!(summary(&plain), summary(&cached));
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 1000, "battery ran {checked} cases");
        assert!(
            compiled_patterns >= 10 * subjects().len().min(1),
            "only {} pattern/flag combinations compiled",
            compiled_patterns / subjects().len().max(1)
        );
    }

    /// FAIL-CLOSED: a view whose length is not the subject's is discarded and
    /// the subject is re-widened. Trusting it would make `find_view_into`
    /// answer `None`, i.e. report "no match" for a subject that does match — a
    /// wrong answer. Both a short and a long view are rejected.
    #[test]
    fn wrong_length_view_falls_back_to_the_subject() {
        let subject: Vec<u16> = "abXcdX".encode_utf16().collect();
        let view: Vec<u32> = subject.iter().map(|u| *u as u32).collect();
        let rx = Regex::compile("X", "g").unwrap();
        let mut a = ExecScratch::default();
        let plain = plan_utf16_exec(&rx, &subject, 0, true, &mut a).unwrap();
        let want = summary(&plain);
        assert_eq!(want.0.as_ref().map(|m| m.0), Some(2), "subject must match at 2");

        let mut longer = view.clone();
        longer.push(0x58); // a *longer* view is equally untrustworthy
        let bad_views: [&[u32]; 3] = [&view[..0], &view[..2], &longer[..]];
        for bad in bad_views {
            assert_ne!(bad.len(), subject.len());
            let mut scratch = ExecScratch::default();
            let plan = plan_utf16_exec_view(&rx, &subject, bad, 0, true, &mut scratch).unwrap();
            assert_eq!(summary(&plan), want, "wrong-length view must fall back exactly");
            assert!(plan.matched.is_some(), "the fallback must not lose the match");
        }

        // `&[]` (what `plan_utf16_exec` passes) is the degenerate wrong-length
        // view: it always falls back, which is why the old entry point is
        // bit-identical to the pre-refactor code even for an empty subject.
        let empty: Vec<u16> = Vec::new();
        let mut s1 = ExecScratch::default();
        let mut s2 = ExecScratch::default();
        assert_eq!(
            summary(&plan_utf16_exec(&rx, &empty, 0, true, &mut s1).unwrap()),
            summary(&plan_utf16_exec_view(&rx, &empty, &[], 0, true, &mut s2).unwrap())
        );
    }

    /// The thread-scoped scratch is reusable across calls and a nested call
    /// (a guest `lastIndex` getter re-entering `exec`) never aliases the outer
    /// buffers: it gets a fresh scratch and the outer result is unchanged.
    #[test]
    fn cached_scratch_is_reusable_and_reentrancy_safe() {
        let subject: Vec<u16> = "aXbXc".encode_utf16().collect();
        let view: Vec<u32> = subject.iter().map(|u| *u as u32).collect();
        let rx = Regex::compile("X", "g").unwrap();
        let first = plan_utf16_exec_cached(&rx, &subject, &view, 0, true).unwrap();
        let second = plan_utf16_exec_cached(&rx, &subject, &view, 0, true).unwrap();
        assert_eq!(summary(&first), summary(&second));
        assert_eq!(first.last_index_write, Some(2));

        // Re-entry: while the thread's scratch is borrowed, a nested plan must
        // still answer correctly (fresh buffers, no panic).
        let outer = plan_utf16_exec_cached(&rx, &subject, &view, 0, true).unwrap();
        let nested = EXEC_SCRATCH.with(|cell| {
            let _held = cell.borrow_mut();
            plan_utf16_exec_cached(&rx, &subject, &view, 2, true).unwrap()
        });
        assert_eq!(summary(&outer), summary(&first));
        assert_eq!(nested.matched.as_ref().map(|m| (m.start, m.end)), Some((3, 4)));
        assert_eq!(summary(&plan_utf16_exec_cached(&rx, &subject, &view, 0, true).unwrap()), summary(&first));
    }
}

#[cfg(test)]
mod regexp_to_string_units_tests{
    use super::regexp_to_string_units;
    #[test]
    fn slash_join_is_lossless_for_unpaired_surrogates(){
        assert_eq!(regexp_to_string_units(&[0xd800,0x61],&[0xdc00]),
            vec![0x2f,0xd800,0x61,0x2f,0xdc00]);
        assert_eq!(regexp_to_string_units(&[],&[]),vec![0x2f,0x2f]);
        assert_eq!(regexp_to_string_units(&[0x74,0x65,0x73,0x74],&[0x67,0x69]),
            "/test/gi".encode_utf16().collect::<Vec<_>>());
    }
}
