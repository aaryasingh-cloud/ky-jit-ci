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
pub fn validate_flags(fl: &str) -> Result<String,String> {
    let mut seen=0u16;
    for c in fl.chars() {
        let i="dgimsuvy".find(c).ok_or_else(||format!("SyntaxError: invalid RegExp flag '{c}'"))?;
        let bit=1u16<<i;
        if seen&bit!=0 {return Err("SyntaxError: duplicate RegExp flag".into());}
        seen|=bit;
    }
    if fl.contains('u')&&fl.contains('v'){return Err("SyntaxError: incompatible RegExp flags u and v".into());}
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

pub fn plan_utf16_exec(
    rx: &Regex,
    subject: &[u16],
    last_index: u64,
    advance: bool,
    scratch: &mut ExecScratch,
) -> Result<ExecPlan, String> {
    let writes = rx.flags.global || rx.flags.sticky;
    let start = if advance && writes { last_index } else { 0 };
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
