//! Sound backtracking RegExp engine for the JX-IR reference interpreter.
//!
//! Soundness contract: `Regex::compile` rejects unsupported syntax with an
//! `Err` (never a wrong parse). The matcher's step/recursion caps are resource
//! guards against catastrophic backtracking, **not** program failures: a
//! pattern that exhausts them answers "no match", exactly like the reference
//! engine's backtrack limit, so a valid pattern can never abort the process.
//! Matching runs on UTF-16 code units
//! (so `.` consumes exactly one unit without the `u` flag, per ES §22.2.2.9);
//! `Regex::find` translates the resulting boundaries back to character indices
//! for the public `Match`, refusing a half-surrogate boundary rather than
//! rounding it.

// Convert only raw unpaired code units for the scalar pattern parser.
// Keep the JavaScript-visible source slot separately, losslessly.
pub(crate) fn encode_utf16_pattern(u:&[u16],flags:&str)->Result<String,String>{
                let mut out=String::new();
                let mut slashes=0usize;
                for ch in char::decode_utf16(u.iter().copied()){
                    match ch {
                        Ok(c)=>{out.push(c);if c=='\\'{slashes+=1;}else{slashes=0;}},
                        Err(e)=>{
                            if slashes%2==1{
                                if flags.contains('u')||flags.contains('v'){return Err("SyntaxError: invalid identity escape".into());}
                                out.pop();
                            }
                            out.push_str(&format!("\\u{:04X}",e.unpaired_surrogate()));
                            slashes=0;
                        }
                    }
                }
                Ok(out)
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Flags {
    pub ignore_case: bool,
    pub global: bool,
    pub multiline: bool,
    pub dot_all: bool,
    pub sticky: bool,
    pub unicode: bool,
    pub has_indices: bool,
}

impl Flags {
    // Per spec 22.2.4.1 the flags string must contain only the code units
    // "dgimsvy" and none of them more than once; `u` and `v` are additionally
    // mutually exclusive. A duplicate or the `uv` pair is a SyntaxError, not a
    // silently-merged flag set.
    pub fn parse(s: &str) -> Result<Flags, String> {
        let mut f = Flags::default();
        let mut seen: u32 = 0;
        for c in s.chars() {
            let bit = match c {
                'i' => {
                    f.ignore_case = true;
                    1 << 0
                }
                'g' => {
                    f.global = true;
                    1 << 1
                }
                'm' => {
                    f.multiline = true;
                    1 << 2
                }
                's' => {
                    f.dot_all = true;
                    1 << 3
                }
                'y' => {
                    f.sticky = true;
                    1 << 4
                }
                'u' => {
                    f.unicode = true;
                    1 << 5
                }
                'v' => {
                    f.unicode = true;
                    1 << 6
                }
                'd' => {
                    f.has_indices = true;
                    1 << 7
                }
                _ => return Err(format!("SyntaxError: invalid RegExp flag '{c}'")),
            };
            if seen & bit != 0 {
                return Err(format!("SyntaxError: duplicate RegExp flag '{c}'"));
            }
            // `u` and `v` cannot both be present.
            if (bit == 1 << 5 || bit == 1 << 6) && seen & (1 << 5 | 1 << 6) != 0 {
                return Err("SyntaxError: 'u' and 'v' flags are mutually exclusive".into());
            }
            seen |= bit;
        }
        Ok(f)
    }
}

#[derive(Clone, Debug)]
enum ClassItem {
    Ch(char),
    /// A single raw UTF-16 code unit. Only ever a surrogate unit, produced by
    /// expanding an astral character in a non-unicode class (see
    /// `parse_class`): such a character matches *either* of its two units.
    /// A surrogate has no `char` form, so it cannot be a `Ch`.
    Unit(u32),
    Range(u32, u32),
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
    /// `\p{...}` / `\P{...}` Unicode property escape.
    Prop { neg: bool, prop: Prop },
}

/// A `\p{...}` / `\P{...}` Unicode property escape, resolved at parse time to
/// the exact code-point ranges the V8 oracle reports.
///
/// The previous implementation approximated these with Rust's `char` methods
/// (`is_alphabetic`, `is_ascii_punctuation`, …), which use a different Unicode
/// version and, for `Letter` vs `Alphabetic` and `Separator` vs `White_Space`,
/// a different property entirely. Resolving to a table makes the decision
/// exact. Anything the engine does not know is a `SyntaxError` at compile time
/// — never a wrong match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prop {
    /// Inclusive code-point ranges of the property.
    ranges: &'static [(u32, u32)],
}

impl Prop {
    fn matches(self, c: char) -> bool {
        super::regexp_unicode::range_contains(self.ranges, c as u32)
    }
}

/// Loose property-name matching (ES: case-insensitive, ignoring `_`, `-`,
/// and whitespace). Returns None for properties the engine does not support
/// (Script/Block/Emoji/… — a clean SyntaxError, never a wrong match).
/// Is `s` a valid `RegExpIdentifierName` (a capture-group name)?
///
/// Approximates ID_Start / ID_Continue: the first character must be a letter,
/// `$` or `_`; later characters may also be decimal digits or the ZWNJ/ZWJ
/// joiners that ECMAScript allows inside identifiers. Astral-plane letters
/// (e.g. U+1D453) are accepted because `char::is_alphabetic` is Unicode-aware.
fn is_valid_group_name(s: &str) -> bool {
    let mut it = s.chars();
    let Some(first) = it.next() else {
        return false;
    };
    if !(first.is_alphabetic() || first == '$' || first == '_') {
        return false;
    }
    it.all(|c| {
        c.is_alphanumeric()
            || c == '$'
            || c == '_'
            || c == '\u{200C}'
            || c == '\u{200D}'
    })
}

/// Resolve a `\p{...}` / `\P{...}` property name to its exact code-point set.
///
/// ECMAScript matches property names and values **exactly** (case- and
/// separator-sensitively) against the spec's alias table, so `\p{ASCII}` is
/// valid while `\p{ascii}` and `\p{WhiteSpace}` are SyntaxErrors. The lookup is
/// therefore a plain exact-spelling table hit — normalising first would accept
/// patterns the oracle rejects.
///
/// Returns `None` for an unknown spelling, which the caller turns into a clean
/// `SyntaxError`.
fn parse_prop_name(raw: &str) -> Option<Prop> {
    let ranges = super::regexp_unicode::unicode_prop_ranges(raw)?;
    Some(Prop { ranges })
}

#[derive(Clone, Debug)]
pub enum Node {
    Empty,
    Char(char),
    Any,
    Class { neg: bool, items: Vec<ClassItem> },
    Start,
    End,
    WordBoundary(bool),
    Group { idx: usize, body: Box<Node> },
    NonCap(Box<Node>),
    Look { neg: bool, body: Box<Node> },
    LookBehind { neg: bool, body: Box<Node> },
    Backref(usize),
    /// `\k<name>` before the group it names has been parsed. Per spec the
    /// name only has to exist somewhere in the pattern, so a *forward*
    /// reference (`/(?<a>\k<a>\w)/`) is legal and resolves after parsing.
    NamedBackref(String),
    /// ES2025 duplicate named capture groups: `\k<name>` where several
    /// groups share `name`. The backreference matches the capture of any of
    /// them that participated in the match; only when none of them
    /// participated does it behave like an ordinary (empty) backreference.
    BackrefAny(Vec<usize>),
    Alt(Vec<Node>),
    Seq(Vec<Node>),
    Rep { body: Box<Node>, min: u32, max: Option<u32>, greedy: bool },
    /// ES2025 inline modifier group `(?ims:…)` / `(?-ims:…)` / `(?ims-s:…)`.
    /// `add` sets the `i`/`m`/`s` bits for the body; `remove` clears them.
    Modifiers { add: Flags, remove: Flags, body: Box<Node> },
}

pub struct Regex {
    pub root: Node,
    pub flags: Flags,
    pub ngroups: usize,
    /// The exact `source` text and `flags` text this program was compiled
    /// from. They are kept only so a search that the internal matcher has to
    /// abandon at a resource cap can be re-decided on the pinned spec engine
    /// (`spec_retry`), which needs the pattern text: without them a cap hit
    /// could only answer "no match", and that is a wrong *value* whenever the
    /// pattern does match (`^(a?){20}a{20}$` over 20 `a`s).
    source: String,
    flags_text: String,
    /// An external ECMAScript engine is used only if the existing parser
    /// rejects a pattern that the external full-spec parser accepts.
    /// The existing successful parser and fast matcher remain unchanged.
    external: Option<corvus_regex_ecma262::Regex>,
    /// For a program that is exactly one literal character or a sequence of
    /// only literal characters in non-Unicode, non-ignore-case mode (`/foo/`,
    /// `/a/`), the UTF-16 units that must appear, precomputed once at compile
    /// time. `try_literal_scan` uses it to skip the per-start `Engine` build
    /// and the O(pattern) compare at positions that cannot start a match.
    /// `None` for every other program.
    lit: Option<Vec<u32>>,
    /// Named capture groups: `(name, group_index)` in source order. Duplicate
    /// names (legal across alternatives in non-unicode mode) are all recorded;
    /// the consumer decides which wins.
    pub names: Vec<(String, usize)>,
}

#[derive(Debug,Clone)]
pub struct Match {
    pub start: usize,
    pub end: usize,
    /// `groups[i]` is the char range of capture group i (1-based); index 0 is
    /// the whole match.
    pub groups: Vec<Option<(usize, usize)>>,
    /// Named capture groups carried from the compiled `Regex` (name → index).
    pub names: Vec<(String, usize)>,
}

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}
// ECMA-262 Canonicalize differs between Unicode-aware matching (simple
// case folding) and legacy matching (single-code-unit uppercase with the
// non-ASCII-to-ASCII guard). Preserve the ASCII fast path.
#[inline]
fn canonical_case(c:char,unicode:bool)->char{
    if c.is_ascii(){return if unicode{c.to_ascii_lowercase()}else{c.to_ascii_uppercase()};}
    if unicode{return icu_casemap::CaseMapper::new().simple_fold(c);}
    if c.len_utf16()!=1{return c;}
    let mut upper=c.to_uppercase();
    let u=upper.next().unwrap_or(c);
    if upper.next().is_some()||u.len_utf16()!=1||u.is_ascii(){c}else{u}
}
#[inline]
fn case_equal(a:u32,b:u32,unicode:bool)->bool{
    a==b||match (char::from_u32(a),char::from_u32(b)){
        (Some(a),Some(b))=>canonical_case(a,unicode)==canonical_case(b,unicode),
        _=>false
    }
}
#[inline]
fn regexp_word(c:u32,icase:bool,unicode:bool)->bool{
    char::from_u32(c).is_some_and(|x|is_word(x)||(icase&&unicode&&is_word(canonical_case(x,true))))
}
// ICU's closure includes full case mappings. Keep only characters sharing
// ECMAScript's canonical value; strings never participate in /u matching.
fn case_class_any(c:u32,unicode:bool,predicate:impl Fn(u32)->bool)->bool{
    if predicate(c){return true;}
    let Some(ch)=char::from_u32(c)else{return false;};
    struct Check<F>{key:char,unicode:bool,hit:bool,predicate:F}
    impl<F:Fn(u32)->bool> icu_casemap::ClosureSink for Check<F>{
        fn add_char(&mut self,c:char){
            if !self.hit&&canonical_case(c,self.unicode)==self.key{
                self.hit=(self.predicate)(c as u32);
            }
        }
        fn add_string(&mut self,_:&str){}
    }
    let mut check=Check{key:canonical_case(ch,unicode),unicode,hit:false,predicate};
    icu_casemap::CaseMapper::new().add_case_closure_to(ch,&mut check);
    check.hit
}

/// The capture-group indices occurring inside `n`, as a contiguous
/// `(low, high)` range.
///
/// Group numbers are handed out by the parser in a single left-to-right pass,
/// so every group whose `(` falls inside a subtree's source span receives a
/// consecutive number — a subtree is therefore fully described by its lowest
/// and highest index. `None` means the subtree captures nothing.
fn group_span(n: &Node) -> Option<(usize, usize)> {
    fn walk(n: &Node, lo: &mut usize, hi: &mut usize) {
        match n {
            Node::Group { idx, body } => {
                if *idx < *lo {
                    *lo = *idx;
                }
                if *idx > *hi {
                    *hi = *idx;
                }
                walk(body, lo, hi);
            }
            Node::NonCap(b)
            | Node::Look { body: b, .. }
            | Node::LookBehind { body: b, .. }
            | Node::Modifiers { body: b, .. } => walk(b, lo, hi),
            Node::Alt(bs) => bs.iter().for_each(|b| walk(b, lo, hi)),
            Node::Seq(items) => items.iter().for_each(|i| walk(i, lo, hi)),
            Node::Rep { body, .. } => walk(body, lo, hi),
            _ => {}
        }
    }
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    walk(n, &mut lo, &mut hi);
    // `lo == usize::MAX` means no group was seen at all.
    (lo != usize::MAX).then_some((lo, hi))
}

/// Reset every capture in `span` to "did not participate". Out-of-range
/// indices are ignored rather than panicking: a malformed pattern must
/// produce a clean rejection, never an abort.
fn clear_group_span(caps: &mut [Option<(usize, usize)>], span: Option<(usize, usize)>) {
    if let Some((lo, hi)) = span {
        if caps.is_empty() {
            return;
        }
        let last = caps.len() - 1;
        let (lo, hi) = (lo.min(last), hi.min(last));
        if lo <= hi {
            for c in &mut caps[lo..=hi] {
                *c = None;
            }
        }
    }
}

/// ECMAScript `WhiteSpace` + `LineTerminator` (ES §12.2 / §22.2.2.9) — the set
/// `\s` matches and `String.prototype.trim` strips. Rust's
/// `char::is_whitespace` follows the Unicode `White_Space` property, which
/// differs from the ECMAScript list in both directions: it **excludes**
/// U+FEFF (ZWNBSP was dropped from `White_Space` in Unicode 6.3, but
/// ECMAScript still lists it), and it **includes** U+0085 (NEL), which
/// ECMAScript does not. Everything else agrees.
pub(crate) fn is_js_whitespace(c: char) -> bool {
    (c.is_whitespace() && c != '\u{85}') || c == '\u{FEFF}'
}

/// Does this node match exactly one character and record no captures?
///
/// Only `Char`, `Any` and `Class` qualify — the atoms whose repetition can be
/// counted in a loop rather than one stack frame per character. Groups,
/// backreferences and lookarounds may capture or inspect context, so they keep
/// the general recursive path.
fn is_single_char_atom(n: &Node) -> bool {
    matches!(n, Node::Char(_) | Node::Any | Node::Class { .. })
}

/// Replace every `Node::NamedBackref` with the numeric `Node::Backref` of the
/// group carrying that name. A name shared by several groups (legal across the
/// alternatives of one disjunction in ES2025) becomes `Node::BackrefAny`, which
/// matches whichever of them participated. A name no group defines is a
/// SyntaxError.
fn resolve_named_backrefs(n: &mut Node, names: &[(String, usize)]) -> Result<(), String> {
    match n {
        Node::NamedBackref(name) => {
            // ES2025: a name shared by several groups (legal only across the
            // alternatives of one disjunction) turns the backreference into a
            // "match any participating group" node rather than pinning it to
            // the first index — `/(?:(?<x>a)|(?<x>b))\k<x>/` must match "bb"
            // through group 2 even though group 1 comes first.
            let idxs: Vec<usize> = names
                .iter()
                .filter(|(nm, _)| nm == name)
                .map(|(_, i)| *i)
                .collect();
            match idxs.len() {
                0 => return Err(format!("SyntaxError: invalid capture group name '{name}'")),
                1 => *n = Node::Backref(idxs[0]),
                _ => *n = Node::BackrefAny(idxs),
            }
        }
        Node::Group { body, .. } | Node::NonCap(body) => resolve_named_backrefs(body, names)?,
        Node::Look { body, .. } | Node::LookBehind { body, .. } => {
            resolve_named_backrefs(body, names)?
        }
        Node::Modifiers { body, .. } => resolve_named_backrefs(body, names)?,
        Node::Alt(bs) | Node::Seq(bs) => {
            for b in bs.iter_mut() {
                resolve_named_backrefs(b, names)?;
            }
        }
        Node::Rep { body, .. } => resolve_named_backrefs(body, names)?,
        _ => {}
    }
    Ok(())
}

/// Does one class item accept the UTF-16 code unit `c`?
///
/// The unit (not a `char`) is the input because without `u`/`v` the engine
/// steps one code unit at a time, and a lone surrogate has no `char` form.
/// Every predicate that needs a real code point degrades to "no match" for a
/// surrogate unit, which is what the oracle does too.
fn class_item_matches(it:&ClassItem,c:u32,icase:bool,unicode:bool)->bool{
    match it{
        ClassItem::Unit(u)=>c==*u,
        ClassItem::Ch(x)=>c==*x as u32||(icase&&case_equal(c,*x as u32,unicode)),
        ClassItem::Range(a,b)=>{
            let inside=|v:u32|v>=*a&&v<=*b;
            if inside(c){true}
            else if !icase{false}
            else if c<128&&*b<128{
                let ch=c as u8;
                inside(ch.to_ascii_lowercase() as u32)||inside(ch.to_ascii_uppercase() as u32)
            }else{case_class_any(c,unicode,inside)}
        },
        // ASCII 0-9 is exactly `0x30..=0x39`; skip the `char::from_u32` validity check.
        ClassItem::Digit=>(0x30..=0x39).contains(&c),
        ClassItem::NotDigit=>!(0x30..=0x39).contains(&c),
        ClassItem::Word=>regexp_word(c,icase,unicode),
        ClassItem::NotWord=>!regexp_word(c,icase,unicode),
        // ASCII whitespace is exactly these six units; only non-ASCII needs the
        // `char`/`is_whitespace` path (which also drops U+0085 and adds U+FEFF).
        ClassItem::Space=>if c<128{matches!(c,0x09|0x0A|0x0B|0x0C|0x0D|0x20)}else{char::from_u32(c).is_some_and(is_js_whitespace)},
        ClassItem::NotSpace=>if c<128{!matches!(c,0x09|0x0A|0x0B|0x0C|0x0D|0x20)}else{!char::from_u32(c).is_some_and(is_js_whitespace)},
        ClassItem::Prop{neg,prop}=>{
            // /u complements a property before folding, unlike /v (which
            // uses the external Unicode-set engine).
            let hit=|v|super::regexp_unicode::range_contains(prop.ranges,v)!=*neg;
            if icase{case_class_any(c,unicode,hit)}else{hit(c)}
        }
    }
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
    ngroups: usize,
    names: Vec<(String, usize)>,
    unicode: bool,
    /// True when `names` already holds every group in the pattern (the second
    /// pass in `compile`), so a miss means the name is defined nowhere and the
    /// Annex B fallback applies. False during the scout pass, where a miss only
    /// means "not yet".
    complete: bool,
    /// Total number of capturing groups in the whole pattern, from the scout
    /// pass. A `\N` whose number does not exceed this is a backreference —
    /// including a *forward* reference to a group parsed later. Only
    /// meaningful on the real pass; the scout pass leaves it 0 (its tree is
    /// discarded, so only `names`/`ngroups` matter there).
    total_groups: usize,
    /// The chain of alternative indices from the pattern root down to the
    /// position being parsed — one entry per disjunction entered, including
    /// single-alternative ones. ES2025 lets a capture-group name repeat only
    /// where the two positions pick different alternatives somewhere on that
    /// chain, i.e. only when neither index chain is a prefix of the other.
    /// `(?<x>a)|(?<x>b)` and `(?:(?<x>a)|b)(?:c|(?<x>d))` are legal;
    /// `(?<x>a)(?<x>b)`, `(?:(?<x>a)|(?<x>b))(?<x>c)` and
    /// `(?:(?<x>a)|b)(?:(?<x>c)|d)` are all SyntaxErrors.
    alt_path: Vec<usize>,
    /// Every named group seen so far, with the `alt_path` it was parsed at.
    /// Only the duplicate-name check reads this; `names` stays the
    /// backreference-resolution table.
    name_paths: Vec<(String, Vec<usize>)>,
}

/// Whether two positions pick different alternatives somewhere on their
/// shared chain of disjunctions, so that no single match can reach both.
/// Positions in *different* groups still count as reachable together: only a
/// differing alternative index separates them, never the group boundary.
fn separate_alternatives(a: &[usize], b: &[usize]) -> bool {
    a.iter().zip(b).any(|(x, y)| x != y)
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }
    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }
    fn parse_alt(&mut self) -> Result<Node, String> {
        // Every disjunction — even a single-alternative one — contributes an
        // entry, so a group nested one level deeper is distinguishable from
        // the same position one level out.
        let mut branches = Vec::new();
        let mut idx = 0usize;
        loop {
            self.alt_path.push(idx);
            let seq = self.parse_seq();
            self.alt_path.pop();
            branches.push(seq?);
            if self.peek() != Some('|') {
                break;
            }
            self.bump();
            idx += 1;
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(Node::Alt(branches))
        }
    }
    fn parse_seq(&mut self) -> Result<Node, String> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            items.push(self.parse_atom_rep()?);
        }
        Ok(match items.len() {
            0 => Node::Empty,
            1 => items.pop().unwrap(),
            _ => Node::Seq(items),
        })
    }
    fn parse_atom_rep(&mut self) -> Result<Node, String> {
        let atom = self.parse_atom()?;
        let q = self.try_quantifier()?;
        let (min, max) = match q {
            None => return Ok(atom),
            Some(q) => q,
        };
        // A quantifier may not apply to an assertion. Lookbehind is never
        // quantifiable; lookahead only via the Annex B extension, i.e. not
        // in unicode mode (ES 22.2.1 early errors). `^`, `$`, `\b` and `\B`
        // are never quantifiable in *any* mode: Annex B admits
        // `QuantifiableAssertion` for `(?=…)`/`(?!…)` only, so `\B?`, `^?`,
        // `$*`, `\b{2}` and `\B{0,2}` are "Nothing to repeat" (V8 rejects all
        // of them) while this parser used to accept and run them.
        match &atom {
            Node::LookBehind { .. } => {
                return Err("SyntaxError: lookbehind cannot be quantified".into())
            }
            Node::Start | Node::End | Node::WordBoundary(_) => {
                return Err("SyntaxError: nothing to repeat".into())
            }
            Node::Look { .. } if self.unicode => {
                return Err("SyntaxError: assertion cannot be quantified in unicode mode".into())
            }
            _ => {}
        }
        let greedy = if self.peek() == Some('?') {
            self.bump();
            false
        } else {
            true
        };
        // A quantifier may not apply to another quantifier: `x{1}{1,}` and
        // `a**` are early SyntaxErrors (ES 22.2.1 "Nothing to repeat").
        if self.try_quantifier()?.is_some() {
            return Err("SyntaxError: nothing to repeat".into());
        }
        Ok(Node::Rep { body: Box::new(atom), min, max, greedy })
    }

    /// Parse one quantifier (`*`, `+`, `?`, `{n}`, `{n,}`, `{n,m}`) at the
    /// cursor. Returns `None` — with the cursor restored — when no quantifier
    /// is present, so a bare `{` stays a literal (Annex B). `{n,m}` with
    /// `n > m` is a SyntaxError (`0{2,1}`).
    fn try_quantifier(&mut self) -> Result<Option<(u32, Option<u32>)>, String> {
        match self.peek() {
            Some('*') => {
                self.bump();
                Ok(Some((0, None)))
            }
            Some('+') => {
                self.bump();
                Ok(Some((1, None)))
            }
            Some('?') => {
                self.bump();
                Ok(Some((0, Some(1))))
            }
            Some('{') => {
                let save = self.pos;
                self.bump();
                let mut n = String::new();
                while let Some(c) = self.peek() {
                    if c.is_ascii_digit() {
                        n.push(c);
                        self.bump();
                    } else {
                        break;
                    }
                }
                if n.is_empty() || self.peek() != Some(',') && self.peek() != Some('}') {
                    self.pos = save;
                    return Ok(None);
                }
                let min: u32 = n.parse().map_err(|_| "SyntaxError: bad quantifier".to_string())?;
                let max = if self.peek() == Some(',') {
                    self.bump();
                    let mut m = String::new();
                    while let Some(c) = self.peek() {
                        if c.is_ascii_digit() {
                            m.push(c);
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    if m.is_empty() {
                        None
                    } else {
                        Some(m.parse().map_err(|_| "SyntaxError: bad quantifier".to_string())?)
                    }
                } else {
                    Some(min)
                };
                if self.peek() != Some('}') {
                    self.pos = save;
                    return Ok(None);
                }
                self.bump();
                // `{n,m}` with n > m can never match — an early SyntaxError.
                if let Some(m) = max {
                    if min > m {
                        return Err("SyntaxError: numbers out of order in {} quantifier".into());
                    }
                }
                Ok(Some((min, max)))
            }
            _ => Ok(None),
        }
    }
    fn parse_atom(&mut self) -> Result<Node, String> {
        match self.bump() {
            None => Err("SyntaxError: unexpected end of pattern".into()),
            Some('(') => {
                let mut capturing = true;
                let mut named: Option<String> = None;
                if self.peek() == Some('?') {
                    self.bump();
                    match self.peek() {
                        Some(':') => {
                            self.bump();
                            capturing = false;
                        }
                        Some('=') => {
                            self.bump();
                            let body = self.parse_alt()?;
                            if self.bump() != Some(')') {
                                return Err("SyntaxError: missing )".into());
                            }
                            return Ok(Node::Look { neg: false, body: Box::new(body) });
                        }
                        Some('!') => {
                            self.bump();
                            let body = self.parse_alt()?;
                            if self.bump() != Some(')') {
                                return Err("SyntaxError: missing )".into());
                            }
                            return Ok(Node::Look { neg: true, body: Box::new(body) });
                        }
                        // `(?<=` / `(?<!` lookbehind, or `(?<name>` named
                        // capture group.
                        Some('<') => {
                            self.bump();
                            match self.peek() {
                                Some('=') => {
                                    self.bump();
                                    let body = self.parse_alt()?;
                                    if self.bump() != Some(')') {
                                        return Err("SyntaxError: missing )".into());
                                    }
                                    return Ok(Node::LookBehind { neg: false, body: Box::new(body) });
                                }
                                Some('!') => {
                                    self.bump();
                                    let body = self.parse_alt()?;
                                    if self.bump() != Some(')') {
                                        return Err("SyntaxError: missing )".into());
                                    }
                                    return Ok(Node::LookBehind { neg: true, body: Box::new(body) });
                                }
                                _ => {
                                    // Named capture group: consume the name up
                                    // to `>`; matching treats it as a normal
                                    // capturing group.
                                    let name = self.read_group_name()?;
                                    if name.is_empty() || !is_valid_group_name(&name) {
                                        return Err("SyntaxError: invalid group name".into());
                                    }
                                    named = Some(name);
                                }
                            }
                        }
                        Some('i') | Some('m') | Some('s') | Some('-') => {
                            // ES2025 inline modifiers: (?ims:…) / (?-ims:…) /
                            // (?ims-s:…). Only i/m/s are valid inline flags;
                            // g/y/u/v/d are whole-pattern and rejected here.
                            //
                            // Early errors (ES 22.2.1 RegExp Modifiers):
                            // a code point may appear at most once in the add
                            // list and at most once in the remove list, and
                            // the two lists must be disjoint; `-` must be
                            // followed by at least one remove flag.
                            let mut add = Flags::default();
                            let mut remove = Flags::default();
                            let mut neg = false;
                            let mut add_mask = 0u8;
                            let mut remove_mask = 0u8;
                            loop {
                                match self.peek() {
                                    Some('-') if !neg => {
                                        self.bump();
                                        neg = true;
                                    }
                                    Some('i') => {
                                        self.bump();
                                        let bit = 1u8;
                                        if neg {
                                            if remove_mask & bit != 0 {
                                                return Err(
                                                    "SyntaxError: duplicate modifier 'i'".into()
                                                );
                                            }
                                            remove_mask |= bit;
                                            remove.ignore_case = true;
                                        } else {
                                            if add_mask & bit != 0 {
                                                return Err(
                                                    "SyntaxError: duplicate modifier 'i'".into()
                                                );
                                            }
                                            add_mask |= bit;
                                            add.ignore_case = true;
                                        }
                                    }
                                    Some('m') => {
                                        self.bump();
                                        let bit = 2u8;
                                        if neg {
                                            if remove_mask & bit != 0 {
                                                return Err(
                                                    "SyntaxError: duplicate modifier 'm'".into()
                                                );
                                            }
                                            remove_mask |= bit;
                                            remove.multiline = true;
                                        } else {
                                            if add_mask & bit != 0 {
                                                return Err(
                                                    "SyntaxError: duplicate modifier 'm'".into()
                                                );
                                            }
                                            add_mask |= bit;
                                            add.multiline = true;
                                        }
                                    }
                                    Some('s') => {
                                        self.bump();
                                        let bit = 4u8;
                                        if neg {
                                            if remove_mask & bit != 0 {
                                                return Err(
                                                    "SyntaxError: duplicate modifier 's'".into()
                                                );
                                            }
                                            remove_mask |= bit;
                                            remove.dot_all = true;
                                        } else {
                                            if add_mask & bit != 0 {
                                                return Err(
                                                    "SyntaxError: duplicate modifier 's'".into()
                                                );
                                            }
                                            add_mask |= bit;
                                            add.dot_all = true;
                                        }
                                    }
                                    Some(':') => {
                                        self.bump();
                                        break;
                                    }
                                    _ => return Err("SyntaxError: invalid group".into()),
                                }
                            }
                            // `(?-:…)` / `(?i-:…)`: `-` needs a non-empty
                            // remove list; add and remove must be disjoint.
                            if neg && remove_mask == 0 {
                                return Err(
                                    "SyntaxError: empty modifier remove list".into()
                                );
                            }
                            if add_mask & remove_mask != 0 {
                                return Err(
                                    "SyntaxError: modifier flag in both add and remove lists"
                                        .into(),
                                );
                            }
                            let body = self.parse_alt()?;
                            if self.bump() != Some(')') {
                                return Err("SyntaxError: missing )".into());
                            }
                            return Ok(Node::Modifiers {
                                add,
                                remove,
                                body: Box::new(body),
                            });
                        }
                        _ => return Err("SyntaxError: invalid group".into()),
                    }
                }
                if capturing {
                    self.ngroups += 1;
                }
                let idx = self.ngroups;
                if let Some(nm) = named {
                    // ES2025: a name may repeat only where no single match can
                    // pass through both groups (test262
                    // duplicate-named-capturing-groups-syntax).
                    let here = self.alt_path.clone();
                    if self
                        .name_paths
                        .iter()
                        .any(|(n, p)| *n == nm && !separate_alternatives(p, &here))
                    {
                        return Err(format!(
                            "SyntaxError: duplicate capture group name '{nm}'"
                        ));
                    }
                    self.name_paths.push((nm.clone(), here));
                    // The real pass in `compile` starts from the scout's
                    // complete table, so re-pushing the same (name, index)
                    // pair would duplicate every entry and make a later
                    // `\k<name>` resolution see each group twice.
                    if !self.names.iter().any(|(n, i)| *n == nm && *i == idx) {
                        self.names.push((nm, idx));
                    }
                }
                let body = self.parse_alt()?;
                if self.bump() != Some(')') {
                    return Err("SyntaxError: missing )".into());
                }
                if capturing {
                    Ok(Node::Group { idx, body: Box::new(body) })
                } else {
                    Ok(Node::NonCap(Box::new(body)))
                }
            }
            Some('[') => self.parse_class(),
            Some('.') => Ok(Node::Any),
            Some('^') => Ok(Node::Start),
            Some('$') => Ok(Node::End),
            Some('\\') => self.parse_escape(false),
            Some(c) if c == '*' || c == '+' || c == '?' => {
                Err(format!("SyntaxError: nothing to repeat '{c}'"))
            }
            // In unicode mode `]`, `{` and `}` are SyntaxCharacters: a lone
            // one is a SyntaxError (Annex B's literal reading does not apply).
            Some(c) if self.unicode && matches!(c, ']' | '{' | '}') => Err(format!(
                "SyntaxError: invalid pattern character '{c}' in unicode mode"
            )),
            // Annex B: a lone `{` or `}` is a literal outside unicode mode —
            // but only when it does not open a well-formed quantifier. `{1}`
            // and `{1,2}` are quantifiers with nothing to repeat, which is an
            // early SyntaxError (V8: "Nothing to repeat"); reading them as
            // literals made `new RegExp("{1}")` compile where node throws.
            Some('{') if !self.unicode => {
                let save = self.pos;
                self.pos -= 1;
                let quantifier = self.try_quantifier()?;
                self.pos = save;
                if quantifier.is_some() {
                    return Err("SyntaxError: nothing to repeat".into());
                }
                Ok(Node::Char('{'))
            }
            // Annex B: a lone `{` or `}` is a literal outside unicode mode.
            Some(c) => Ok(Node::Char(c)),
        }
    }
    /// Escape outside a class (`in_class` = false) or inside one.
    fn parse_escape(&mut self, in_class: bool) -> Result<Node, String> {
        let c = self.bump().ok_or("SyntaxError: trailing backslash")?;
        let node = match c {
            'd' => return self.class_node(vec![ClassItem::Digit], false, in_class),
            'D' => return self.class_node(vec![ClassItem::NotDigit], false, in_class),
            'w' => return self.class_node(vec![ClassItem::Word], false, in_class),
            'W' => return self.class_node(vec![ClassItem::NotWord], false, in_class),
            's' => return self.class_node(vec![ClassItem::Space], false, in_class),
            'S' => return self.class_node(vec![ClassItem::NotSpace], false, in_class),
            'b' if !in_class => Node::WordBoundary(true),
            // Inside a character class `\b` is the backspace character
            // (ES §22.2.1 `CharacterClassEscape` annex-B table), not the
            // word-boundary assertion: `/[\b]/` matches U+0008.
            'b' if in_class => Node::Char('\u{0008}'),
            'B' if !in_class => Node::WordBoundary(false),
            'n' => Node::Char('\n'),
            'r' => Node::Char('\r'),
            't' => Node::Char('\t'),
            'f' => Node::Char('\u{000C}'),
            'v' => Node::Char('\u{000B}'),
            'x' => {
                if self.unicode || self.hex_ahead(2) {
                    let h = self.take_hex(2)?;
                    if (0xd800..=0xdfff).contains(&h){Node::Class{neg:false,items:vec![ClassItem::Unit(h)]}}else{Node::Char(char::from_u32(h).unwrap())}
                } else {
                    // Annex B: `\x` not followed by two hex digits is the
                    // identity escape `x`, so `/\x/` matches "x".
                    Node::Char('x')
                }
            }
            'u' => {
                if self.peek() == Some('{') {
                    if !self.unicode {
                        // Annex B: outside unicode mode `\u{...}` is NOT a
                        // code-point escape. `\u` degrades to the identity
                        // escape `u` and the `{...}` is re-read as ordinary
                        // pattern text, so `/\u{41}/` matches "u" repeated 41
                        // times rather than "A" (corvus-regex-ecma262, the
                        // full-spec parser, does the same).
                        Node::Char('u')
                    } else {
                        self.bump();
                        let mut h = String::new();
                        while let Some(c) = self.peek() {
                            if c == '}' {
                                break;
                            }
                            h.push(c);
                            self.bump();
                        }
                        if self.bump() != Some('}') {
                            return Err("SyntaxError: bad \\u{...}".into());
                        }
                        let v = u32::from_str_radix(&h, 16)
                            .map_err(|_| "SyntaxError: bad \\u{...}".to_string())?;
                        if v > 0x10FFFF {
                            return Err("SyntaxError: bad \\u{...}".into());
                        }
                        if (0xd800..=0xdfff).contains(&v){Node::Class{neg:false,items:vec![ClassItem::Unit(v)]}}else{Node::Char(char::from_u32(v).unwrap())}
                    }
                } else if self.unicode || self.hex_ahead(4) {
                    let h = self.take_hex(4)?;
                    // `\uD834\uDE00` is one code point written as two escapes
                    // (ES 22.2.1 `RegExpUnicodeEscapeSequence`). Combining the
                    // pair is also what a char-based matcher needs outside
                    // unicode mode, where the subject's surrogate pair is a
                    // single char.
                    if (0xD800..0xDC00).contains(&h) {
                        if let Some(t) = self.trail_surrogate_ahead() {
                            self.pos += 6;
                            let cp = 0x10000 + ((h - 0xD800) << 10) + (t - 0xDC00);
                            return Ok(Node::Char(
                                char::from_u32(cp).unwrap_or('\u{FFFD}'),
                            ));
                        }
                    }
                    if (0xd800..=0xdfff).contains(&h){Node::Class{neg:false,items:vec![ClassItem::Unit(h)]}}else{Node::Char(char::from_u32(h).unwrap())}
                } else {
                    // Annex B identity escape: `/\u/` matches "u".
                    Node::Char('u')
                }
            }
            'c' => {
                let valid=self.peek().is_some_and(|x|x.is_ascii_alphabetic()||
                    (!self.unicode&&in_class&&(x.is_ascii_digit()||x=='_')));
                if valid{
                    let x=self.bump().unwrap();
                    Node::Char(((x as u32%32)as u8)as char)
                }else if self.unicode{
                    return Err("SyntaxError: invalid control escape in unicode mode".into());
                }else{
                    // Annex B consumes only the literal backslash. Re-read c
                    // as a separate atom, so subsequent quantifiers bind to c.
                    self.pos-=1;
                    Node::Char(char::from(92u8))
                }
            }
            '1'..='9' => {
                // A decimal escape is a backreference when its number does not
                // exceed the total number of capturing groups in the pattern —
                // which includes *forward* references (`/\1(A)/`). Otherwise
                // Annex B makes it a legacy octal escape (or, for a leading
                // 8/9, a literal digit).
                let mut digits = String::new();
                digits.push(c);
                let mut look = self.pos;
                while digits.len() < 7 {
                    match self.chars.get(look) {
                        Some(d) if d.is_ascii_digit() => {
                            digits.push(*d);
                            look += 1;
                        }
                        _ => break,
                    }
                }
                let n: usize = digits.parse().unwrap_or(usize::MAX);
                if n <= self.total_groups {
                    self.pos = look;
                    Node::Backref(n)
                } else if self.unicode {
                    return Err("SyntaxError: invalid decimal escape".into());
                } else if c == '8' || c == '9' {
                    // Not an octal digit: the escape is the literal digit.
                    Node::Char(c)
                } else {
                    // Legacy octal: up to three octal digits, value ≤ 255.
                    // Digits past the escape stay literal pattern characters.
                    let mut val: u32 = 0;
                    let mut used = 0usize;
                    for ch in digits.chars() {
                        if used >= 3 {
                            break;
                        }
                        match ch.to_digit(8) {
                            Some(d) => {
                                let nv = val * 8 + d;
                                if nv > 255 {
                                    break;
                                }
                                val = nv;
                                used += 1;
                            }
                            None => break,
                        }
                    }
                    // The first digit was already consumed by `bump`.
                    self.pos += used - 1;
                    Node::Char(char::from_u32(val).unwrap_or('\u{FFFD}'))
                }
            }
            // `\0…` is always a legacy octal escape (never a backreference:
            // group numbers are 1-based), so `\01` is U+0001, not group 1.
            '0' => {
                let mut digits = String::new();
                digits.push(c);
                let mut look = self.pos;
                while digits.len() < 7 {
                    match self.chars.get(look) {
                        Some(d) if d.is_ascii_digit() => {
                            digits.push(*d);
                            look += 1;
                        }
                        _ => break,
                    }
                }
                if self.unicode && digits.len() > 1 {
                    return Err("SyntaxError: invalid decimal escape".into());
                }
                let mut val: u32 = 0;
                let mut used = 0usize;
                for ch in digits.chars() {
                    if used >= 3 {
                        break;
                    }
                    match ch.to_digit(8) {
                        Some(d) => {
                            let nv = val * 8 + d;
                            if nv > 255 {
                                break;
                            }
                            val = nv;
                            used += 1;
                        }
                        None => break,
                    }
                }
                // The first digit was already consumed by `bump`.
                self.pos += used - 1;
                Node::Char(char::from_u32(val).unwrap_or('\u{FFFD}'))
            }
            // `\k<name>` named backreference. Only meaningful when followed by
            // `<`; otherwise Annex B makes it a literal `k` (non-unicode) or a
            // SyntaxError (unicode).
            'k' if self.peek() == Some('<') => {
                // Annex B: `\k` is only a named backreference when the name
                // resolves to a group in the pattern. Otherwise (non-unicode
                // mode) it degrades to a literal `k` and the `<name>` text is
                // re-parsed as ordinary pattern characters — so rewind to just
                // after the `k` and hand back the literal.
                let after_k = self.pos;
                self.bump();
                let named = self
                    .read_group_name()
                    .ok()
                    .filter(|n| is_valid_group_name(n));
                match named {
                    Some(name) => {
                        // ES2025 duplicate named capture groups: several groups
                        // may share one name (legal across the alternatives of a
                        // single disjunction). The backreference then matches
                        // whichever of them participated — `/(?:(?<x>a)|(?<x>b))\k<x>/`
                        // must match "bb" through group 2 even though group 1
                        // is defined first.
                        let idxs: Vec<usize> = self
                            .names
                            .iter()
                            .filter(|(n, _)| *n == name)
                            .map(|(_, i)| *i)
                            .collect();
                        match idxs.len() {
                            0 => {
                                // Not defined *yet*: it may still name a group
                                // later in the pattern (a legal forward
                                // reference). `compile` re-parses with the
                                // complete name table, which either resolves it
                                // or applies the literal fallback.
                                if !self.complete {
                                    Node::NamedBackref(name)
                                } else if !self.unicode && self.names.is_empty() {
                                    // The table is complete, so no group carries
                                    // this name. The Annex B literal-`k`
                                    // degradation only exists for patterns with
                                    // *no* named capture groups at all: once the
                                    // pattern names any group, an unresolvable
                                    // `\k<…>` is a SyntaxError in every mode
                                    // (V8/node agree).
                                    self.pos = after_k;
                                    Node::Char('k')
                                } else {
                                    return Err(format!(
                                        "SyntaxError: invalid capture group name '{name}'"
                                    ));
                                }
                            }
                            1 => Node::Backref(idxs[0]),
                            _ => Node::BackrefAny(idxs),
                        }
                    }
                    // A malformed or unterminated `<…>` follows the same rule.
                    None if !self.unicode && self.names.is_empty() => {
                        self.pos = after_k;
                        Node::Char('k')
                    }
                    None => return Err("SyntaxError: invalid group name".into()),
                }
            }
            'k' if self.unicode => {
                return Err("SyntaxError: invalid backreference escape".into())
            }
            // `\p{...}` / `\P{...}` Unicode property escape. Only valid with
            // the `u`/`v` flag; without it Annex B makes it a literal `p`.
            'p' | 'P' if self.unicode => {
                let neg = c == 'P';
                if self.peek() != Some('{') {
                    return Err("SyntaxError: bad \\p escape".into());
                }
                self.bump();
                let mut name = String::new();
                loop {
                    match self.bump() {
                        None => return Err("SyntaxError: unterminated \\p{...}".into()),
                        Some('}') => break,
                        Some(ch) => name.push(ch),
                    }
                }
                let prop = parse_prop_name(&name)
                    .ok_or_else(|| format!("SyntaxError: unsupported Unicode property '{name}'"))?;
                return Ok(Node::Class {
                    neg: false,
                    items: vec![ClassItem::Prop { neg, prop }],
                });
            }
            other => {
                // IdentityEscape: in unicode mode only a SyntaxCharacter or
                // `/` may follow the backslash (plus `-` inside a class, which
                // has its own ClassEscape production). Annex B allows any
                // character as an identity escape outside unicode mode.
                if self.unicode
                    && !matches!(other, '^' | '$' | '\\' | '.' | '*' | '+' | '?' | '(' | ')'
                        | '[' | ']' | '{' | '}' | '|' | '/')
                    && !(in_class && other == '-')
                {
                    return Err(format!(
                        "SyntaxError: invalid identity escape '\\{other}' in unicode mode"
                    ));
                }
                Node::Char(other)
            }
        };
        Ok(node)
    }
    fn class_node(&mut self, items: Vec<ClassItem>, neg: bool, in_class: bool) -> Result<Node, String> {
        if in_class {
            // A predefined class inside a class is not a single node; signal
            // by returning a Class node (handled by parse_class via items).
            Ok(Node::Class { neg, items })
        } else {
            Ok(Node::Class { neg, items })
        }
    }
    /// Read a capture-group name up to the closing `>`, resolving the
    /// `\u`/`\x` escapes that `RegExpIdentifierName` permits
    /// (`/(?<\u0041>.)/` names the group `A`).
    fn read_group_name(&mut self) -> Result<String, String> {
        // Code points are collected raw so a surrogate *pair* written as
        // `\uD835\uDFDA` can be combined into the single astral code point
        // the name really contains (JS strings are UTF-16, so the pair and
        // the astral literal are the same name). A lone surrogate is
        // unrepresentable in the interpreter's UTF-8 strings and degrades
        // to U+FFFD, matching what the frontend already did to the source.
        let mut cps: Vec<u32> = Vec::new();
        loop {
            match self.bump() {
                None => return Err("SyntaxError: unterminated group name".into()),
                Some('>') => break,
                Some('\\') => match self.bump() {
                    None => return Err("SyntaxError: unterminated group name".into()),
                    Some('x') => {
                        cps.push(self.take_hex(2)?);
                    }
                    Some('u') => {
                        if self.peek() == Some('{') {
                            self.bump();
                            let mut h = String::new();
                            while let Some(c) = self.peek() {
                                if c == '}' {
                                    break;
                                }
                                h.push(c);
                                self.bump();
                            }
                            if self.bump() != Some('}') {
                                return Err("SyntaxError: bad \\u{...}".into());
                            }
                            let v = u32::from_str_radix(&h, 16)
                                .map_err(|_| "SyntaxError: bad \\u{...}".to_string())?;
                            cps.push(v);
                        } else {
                            cps.push(self.take_hex(4)?);
                        }
                    }
                    // Any other escape contributes its literal character.
                    Some(c) => cps.push(c as u32),
                },
                Some(c) => cps.push(c as u32),
            }
        }
        let mut name = String::new();
        let mut i = 0;
        while i < cps.len() {
            let c = cps[i];
            if (0xD800..=0xDBFF).contains(&c)
                && i + 1 < cps.len()
                && (0xDC00..=0xDFFF).contains(&cps[i + 1])
            {
                let cp = 0x1_0000 + ((c - 0xD800) << 10) + (cps[i + 1] - 0xDC00);
                name.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                i += 2;
            } else {
                name.push(char::from_u32(c).unwrap_or('\u{FFFD}'));
                i += 1;
            }
        }
        Ok(name)
    }

    fn take_hex(&mut self, n: usize) -> Result<u32, String> {
        let mut h = String::new();
        for _ in 0..n {
            match self.bump() {
                Some(c) if c.is_ascii_hexdigit() => h.push(c),
                _ => return Err("SyntaxError: bad hex escape".into()),
            }
        }
        u32::from_str_radix(&h, 16).map_err(|_| "SyntaxError: bad hex escape".to_string())
    }
    /// True when the next `n` characters are all ASCII hex digits. Unlike
    /// `take_hex` this consumes nothing, so a caller can fall back to an
    /// Annex B identity escape without rewinding.
    fn hex_ahead(&self, n: usize) -> bool {
        (0..n).all(|k| {
            self.chars
                .get(self.pos + k)
                .is_some_and(|c| c.is_ascii_hexdigit())
        })
    }
    /// The code unit of a `\uXXXX` trail surrogate immediately ahead of the
    /// cursor, if any. Consumes nothing.
    fn trail_surrogate_ahead(&self) -> Option<u32> {
        let w: Vec<char> = (0..6)
            .filter_map(|k| self.chars.get(self.pos + k).copied())
            .collect();
        if w.len() == 6 && w[0] == '\\' && w[1] == 'u' && w[2..6].iter().all(|c| c.is_ascii_hexdigit())
        {
            let v = u32::from_str_radix(&w[2..6].iter().collect::<String>(), 16).ok()?;
            if (0xDC00..0xE000).contains(&v) {
                return Some(v);
            }
        }
        None
    }
    fn parse_class(&mut self) -> Result<Node, String> {
        let neg = if self.peek() == Some('^') {
            self.bump();
            true
        } else {
            false
        };
        let mut items: Vec<ClassItem> = Vec::new();
        // In JS a `]` always closes the class — `[]` is the empty class
        // (matches nothing) and `[^]` matches everything. There is no
        // "leading `]` is a literal" rule (that is a POSIX-ism).
        loop {
            let c = match self.bump() {
                None => return Err("SyntaxError: unterminated class".into()),
                Some(']') => break,
                Some(c) => c,
            };
            let lo_item = if c == '\\' {
                match self.peek() {
                    Some('d') | Some('D') | Some('w') | Some('W') | Some('s') | Some('S') => {
                        let e = self.parse_escape(true)?;
                        match e {
                            Node::Class { items: its, .. } => {
                                // In unicode mode a ClassEscape may not be a
                                // range endpoint (`[\d-a]` is a SyntaxError);
                                // Annex B reads the `-` literally instead.
                                if self.unicode
                                    && self.peek() == Some('-')
                                    && self
                                        .chars
                                        .get(self.pos + 1)
                                        .copied()
                                        .map_or(false, |n| n != ']')
                                {
                                    return Err(
                                        "SyntaxError: invalid class range in unicode mode".into(),
                                    );
                                }
                                items.extend(its);
                                continue;
                            }
                            _ => unreachable!(),
                        }
                    }
                    _ => {
                        let e = self.parse_escape(true)?;
                        match e {
                            Node::Char(ch) => ClassItem::Ch(ch),
                            Node::Class{neg:false,ref items} if items.len()==1&&matches!(items[0],ClassItem::Unit(_))=>items[0].clone(),
                            // `\p{...}` inside a class contributes its items.
                            Node::Class { items: its, .. } => {
                                if self.unicode
                                    && self.peek() == Some('-')
                                    && self
                                        .chars
                                        .get(self.pos + 1)
                                        .copied()
                                        .map_or(false, |n| n != ']')
                                {
                                    return Err(
                                        "SyntaxError: invalid class range in unicode mode".into(),
                                    );
                                }
                                items.extend(its);
                                continue;
                            }
                            _ => return Err("SyntaxError: bad class escape".into()),
                        }
                    }
                }
            } else {
                ClassItem::Ch(c)
            };
            // Range?
            if self.peek() == Some('-')
                && self.chars.get(self.pos + 1).copied().map_or(false, |n| n != ']')
            {
                self.bump(); // '-'
                let hi = self.bump().ok_or("SyntaxError: unterminated class")?;
                let hi = if hi == '\\' {
                    match self.parse_escape(true)? {
                        Node::Char(ch) => ch as u32,
                        Node::Class{neg:false,ref items} if items.len()==1&&matches!(items[0],ClassItem::Unit(_))=>{
                            let ClassItem::Unit(u)=items[0]else{unreachable!()};u
                        },
                        Node::Class { items: its, .. } => {
                            // `[a-\d]`: in unicode mode a ClassEscape may not
                            // be a range endpoint (SyntaxError); Annex B reads
                            // `a`, `-`, `\d` as three separate items.
                            if self.unicode {
                                return Err(
                                    "SyntaxError: invalid class range in unicode mode".into(),
                                );
                            }
                            match lo_item {
                                ClassItem::Ch(lo) => {
                                    items.push(ClassItem::Ch(lo));
                                    items.push(ClassItem::Ch('-'));
                                }
                                other => items.push(other),
                            }
                            items.extend(its);
                            continue;
                        }
                        _ => return Err("SyntaxError: bad class escape".into()),
                    }
                } else {
                    hi as u32
                };
                match lo_item {
                    ClassItem::Unit(lo)=>{
                        let mut hi=hi;
                        if !self.unicode&&hi>=0x10000{
                            let mut b=[0u16;2];let e=char::from_u32(hi).unwrap().encode_utf16(&mut b);
                            hi=e[0]as u32;items.push(ClassItem::Unit(e[1]as u32));
                        }
                        if lo>hi{return Err("SyntaxError: range out of order in character class".into());}
                        items.push(ClassItem::Range(lo,hi));
                    },
                    ClassItem::Ch(lo) => {
                        // Without `u`/`v` a class is parsed on UTF-16 code
                        // units, so an astral endpoint is two units: the range
                        // runs to the *lead* unit and the trail unit becomes a
                        // separate item. `[𐌀-𐌀]` is therefore the range
                        // [U+DF00, U+D800] — out of order, a SyntaxError, which
                        // is what the oracle reports.
                        let mut hi = hi as u32;
                        let mut lo = lo as u32;
                        if !self.unicode && lo >= 0x10000 {
                            let mut b = [0u16; 2];
                            let e = char::from_u32(lo).unwrap().encode_utf16(&mut b);
                            items.push(ClassItem::Unit(e[0] as u32));
                            lo = e[1] as u32;
                        }
                        if !self.unicode && hi >= 0x10000 {
                            let mut b = [0u16; 2];
                            let e = char::from_u32(hi).unwrap().encode_utf16(&mut b);
                            hi = e[0] as u32;
                            items.push(ClassItem::Unit(e[1] as u32));
                        }
                        // `[z-a]` can never match — an early SyntaxError,
                        // independent of the `i` flag (ES 22.2.2.8.1).
                        if lo > hi {
                            return Err(
                                "SyntaxError: range out of order in character class".into()
                            );
                        }
                        items.push(ClassItem::Range(lo, hi));
                    }
                    _ => return Err("SyntaxError: bad range".into()),
                }
            } else {
                match lo_item {
                    // Without `u`/`v` an astral character written literally in
                    // a class matches *either* of its two UTF-16 code units:
                    // `/[𐌀]/` accepts a lone lead surrogate, and
                    // `/[𐌀]/.exec("𐌀")` consumes exactly one unit. An escape
                    // such as `\uD800` is a plain unit and is NOT expanded — it
                    // does not match the astral character's lead unit.
                    ClassItem::Ch(c) if !self.unicode && (c as u32) >= 0x10000 => {
                        let mut buf = [0u16; 2];
                        let enc = c.encode_utf16(&mut buf);
                        items.push(ClassItem::Unit(enc[0] as u32));
                        items.push(ClassItem::Unit(enc[1] as u32));
                    }
                    other => items.push(other),
                }
            }
        }
        Ok(Node::Class { neg, items })
    }
}

const STEP_CAP: u64 = 5_000_000;
const DEPTH_CAP: u32 = 10_000;

/// Upper bound on cached programs. A program that compiles more than this many
/// distinct patterns drops the table once (deterministic; the hot patterns
/// refill it) instead of growing without limit.
const PROGRAM_CACHE_CAP: usize = 1024;

thread_local! {
    /// `flags` → (`source` → compiled program), behind `Regex::compile_shared`.
    /// Two levels so both keys are borrowed as `&str`: a hit allocates nothing.
    /// Per-thread rather than global because a compiled program is pure syntax
    /// (no realm or heap identity), and the interpreter is single-threaded per
    /// thread — no lock on the hot path.
    static PROGRAM_CACHE: std::cell::RefCell<
        std::collections::HashMap<String, std::collections::HashMap<String, std::sync::Arc<Regex>>>
    > = std::cell::RefCell::new(std::collections::HashMap::new());

    /// Whether the top-level single-class-repetition direct scan
    /// (`try_repeat_scan`) is used. Default on; `JX_REGEXP_SCAN=0` restores the
    /// recursive engine in one binary (for A/B measurement and as a kill switch).
    /// A `Cell` so tests can toggle it in-process. Per-thread, like the cache.
    static SCAN_ON: std::cell::Cell<bool> = std::cell::Cell::new(
        match std::env::var("JX_REGEXP_SCAN") { Ok(v) => v != "0", Err(_) => true });

    /// Whether a single capturing group wrapping the repeated one-unit atom is
    /// also handled by `try_repeat_scan` (`/([a-z]+)/`, `/(\w+)/`, ...). Default
    /// on; `JX_REGEXP_SCAN_GROUP=0` restricts the scan to bare repetitions.
    static SCAN_GROUP_ON: std::cell::Cell<bool> = std::cell::Cell::new(
        match std::env::var("JX_REGEXP_SCAN_GROUP") { Ok(v) => v != "0", Err(_) => true });

    /// Whether a pattern whose first element is a non-multiline `^` is tried at
    /// position 0 only (no O(len) start sweep). Default on; `JX_REGEXP_ANCHOR=0`
    /// restores the full sweep in one binary (A/B and kill switch).
    static ANCHOR_ON: std::cell::Cell<bool> = std::cell::Cell::new(
        match std::env::var("JX_REGEXP_ANCHOR") { Ok(v) => v != "0", Err(_) => true });

    /// Whether a pure literal pattern (`/foo/`, `/a/`) uses the direct
    /// substring scan (`try_literal_scan`). Default on; `JX_REGEXP_LITERAL=0`
    /// restores the engine in one binary (A/B and kill switch).
    static LITERAL_ON: std::cell::Cell<bool> = std::cell::Cell::new(
        match std::env::var("JX_REGEXP_LITERAL") { Ok(v) => v != "0", Err(_) => true });

    /// Whether a *fixed-length* run of single-unit atoms (`/[a-z][0-9]/`,
    /// `/a.b/`, `/0x[0-9a-f][0-9a-f]/`, optionally one capturing group around
    /// it) uses the direct length-equality scan (`try_fixed_scan`) instead of
    /// the per-start `Engine` sweep. Default on; `JX_REGEXP_FIXED=0` restores
    /// the engine in one binary (A/B and kill switch).
    static FIXED_ON: std::cell::Cell<bool> = std::cell::Cell::new(
        match std::env::var("JX_REGEXP_FIXED") { Ok(v) => v != "0", Err(_) => true });

    /// Whether the general engine sweep first skips start positions where the
    /// program's *first consuming atom* provably cannot match (`first_atom_node`
    /// + the engine's own `atom_len`). A pattern whose first atom is a literal
    /// or a narrow class (`/the [a-z]+/`, `/0x[0-9a-f]+/`, `/\d+px/`) then
    /// jumps over non-candidates instead of building an `Engine` and calling
    /// `m` at every offset. Default on; `JX_REGEXP_FIRSTU=0` restores the full
    /// sweep in one binary (A/B and kill switch).
    static FIRSTU_ON: std::cell::Cell<bool> = std::cell::Cell::new(
        match std::env::var("JX_REGEXP_FIRSTU") { Ok(v) => v != "0", Err(_) => true });
}

fn program_cache_lookup(pattern:&str,flags:&str)->Option<std::sync::Arc<Regex>>{
    PROGRAM_CACHE.with(|c|{
        c.borrow().get(flags).and_then(|m|m.get(pattern)).cloned()
    })
}

fn program_cache_insert(pattern:&str,flags:&str,re:std::sync::Arc<Regex>){
    PROGRAM_CACHE.with(|c|{
        let mut c=c.borrow_mut();
        let total:usize=c.values().map(|m|m.len()).sum();
        if total>=PROGRAM_CACHE_CAP{c.clear();}
        c.entry(flags.to_string()).or_default().insert(pattern.to_string(),re);
    });
}

#[inline]
fn scan_on()->bool{SCAN_ON.with(|c|c.get())}
#[inline]
fn scan_group_on()->bool{SCAN_GROUP_ON.with(|c|c.get())}
#[inline]
fn anchor_on()->bool{ANCHOR_ON.with(|c|c.get())}
#[inline]
fn literal_on()->bool{LITERAL_ON.with(|c|c.get())}
#[inline]
fn fixed_on()->bool{FIXED_ON.with(|c|c.get())}
#[inline]
fn first_atom_on()->bool{FIRSTU_ON.with(|c|c.get())}

/// The atom a program *must* consume first, or `None`.
///
/// Returns the first `Char`/`Class`/`Any` reached from the root through only
/// zero-width nodes (`Start`, `End`, `WordBoundary`, `Look`, `LookBehind`,
/// `Empty`), single-path wrappers (`Group`, `NonCap`) and a non-empty
/// `Rep` (min ≥ 1, whose first iteration consumes its body's first atom). Any
/// construct that could make a *different* unit be consumed first — alternation,
/// a possibly-empty `Rep` (min 0), a backreference, an inline-modifier group
/// (whose flags `atom_len` does not model), a bare zero-width root — returns
/// `None`, so the caller keeps the full engine sweep. Purely structural; never
/// reads the subject.
///
/// Why this is a *necessary* condition: a match starting at `p` consumes its
/// first unit via exactly this atom, so if the atom does not match at `p` the
/// engine cannot match at `p` either. Skipping such `p` therefore cannot drop a
/// real match; the atom test itself is `Engine::atom_len`, the engine's own
/// single-atom predicate, so the two can never disagree.
fn first_atom_node<'n>(n:&'n Node)->Option<&'n Node>{
    #[inline]
    fn zero_width(n:&Node)->bool{
        matches!(n,Node::Start|Node::End|Node::WordBoundary(_)|Node::Look{..}|Node::LookBehind{..}|Node::Empty)
    }
    match n{
        Node::Char(_)|Node::Class{..}|Node::Any=>Some(n),
        Node::Group{body,..}|Node::NonCap(body)=>first_atom_node(body),
        Node::Rep{body,min,..} if *min>=1=>first_atom_node(body),
        Node::Seq(items)=>{
            for it in items{
                if zero_width(it){continue;}
                return first_atom_node(it);
            }
            None
        }
        _=>None,
    }
}

/// Marker for the two *resource* limits (steps, recursion depth).
///
/// The caps bound catastrophic backtracking; they are not program errors. A
/// cap hit does **not** mean "no match", though: `^(a?){20}a{20}$` exhausts the
/// step cap on a 20-`a` subject and *does* match (node answers `true` in about
/// a millisecond), so translating the marker into `Ok(None)` reported a wrong
/// value — the one failure mode the soundness contract forbids. Both public
/// matchers (`find_utf16_into`, `find`) therefore re-decide a capped search on
/// the pinned spec engine (`Regex::spec_retry`): a match there is that match,
/// and a genuine absence is `Ok(None)`. Only a search that even the spec engine
/// cannot finish inside its hang-guard budget is undecided, and that answers a
/// catchable `RangeError` — never a silent `null`/`false`, never a process
/// exit. The marker itself still never escapes this module.
const LIMIT_MARK: &str = "RegExp: resource limit";

#[inline]
fn is_limit_error(e: &str) -> bool {
    e == LIMIT_MARK
}

/// True for a diagnostic that is an **early error in every mode** of
/// ECMAScript, so no second parser can legitimately accept the pattern.
///
/// `Regex::compile` normally re-tries a pattern the internal parser rejected on
/// the pinned spec engine (it accepts syntax this parser does not implement).
/// The pinned engine is lenient about quantified assertions and about a lone
/// `{n}`, so that fallback would accept `\B?`, `^?`, `$*`, `\b{2}`, `\B{0,2}`
/// and `{1}` — all of which V8 rejects as "Nothing to repeat". These four
/// diagnostics are therefore final.
fn is_definite_early_error(e: &str) -> bool {
    e.starts_with("SyntaxError: nothing to repeat")
        || e.starts_with("SyntaxError: lookbehind cannot be quantified")
        || e.starts_with("SyntaxError: assertion cannot be quantified")
        || e.starts_with("SyntaxError: numbers out of order in {} quantifier")
}

type Cont<'a> = dyn FnMut(&mut Engine, usize) -> Result<Option<usize>, String> + 'a;

/// The code point at unit index `p`, combining a surrogate pair when `unicode`
/// is set. Returns the code point and how many units it spans (1 or 2).
///
/// Without `u`/`v` every atom consumes exactly one code unit, so a surrogate
/// unit is returned on its own — `/^.$/` must not match an astral character,
/// which is two units. With `u`/`v` the pair is folded into one code point.
#[inline]
fn unit_at(units: &[u32], p: usize, unicode: bool) -> Option<(u32, usize)> {
    let u = *units.get(p)?;
    if unicode && (0xD800..0xDC00).contains(&u) {
        if let Some(&lo) = units.get(p + 1) {
            if (0xDC00..0xE000).contains(&lo) {
                return Some((0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00), 2));
            }
        }
    }
    Some((u, 1))
}

/// Combine a lead/trail surrogate pair into its code point.
#[inline]
fn pair_to_cp(hi: u32, lo: u32) -> Option<u32> {
    if (0xD800..0xDC00).contains(&hi) && (0xDC00..0xE000).contains(&lo) {
        Some(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00))
    } else {
        None
    }
}

/// ES §11.3 LineTerminator: LF, CR, LS and PS — the set `.` refuses to match
/// without the `s` flag **and** the set `^`/`$` anchor at with the `m` flag.
///
/// Both uses must share this one predicate. Recognising only `\n` made `m`
/// mode blind to `\r`: `/^b/m.test("a\rb")` answered `false` (node: `true`) and
/// `"a\r\nb".match(/^/gm).length` answered `2` (node: `3` — one anchor after
/// `\r` and one after `\n`, so a CRLF pair contributes two positions, not one).
#[inline]
fn is_line_terminator(u: u32) -> bool {
    matches!(u, 0x0A | 0x0D | 0x2028 | 0x2029)
}

pub struct Engine<'a> {
    re: &'a Regex,
    /// The subject as a flat UTF-16 code-unit sequence. **Every position in
    /// the engine is a unit index**, not a character index: without the `u`
    /// flag an atom such as `.` or `[…]` consumes exactly one code unit, so
    /// `/^.$/` must fail on an astral character (two units) while `/^..$/`
    /// must succeed. `Regex::find` converts the resulting boundaries back to
    /// character indices for the public `Match`.
    units: &'a [u32],
    caps: Vec<Option<(usize, usize)>>,
    steps: u64,
    depth: u32,
    /// Effective flags at the current match position. Equals `re.flags` at the
    /// top level; inline modifier groups `(?ims:…)` / `(?-ims:…)` save, adjust,
    /// and restore it around their body (ES2025 RegExp Modifiers). Only the
    /// `i`/`m`/`s` bits are ever changed; `g`/`y`/`u`/`v`/`d` are whole-pattern.
    eff_flags: Flags,
}

impl<'a> Engine<'a> {
    fn step(&mut self) -> Result<(), String> {
        self.steps += 1;
        if self.steps > STEP_CAP {
            return Err(LIMIT_MARK.to_string());
        }
        Ok(())
    }
    /// Code-unit equality, honouring the effective `i` flag. Case folding is
    /// defined on code points, so a surrogate unit (which has no case) only
    /// ever compares equal to itself.
    #[inline]
    fn ch_eq_u(&self,a:u32,b:u32)->bool{
        a==b||(self.eff_flags.ignore_case&&case_equal(a,b,self.re.flags.unicode))
    }
    /// How many units a single-character atom occupies at `p`, or `None` when
    /// it does not match there. Shared by the recursive matcher and the counted
    /// repetition fast path so the two can never disagree.
    fn atom_len(&self, body: &Node, p: usize) -> Option<usize> {
        let unicode = self.re.flags.unicode;
        match body {
            Node::Char(ch) => {
                let cu = *ch as u32;
                if cu >= 0x10000 {
                    // An astral pattern character matches its own two-unit
                    // UTF-16 encoding, in both modes: `/𐌀/` matches "𐌀"
                    // without the `u` flag too.
                    let mut buf = [0u16; 2];
                    let enc = ch.encode_utf16(&mut buf);
                    if p + 2 > self.units.len() {
                        return None;
                    }
                    if self.units[p] == enc[0] as u32 && self.units[p + 1] == enc[1] as u32 {
                        return Some(2);
                    }
                    if unicode&&self.eff_flags.ignore_case {
                        if let Some(cp) = pair_to_cp(self.units[p], self.units[p + 1]) {
                            if let Some(t) = char::from_u32(cp) {
                                if self.ch_eq_u(cp, cu) || self.ch_eq_u(t as u32, cu) {
                                    return Some(2);
                                }
                            }
                        }
                    }
                    None
                } else {
                    // A BMP pattern character matches exactly one unit; in
                    // `u` mode an astral subject character is one code point
                    // and therefore not a candidate.
                    let (cp, len) = unit_at(self.units, p, unicode)?;
                    if len != 1 {
                        return None;
                    }
                    if self.ch_eq_u(cp, cu) {
                        Some(1)
                    } else {
                        None
                    }
                }
            }
            Node::Any => {
                let (cp, len) = unit_at(self.units, p, unicode)?;
                // Line terminators are all BMP, so testing the first unit is
                // enough even when the atom spans a surrogate pair.
                let is_term = is_line_terminator(cp);
                if self.eff_flags.dot_all || !is_term {
                    Some(len)
                } else {
                    None
                }
            }
            Node::Class { neg, items } => {
                let (cp, len) = unit_at(self.units, p, unicode)?;
                let hit = items
                    .iter()
                    .any(|it| class_item_matches(it, cp, self.eff_flags.ignore_case,unicode));
                // A surrogate unit matches no positive item but DOES satisfy a
                // negated class (`/^[^a]$/` matches a lone surrogate).
                if hit != *neg {
                    Some(len)
                } else {
                    None
                }
            }
            // Guarded by `is_single_char_atom` at the call site.
            _ => None,
        }
    }
    fn m(&mut self, n: &Node, pos: usize, cont: &mut Cont) -> Result<Option<usize>, String> {
        self.step()?;
        self.depth += 1;
        if self.depth > DEPTH_CAP {
            self.depth -= 1;
            return Err(LIMIT_MARK.to_string());
        }
        let r = self.m_inner(n, pos, cont);
        self.depth -= 1;
        r
    }
    fn m_inner(&mut self, n: &Node, pos: usize, cont: &mut Cont) -> Result<Option<usize>, String> {
        match n {
            Node::Empty => cont(self, pos),
            Node::Char(_) | Node::Any | Node::Class { .. } => {
                // All three single-character atoms share one unit-length rule
                // (`atom_len`), so they cannot drift apart.
                match self.atom_len(n, pos) {
                    Some(len) => cont(self, pos + len),
                    None => Ok(None),
                }
            }
            Node::Start => {
                if pos == 0
                    || (self.eff_flags.multiline
                        && pos > 0
                        && is_line_terminator(self.units[pos - 1]))
                {
                    cont(self, pos)
                } else {
                    Ok(None)
                }
            }
            Node::End => {
                if pos == self.units.len()
                    || (self.eff_flags.multiline
                        && pos < self.units.len()
                        && is_line_terminator(self.units[pos]))
                {
                    cont(self, pos)
                } else {
                    Ok(None)
                }
            }
            Node::WordBoundary(neg) => {
                let unicode=self.re.flags.unicode;
                let icase=self.eff_flags.ignore_case;
                let before=pos>0&&regexp_word(self.units[pos-1],icase,unicode);
                let after=pos<self.units.len()&&regexp_word(self.units[pos],icase,unicode);
                if (before != after) != *neg {
                    Ok(None)
                } else {
                    cont(self, pos)
                }
            }
            Node::Group { idx, body } => {
                let save = self.caps[*idx];
                let pos0 = pos;
                let r = self.m(body, pos, &mut |s, p| {
                    s.caps[*idx] = Some((pos0, p));
                    let r = cont(s, p);
                    if matches!(r, Ok(None)) {
                        s.caps[*idx] = save;
                    }
                    r
                })?;
                if r.is_none() {
                    self.caps[*idx] = save;
                }
                Ok(r)
            }
            Node::NonCap(b) => self.m(b, pos, cont),
            Node::Look { neg, body } => {
                // Captures set inside an assertion must not leak out of it:
                // a positive lookahead keeps them only when it succeeds; a
                // negative lookahead that succeeds (body failed) clears them
                // (S15.10.2.8_A2_T1: `/(.*?)a(?!(a+)b\\2c)\\2(.*)/` must report
                // group 2 as undefined, not the failed attempt's text).
                let save: Vec<Option<(usize, usize)>> = self.caps.clone();
                let r = self.m(body, pos, &mut |_s, p| Ok(Some(p)))?;
                let matched = r.is_some();
                if matched != *neg {
                    if *neg {
                        self.caps = save;
                    }
                    cont(self, pos)
                } else {
                    self.caps = save;
                    Ok(None)
                }
            }
            Node::LookBehind { neg, body } => {
                // `(?<=body)` at `pos`: some start s <= pos lets body match
                // text[s..pos] exactly. Try every start (leftmost-longest is
                // not required — existence is).
                let mut found = false;
                // Captures inside a lookbehind follow the same rule as a
                // lookahead: kept only when a positive assertion succeeds,
                // cleared when a negative one succeeds.
                let outer_save: Vec<Option<(usize, usize)>> = self.caps.clone();
                // Start positions from pos downward: the first alternative
                // that can end exactly at pos wins (V8 order), so `(?<=a|ab)`
                // prefers `a` at s=pos-1 over `ab` at s=pos-2.
                for s in (0..=pos).rev() {
                    // A failed start position must not leak its captures
                    // into the successful one (lookBehind/captures).
                    let save: Vec<Option<(usize, usize)>> = self.caps.clone();
                    let r = self.m(body, s, &mut |_e, p| {
                        if p == pos {
                            Ok(Some(p))
                        } else {
                            Ok(None)
                        }
                    })?;
                    if r.is_some() {
                        found = true;
                        break;
                    }
                    self.caps = save;
                }
                if found != *neg {
                    if *neg {
                        self.caps = outer_save;
                    }
                    cont(self, pos)
                } else {
                    self.caps = outer_save;
                    Ok(None)
                }
            }
            Node::Backref(i) => match self.caps[*i] {
                Some((s, e)) => {
                    let glen = e - s;
                    if pos + glen <= self.units.len() {
                        let mut ok = true;
                        for k in 0..glen {
                            if !self.ch_eq_u(self.units[pos + k], self.units[s + k]) {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            cont(self, pos + glen)
                        } else {
                            Ok(None)
                        }
                    } else {
                        Ok(None)
                    }
                }
                None => cont(self, pos),
            },
            Node::BackrefAny(idxs) => {
                // ES2025 duplicate named capture groups. A group that did not
                // participate is NOT a candidate: `/(?:(?<x>a)|(?<x>b))\k<x>/`
                // on "ab" must fail even though group 2 is unset (an ordinary
                // backreference to an unset group would match ""). Only when
                // every group sharing the name is unset does the reference
                // degrade to the empty match.
                let cands: Vec<(usize, usize)> = idxs
                    .iter()
                    .filter_map(|i| self.caps.get(*i).copied().flatten())
                    .collect();
                if cands.is_empty() {
                    return cont(self, pos);
                }
                for (s, e) in cands {
                    let glen = e - s;
                    if pos + glen <= self.units.len() {
                        let mut ok = true;
                        for k in 0..glen {
                            if !self.ch_eq_u(self.units[pos + k], self.units[s + k]) {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let r = cont(self, pos + glen)?;
                            if r.is_some() {
                                return Ok(r);
                            }
                        }
                    }
                }
                Ok(None)
            }
            // Unreachable: `compile` resolves every named backreference to a
            // numeric index before matching. Refuse rather than panic.
            Node::NamedBackref(_) => {
                Err("SyntaxError: unresolved named backreference".into())
            }
            Node::Alt(bs) => {
                for b in bs {
                    if let Some(r) = self.m(b, pos, cont)? {
                        return Ok(Some(r));
                    }
                }
                Ok(None)
            }
            Node::Seq(items) => self.m_seq(items, 0, pos, cont),
            Node::Rep { body, min, max, greedy } => {
                self.m_rep(body, *min, *max, *greedy, pos, 0, cont, group_span(body))
            }
            Node::Modifiers { add, remove, body } => {
                // Save the enclosing effective flags, apply the modifier
                // delta for the body, and restore before the continuation
                // (the "rest of the pattern" must see the OUTER flags, not the
                // group's). The wrapped continuation restores `eff_flags` to
                // `saved` the instant the body fully matches, so sibling atoms
                // after the group are matched with the enclosing flags.
                let saved = self.eff_flags;
                let mut eff = saved;
                eff.ignore_case = (eff.ignore_case || add.ignore_case) && !remove.ignore_case;
                eff.multiline = (eff.multiline || add.multiline) && !remove.multiline;
                eff.dot_all = (eff.dot_all || add.dot_all) && !remove.dot_all;
                self.eff_flags = eff;
                let r = self.m(body, pos, &mut |s, p| {
                    s.eff_flags = saved;
                    cont(s, p)
                });
                self.eff_flags = saved;
                r
            }
        }
    }
    fn m_seq(
        &mut self,
        items: &[Node],
        i: usize,
        pos: usize,
        cont: &mut Cont,
    ) -> Result<Option<usize>, String> {
        if i == items.len() {
            return cont(self, pos);
        }
        self.m(&items[i], pos, &mut |s, p| s.m_seq(items, i + 1, p, &mut *cont))
    }
    #[allow(clippy::too_many_arguments)]
    fn m_rep(
        &mut self,
        body: &Node,
        min: u32,
        max: Option<u32>,
        greedy: bool,
        pos: usize,
        count: u32,
        cont: &mut Cont,
        // Capture-group indices inside `body`, as a contiguous `(low, high)`
        // range. Every iteration of a quantifier starts from a clean slate for
        // the groups it contains: a group that participated in an earlier
        // iteration but not in the last one must read back as `undefined`
        // (`/(z)((a+)?(b+)?(c))*/.exec("zaacbbbcac")[4]`), not as the stale
        // text it matched before.
        span: Option<(usize, usize)>,
    ) -> Result<Option<usize>, String> {
        self.step()?;
        // Fast path: a body that matches exactly one character and records no
        // captures can be counted in a loop. Without this, `\p{ASCII}+` over a
        // million-character string recurses once per character and hits the
        // depth cap. The body is a pure function of the character, so counting
        // the run up front and then trying the continuation at each admissible
        // length is exactly the backtracking order the recursive form produces.
        if is_single_char_atom(body) {
            return self.m_rep_char(body, min, max, greedy, pos, count, cont);
        }
        let can_cont = max.map_or(true, |m| count < m);
        // An iteration that consumes nothing cannot make progress: recursing
        // on it would loop until the depth cap (`/(a?b??)*/`). Once `min` is
        // satisfied the repetition is finished, so refuse the empty iteration
        // and let the body's own backtracking look for a longer match.
        // Note `count >= min`, not `count + 1 >= min`: a quantifier whose
        // minimum is not yet met MUST be allowed one empty iteration, or
        // `(a*)+` could never match the empty string (`/(a*)+/.exec("")` is
        // `["", ""]`, not null).
        let empty_done = |count: u32, min: u32, p: usize, pos: usize| -> bool {
            p == pos && count >= min
        };
        if greedy {
            if can_cont {
                // A new iteration must not inherit the previous one's
                // captures. Snapshot them first so a failed iteration can be
                // rolled back exactly (the "stop here" path below then sees
                // the state at the end of the last *successful* iteration).
                let saved = span.map(|_| self.caps.clone());
                clear_group_span(&mut self.caps, span);
                let r = self.m(body, pos, &mut |s, p| {
                    if empty_done(count, min, p, pos) {
                        return Ok(None);
                    }
                    s.m_rep(body, min, max, greedy, p, count + 1, &mut *cont, span)
                })?;
                if r.is_some() {
                    return Ok(r);
                }
                if let Some(s) = saved {
                    self.caps = s;
                }
            }
            if count >= min {
                cont(self, pos)
            } else {
                Ok(None)
            }
        } else {
            if count >= min {
                let r = cont(self, pos)?;
                if r.is_some() {
                    return Ok(r);
                }
            }
            if can_cont {
                let saved = span.map(|_| self.caps.clone());
                clear_group_span(&mut self.caps, span);
                self.m(body, pos, &mut |s, p| {
                    if empty_done(count, min, p, pos) {
                        return Ok(None);
                    }
                    s.m_rep(body, min, max, greedy, p, count + 1, &mut *cont, span)
                })
            } else {
                Ok(None)
            }
        }
    }

    /// Repetition of a single-character atom, counted iteratively.
    ///
    /// `count` repetitions have already been consumed before `pos`; this counts
    /// how many more the body accepts, then offers the continuation each
    /// admissible total — longest-first when greedy, shortest-first when lazy.
    fn m_rep_char(
        &mut self,
        body: &Node,
        min: u32,
        max: Option<u32>,
        greedy: bool,
        pos: usize,
        count: u32,
        cont: &mut Cont,
    ) -> Result<Option<usize>, String> {
        let start = pos;
        let mut extra: u32 = 0;
        // Unit position after each admissible repetition count. Without the
        // `u` flag every atom is exactly one unit, so this stays empty and the
        // position is just `start + j`; with it an astral character spans two
        // units and the offsets must be recorded.
        let mut ends: Vec<usize> = Vec::new();
        let mut p = pos;
        while max.map_or(true, |m| count + extra < m) {
            self.step()?;
            let Some(len) = self.atom_len(body, p) else {
                break;
            };
            p += len;
            extra += 1;
            if self.re.flags.unicode {
                ends.push(p);
            }
        }
        // Walk the admissible lengths in backtracking order (longest first for
        // greedy, shortest first for lazy) without materialising an index Vec:
        // this runs once per attempted start position, so an allocation here is
        // an allocation on the O(len) scan of an unanchored search.
        let mut j: u32 = if greedy { extra } else { 0 };
        loop {
            let n = count + j;
            if n >= min {
                let at = if self.re.flags.unicode {
                    // `ends[j-1]` is the position after `j` repetitions;
                    // `j == 0` is `start`, which `ends` does not record.
                    if j == 0 {
                        start
                    } else {
                        ends[j as usize - 1]
                    }
                } else {
                    start + j as usize
                };
                let r = cont(self, at)?;
                if r.is_some() {
                    return Ok(r);
                }
            }
            if greedy {
                if j == 0 {
                    break;
                }
                j -= 1;
            } else {
                if j == extra {
                    break;
                }
                j += 1;
            }
        }
        Ok(None)
    }
}

/// A program shape that consumes a *constant* number of code units and has no
/// groups, anchors, alternation or repetition inside it: a single one-unit
/// atom, or a `Seq` of only one-unit atoms (BMP literals, `Class`, `Any`).
/// Seen through `FixedAtoms`, every such program is "match unit `i` at
/// `p + i` for `i` in `0..len`", so a match starting at `p` exists iff all
/// atoms match there — the same test the recursive engine performs, without
/// building an `Engine` per start position.
enum FixedAtoms<'n> {
    One(&'n Node),
    Many(&'n [Node]),
}

impl<'n> FixedAtoms<'n> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            FixedAtoms::One(_) => 1,
            FixedAtoms::Many(items) => items.len(),
        }
    }
    #[inline]
    fn atom(&self, i: usize) -> &'n Node {
        match self {
            FixedAtoms::One(n) => n,
            FixedAtoms::Many(items) => &items[i],
        }
    }
}

impl Regex {
    /// Named capture order for the external engine. Parsing only group
    /// delimiters keeps this allocation on the rare fallback path.
    fn fallback_group_names(pattern: &str, unicode_sets: bool) -> Vec<(String, usize)> {
        let chars: Vec<char> = pattern.chars().collect();
        let mut i=0;
        let mut classes=0usize;
        let mut n=0usize;
        let mut names=Vec::new();
        while i<chars.len() {
            if chars[i]=='\\' {i+=2;continue;}
            if chars[i]=='[' {
                if classes==0 || unicode_sets {classes+=1}
                i+=1;continue;
            }
            if chars[i]==']' && classes>0 {classes-=1;i+=1;continue;}
            if classes==0 && chars[i]=='(' {
                if chars.get(i+1)==Some(&'?') {
                    if chars.get(i+2)==Some(&'<') {
                        if !matches!(chars.get(i+3),Some('='|'!')) {
                            n+=1;
                            let start=i+3;
                            let mut end=start;
                            while end<chars.len() && chars[end]!='>' {end+=1;}
                            if end<chars.len() {
                                names.push((chars[start..end].iter().collect(),n));
                            }
                        }
                    }
                } else {n+=1}
            }
            i+=1;
        }
        names
    }

    fn external_compile(pattern:&str, flags:&str, fl:Flags) -> Result<Self,String> {
        let mut builder=corvus_regex_ecma262::RegexBuilder::new(pattern);
        // Hang-guard only: ECMAScript defines no match time limit, so a match
        // that is merely expensive must still answer. This engine's own
        // property-escape suite (RGI_Emoji) legitimately needs ~150ms of
        // matching, and the corvus matcher enforces its budget in wall-clock
        // time — so a tight limit turns ordinary CPU contention into a
        // spurious `RangeError` (a spec deviation: no such error exists).
        // 2s is a ~13x margin over the heaviest measured legitimate match
        // while still bounding a catastrophic-backtracking pattern.
        builder.flags(flags)
            .match_timeout(Some(std::time::Duration::from_millis(2000)));
        let external=builder.build().map_err(|e|format!("SyntaxError: {e}"))?;
        Ok(Self{
            root:Node::Empty,flags:fl,ngroups:external.captures_len().saturating_sub(1),
            names:Self::fallback_group_names(pattern,flags.contains('v')),
            source:pattern.to_string(),
            flags_text:flags.to_string(),
            external:Some(external),
            lit:None
        })
    }

    pub fn compile(pattern: &str, flags: &str) -> Result<Regex, String> {
        let fl = Flags::parse(flags)?;
        // /v Unicode Sets requires string-valued Unicode properties, nested
        // class set operations, and intersection/difference. The older JX
        // parser may accept them as literal syntax and silently miscompile.
        // Prefer the spec engine for this mode, while keeping the original
        // matcher as the established fast path for all other accepted syntax.
        if flags.contains('v') {
            if let Ok(native)=Self::external_compile(pattern,flags,fl) {
                return Ok(native);
            }
        }
        // ClassEscape cannot be a range endpoint. Annex B accepts it as
        // three independent atoms; the older parser can accidentally
        // reinterpret the hyphen and following character as another range.
        // Detect only actual class escapes inside legacy character classes.
        if !fl.unicode&&pattern.as_bytes().contains(&b'-'){
            let mut in_class=false;
            let mut chars=pattern.chars().peekable();
            let mut previous_dash=false;
            while let Some(c)=chars.next(){
                if c=='\\'{
                    let escaped=chars.next();
                    if in_class&&matches!(escaped,Some('d'|'D'|'w'|'W'|'s'|'S'))
                        &&(previous_dash||chars.peek()==Some(&'-')){
                        return Self::external_compile(pattern,flags,fl);
                    }
                    previous_dash=false;
                }else{
                    if c=='['&&!in_class{in_class=true;}else if c==']'&&in_class{in_class=false;}
                    previous_dash=in_class&&c=='-';
                }
            }
        }
        // If the JX parser rejects other syntax the full-spec parser accepts,
        // use the external engine only for that unsupported pattern.
        let parsed=(|| -> Result<Regex,String> {
        let chars: Vec<char> = pattern.chars().collect();
        // Two things need the whole pattern before they can be decided:
        //   * a `\k<name>` backreference may name a group that appears *later*
        //     in the pattern (a legal forward reference), and an undefined
        //     name falls back to a literal only when the pattern names no
        //     group at all;
        //   * a `\N` decimal escape is a backreference when N does not exceed
        //     the *total* group count (again possibly a forward reference),
        //     and a legacy octal escape otherwise.
        // Patterns without either construct (the overwhelming majority) parse
        // exactly once.
        let needs_scout = chars.windows(3).any(|w| w == ['\\', 'k', '<'])
            || chars.windows(2).any(|w| w[0] == '\\' && w[1].is_ascii_digit());
        let mut names: Vec<(String, usize)> = Vec::new();
        let mut total_groups = 0usize;
        if needs_scout {
            let mut scout = Parser {
                chars: chars.clone(),
                pos: 0,
                ngroups: 0,
                names: Vec::new(),
                unicode: fl.unicode,
                complete: false,
                total_groups: 0,
                alt_path: Vec::new(),
                name_paths: Vec::new(),
            };
            scout.parse_alt()?;
            names = scout.names;
            total_groups = scout.ngroups;
        }
        let mut p = Parser {
            chars,
            pos: 0,
            ngroups: 0,
            names,
            unicode: fl.unicode,
            complete: true,
            total_groups,
            alt_path: Vec::new(),
            name_paths: Vec::new(),
        };
        let root = p.parse_alt()?;
        if p.pos != p.chars.len() {
            return Err("SyntaxError: unmatched ')'".into());
        }
        // Safety net: the re-parse above resolves every named backreference.
        // Anything left over names no group in the pattern, which is a
        // SyntaxError (ES §22.2.1: the name must be in the group specifiers).
        let names = p.names;
        let mut root = root;
        resolve_named_backrefs(&mut root, &names)?;
        let lit = Self::literal_units(&root, fl.unicode, fl.ignore_case);
        Ok(Regex {
            root,
            flags: fl,
            ngroups: p.ngroups,
            names,
            source: pattern.to_string(),
            flags_text: flags.to_string(),
            external: None,
            lit,
        })
        })();
        match parsed {
            Ok(custom)=>{
                // The forward-search approximation for lookbehind does not
                // implement backwards greedy matching or capture ordering.
                // Use the pinned ECMA-262 backend for these assertions only.
                fn has_lookbehind(n:&Node)->bool{
                    match n{
                        Node::LookBehind{..}=>true,
                        Node::Group{body,..}|Node::NonCap(body)|Node::Look{body,..}
                        |Node::Rep{body,..}|Node::Modifiers{body,..}=>has_lookbehind(body),
                        Node::Seq(nodes)|Node::Alt(nodes)=>nodes.iter().any(has_lookbehind),
                        _=>false,
                    }
                }
                if (pattern.contains("(?<=")||pattern.contains("(?<!"))&&has_lookbehind(&custom.root){
                    let mut native=Self::external_compile(pattern,flags,fl)?;
                    native.names=custom.names;
                    Ok(native)
                }else{Ok(custom)}
            },
            Err(old_error)=>{
                // A definite early error is never re-tried on the pinned
                // engine: it accepts a few shapes ECMAScript forbids in every
                // mode (`\B?`, `^?`, `{1}`, `a**`), so falling back would
                // resurrect exactly the patterns the parser just rejected.
                if is_definite_early_error(&old_error) {
                    return Err(old_error);
                }
                // The original error is authoritative if both parsers reject:
                // this preserves existing negative Test262 behavior.
                Self::external_compile(pattern,flags,fl).or(Err(old_error))
            }
        }
    }

    /// `Regex::compile` with **program reuse**: the parsed/compiled program for
    /// `(source, flags)` is cached process-wide and handed back as a shared
    /// `Arc`, so repeated evaluation of the same pattern — a regex literal in a
    /// loop (`/x+g` evaluates `new RegExp("x+","g")` on every iteration), or
    /// `new RegExp(sameSource)` — does not re-parse and re-analyse it.
    ///
    /// **What is shared is only the immutable program.** A `Regex` holds no
    /// mutable state: `lastIndex`, `global`, `sticky` behaviour and the match
    /// results all live in the RegExp *object's* own slots and in the
    /// per-call `Engine`. Two distinct objects produced from the same literal
    /// therefore still have independent `lastIndex` and independent identity
    /// (ES §22.2.3.1: a literal creates a new object on each evaluation).
    pub fn compile_shared(pattern:&str,flags:&str)->Result<std::sync::Arc<Regex>,String>{
        use std::sync::Arc;
        if let Some(hit)=program_cache_lookup(pattern,flags){return Ok(hit);}
        let compiled=Arc::new(Self::compile(pattern,flags)?);
        program_cache_insert(pattern,flags,compiled.clone());
        Ok(compiled)
    }

    /// `find_utf16` with caller-owned scratch buffers.
    ///
    /// The global replace/exec loops call this once per match, so rebuilding
    /// the code-point view of the subject on every call makes such a loop
    /// quadratic in the subject length (and allocates per match). Reusing one
    /// unit buffer and one capture buffer keeps it linear and allocation-free
    /// after the first match. Behaviour is identical to `find_utf16`.
    pub fn find_utf16_into(
        &self,
        text:&[u16],
        start:usize,
        sticky:bool,
        units_buf:&mut Vec<u32>,
        caps_buf:&mut Vec<Option<(usize,usize)>>,
    )->Result<Option<Match>,String>{
        if start>text.len(){return Ok(None);}
        if let Some(native)=&self.external{
            let caps=native.captures_at_utf16(text,start).map_err(|e|format!("RangeError: RegExp match failed: {e}"))?;
            let Some(caps)=caps else{return Ok(None)};
            let full=caps.get_match();
            if sticky&&full.start()!=start{return Ok(None);}
            let groups=caps.iter().map(|c|c.map(|g|(g.start(),g.end()))).collect();
            return Ok(Some(Match{start:full.start(),end:full.end(),groups,names:self.names.clone()}));
        }
        units_buf.clear();
        units_buf.extend(text.iter().map(|u|*u as u32));
        self.find_view_into(text,units_buf,start,sticky,caps_buf)
    }

    /// Re-decide, on the pinned spec engine, a search the internal matcher had
    /// to abandon at `STEP_CAP`/`DEPTH_CAP`.
    ///
    /// The spec engine is the one the `v` flag and every unsupported construct
    /// already route to (`external_compile`), so this is not a second matcher:
    /// it is the same fallback, reached from the cap instead of from the
    /// parser. It answers the question the cap left open — a match is returned
    /// as that match and an absence as `Ok(None)` — which is exactly what the
    /// old `Ok(None)` translation got wrong for `^(a?){20}a{20}$`.
    ///
    /// A pattern the fallback engine also cannot finish is genuinely
    /// undecided: it answers a catchable `RangeError` (never a silent
    /// `null`/`false`, never an abort). Node has no match deadline at all, so
    /// for such a pattern it either answers eventually or never; an engine
    /// that must stay responsive reports the resource failure instead of
    /// inventing an answer.
    fn spec_retry(&self,text:&[u16],start:usize,sticky:bool)->Result<Option<Match>,String>{
        let wrapper=Self::external_compile(&self.source,&self.flags_text,self.flags)
            .map_err(|e|format!(
                "RangeError: RegExp match exceeded the engine step limit and the fallback engine rejected the pattern ({e})"))?;
        let Some(native)=wrapper.external.as_ref() else{
            return Err(
                "RangeError: RegExp match exceeded the engine step limit (no fallback engine)".into()
            );
        };
        let caps=native.captures_at_utf16(text,start)
            .map_err(|e|format!("RangeError: RegExp match exceeded the engine step limit ({e})"))?;
        let Some(caps)=caps else{return Ok(None)};
        let full=caps.get_match();
        if sticky&&full.start()!=start{return Ok(None);}
        let groups=caps.iter().map(|c|c.map(|g|(g.start(),g.end()))).collect();
        Ok(Some(Match{start:full.start(),end:full.end(),groups,names:self.names.clone()}))
    }

    /// Units of a program that is exactly one literal character, or a
    /// non-empty sequence of only literal characters, under non-Unicode,
    /// non-ignore-case matching. Every such atom consumes exactly one code
    /// unit, so the whole program is a fixed unit string to search for.
    /// `None` otherwise (compositions, anchors, quantifiers, astral, `i`/`u`).
    fn literal_units(root:&Node,unicode:bool,icase:bool)->Option<Vec<u32>>{
        if unicode||icase{return None;}
        let one=|c:char|->Option<u32>{
            let u=c as u32;
            if u>=0x10000{None}else{Some(u)}
        };
        match root{
            Node::Char(c)=>Some(vec![one(*c)?]),
            Node::Seq(items) if !items.is_empty()=>{
                let mut v=Vec::with_capacity(items.len());
                for n in items{
                    match n{Node::Char(c)=>v.push(one(*c)?),_=>return None}
                }
                Some(v)
            }
            _=>None,
        }
    }

    /// Direct scan for a pure literal pattern (see `Regex::literal_units`).
    ///
    /// A literal has no groups, anchors, alternation or repetition, so the
    /// match at start `p` exists iff `units[p..p+n]` equals the literal, and
    /// the leftmost match at or after `start` is the first such `p`. Finding
    /// it with a tight first-unit skip stops the engine's O(pattern) compare
    /// from running at every non-candidate position, and never builds an
    /// `Engine`, a `Cont` closure or does step accounting. The answer is the
    /// same `Match` the engine would return (`groups[0]` only).
    ///
    /// `None` means "shape does not apply — use the engine"; the decision is
    /// purely structural (the compile-time `lit`) and never depends on the
    /// subject.
    fn try_literal_scan(&self,units:&[u32],start:usize,sticky:bool)->Option<Option<Match>>{
        let lit=self.lit.as_deref()?;
        let n=lit.len();
        if n==0{return None;}
        let make=|p:usize|->Match{
            let end=p+n;
            let mut groups=vec![None;self.ngroups+1];
            groups[0]=Some((p,end));
            let names=if self.names.is_empty(){Vec::new()}else{self.names.clone()};
            Match{start:p,end,groups,names}
        };
        if sticky{
            if start+n<=units.len()&&&units[start..start+n]==lit{
                return Some(Some(make(start)));
            }
            return Some(None);
        }
        if units.len()<n{return Some(None);}
        let last=units.len()-n; // highest index at which a match can start
        let first=lit[0];
        let mut p=start;
        while p<=last{
            while p<=last&&units[p]!=first{p+=1;}
            if p>last{return Some(None);}
            if &units[p..p+n]==lit{return Some(Some(make(p)));}
            p+=1;
        }
        Some(None)
    }

    /// View a program as a fixed run of single-unit atoms, or `None`.
    ///
    /// Accepted shapes (all in *non-Unicode* mode, where every atom below
    /// consumes exactly one code unit):
    ///   * one bare atom: `Char` (BMP), `Class`, `Any`;
    ///   * a non-empty `Seq` whose every element is such an atom;
    ///   * either of the above wrapped in exactly one capturing group
    ///     (`/([a-z][0-9])/`), whose index is returned alongside.
    ///
    /// Anything else — a quantifier, an anchor, a lookaround, a backreference,
    /// an alternation, a non-capturing group, an astral literal, or Unicode
    /// mode — returns `None`, so `try_fixed_scan` never applies and the engine
    /// keeps the semantics. The check is purely structural (program shape and
    /// flags); it never depends on the subject.
    fn fixed_run<'n>(&'n self) -> Option<(FixedAtoms<'n>, Option<usize>)> {
        fn one_unit_atom(n: &Node) -> bool {
            match n {
                // An astral `Char` spans two units even without `u`, so it is
                // not a one-unit atom; only BMP literals qualify.
                Node::Char(c) => (*c as u32) < 0x10000,
                Node::Any | Node::Class { .. } => true,
                _ => false,
            }
        }
        fn run<'n>(n: &'n Node) -> Option<FixedAtoms<'n>> {
            match n {
                Node::Seq(items)
                    if !items.is_empty()
                        && items.iter().all(one_unit_atom) =>
                {
                    Some(FixedAtoms::Many(items.as_slice()))
                }
                _ if one_unit_atom(n) => Some(FixedAtoms::One(n)),
                _ => None,
            }
        }
        match &self.root {
            Node::Group { idx, body } => run(body).map(|a| (a, Some(*idx))),
            other => run(other).map(|a| (a, None)),
        }
    }

    /// Direct scan for a fixed-length run of one-unit atoms (see
    /// `Regex::fixed_run`): `/[a-z][0-9]/`, `/a.b/`, `/0x[0-9a-f][0-9a-f]/`,
    /// `/[0-9]/`, and the single-capture forms of these.
    ///
    /// Such a program matches at `p` iff atom `i` matches `units[p + i]` for
    /// every `i`, and the leftmost match at or after `start` is the first such
    /// `p`. That is exactly `Engine::m_seq` followed by the accepting
    /// continuation, computed here with one reused `atom_len` and no
    /// per-start `Engine` construction, no `Cont` closures and no step/depth
    /// accounting. When the leading atom is a literal `Char` and matching is
    /// case-sensitive, the scan first skips to the next position holding that
    /// unit — the same first-unit skip `try_literal_scan` uses.
    ///
    /// `None` means "shape does not apply — use the engine". Both results are
    /// identical: `atom_len` is the engine's own single-atom test, and the
    /// fixed length means the only success end is `p + len`.
    fn try_fixed_scan(&self,units:&[u32],start:usize,sticky:bool)->Option<Option<Match>>{
        if !fixed_on()||self.external.is_some()||self.flags.unicode{return None;}
        let (atoms,group_idx)=self.fixed_run()?;
        let k=atoms.len();
        // The per-position work is O(k); keep it bounded so an absurdly long
        // fixed program sweeps nothing worse than the engine would.
        if k==0||k>256{return None;}
        // One throwaway engine (no caps, no steps) only to reuse `atom_len`,
        // the single definition of "does this one-unit atom match here".
        let eng=Engine{re:self,units,caps:Vec::new(),steps:0,depth:0,eff_flags:self.flags};
        let matches_at=|p:usize|->bool{
            (0..k).all(|i| eng.atom_len(atoms.atom(i), p+i).is_some())
        };
        let make=|p:usize|->Match{
            let end=p+k;
            let mut groups=vec![None;self.ngroups+1];
            groups[0]=Some((p,end));
            if let Some(idx)=group_idx{groups[idx]=Some((p,end));}
            let names=if self.names.is_empty(){Vec::new()}else{self.names.clone()};
            Match{start:p,end,groups,names}
        };
        if units.len()<k{return Some(None);}
        let last=units.len()-k;
        if sticky{
            if start<=last&&matches_at(start){return Some(Some(make(start)));}
            return Some(None);
        }
        if start>last{return Some(None);}
        // First-unit skip is only sound when the leading atom is a literal and
        // matching is case-sensitive (with `i`, other units can equal it).
        if !self.flags.ignore_case {
            if let Node::Char(c)=atoms.atom(0){
                let first=*c as u32;
                let mut p=start;
                while p<=last{
                    while p<=last&&units[p]!=first{p+=1;}
                    if p>last{return Some(None);}
                    if matches_at(p){return Some(Some(make(p)));}
                    p+=1;
                }
                return Some(None);
            }
        }
        let mut p=start;
        while p<=last{
            if matches_at(p){return Some(Some(make(p)));}
            p+=1;
        }
        Some(None)
    }

    /// Direct scan for the common top-level shapes "one repeated one-unit atom":
    /// `/[a-z]+/g`, `/\d+/`, `/\s+/g`, `/[^"]*/`, and a *single capturing group*
    /// wrapping one (`/([a-z]+)/`, `/(\w+)/`, ...). Such a root is a `Rep`
    /// whose body is a `Class` or `Any` (which in non-Unicode mode always
    /// consumes exactly one code unit), or a `Group` directly over such a `Rep`.
    /// The whole program is then "the longest/shortest run of matching units at
    /// the leftmost admissible start" — precisely what `Engine::m_rep_char`
    /// yields at the top level, whose continuation accepts the first admissible
    /// length. Computing it directly skips building an `Engine`, the per-node
    /// dynamic dispatch, and the per-attempt bookkeeping for every start
    /// position of an unanchored scan. For a group root the group's capture is
    /// the whole matched run (the same `(start,end)` the engine records under
    /// `idx`), so both forms reduce to the same scan.
    ///
    /// `None` means "shape does not apply — use the engine"; the decision is
    /// purely structural (root kind, flags) and never depends on the subject.
    /// Both results are identical: the unit lengths are 1 by construction, so a
    /// run of `n` matching units is a run of `n` atoms.
    fn try_repeat_scan(&self,units:&[u32],start:usize,sticky:bool)->Option<Option<Match>>{
        if self.external.is_some()||self.flags.unicode{return None;}
        let (rep_body,min,max,greedy,group_idx)=match &self.root{
            Node::Rep{body,min,max,greedy}=>{
                if !matches!(&**body,Node::Class{..}|Node::Any){return None;}
                (body,*min,*max,*greedy,None)
            }
            Node::Group{idx,body}=>{
                if !scan_group_on(){return None;}
                let Node::Rep{body:rep,min,max,greedy}=&**body else{return None;};
                if !matches!(&**rep,Node::Class{..}|Node::Any){return None;}
                (rep,*min,*max,*greedy,Some(*idx))
            }
            _=>return None,
        };
        // A throwaway engine (no caps, no steps) only to reuse `atom_len`, the
        // single definition of "does this one-unit atom match here".
        let eng=Engine{re:self,units,caps:Vec::new(),steps:0,depth:0,eff_flags:self.flags};
        let run_at=|p:usize|->usize{
            let mut q=p;
            let mut n:u32=0;
            while max.map_or(true,|m|n<m){
                match eng.atom_len(rep_body,q){
                    Some(1)=>{q+=1;n+=1;}
                    _=>break,
                }
            }
            n as usize
        };
        let need=min as usize;
        let (mstart,count)=if need==0{
            // An empty match is admissible everywhere, so the leftmost start is
            // `start` itself.
            (start,run_at(start))
        }else{
            let mut p=start;
            loop{
                if p>=units.len(){return Some(None);}
                let c=run_at(p);
                if c>=need{break (p,c);}
                if sticky{return Some(None);}
                p+=1;
            }
        };
        let end=if greedy{mstart+count}else{mstart+need};
        let mut groups=vec![None;self.ngroups+1];
        groups[0]=Some((mstart,end));
        if let Some(idx)=group_idx{groups[idx]=Some((mstart,end));}
        let names=if self.names.is_empty(){Vec::new()}else{self.names.clone()};
        Some(Some(Match{start:mstart,end,groups,names}))
    }

    /// `find_utf16_into` over a code-unit view the caller materialised once.
    ///
    /// `units` must be exactly `text` mapped through `u16 as u32` (same
    /// length, same order). Regex loops that attempt a match many times on
    /// one subject — `@@split`'s per-position sticky attempts, a global
    /// replace/`exec` loop — must hoist the view and call this, because
    /// `find_utf16_into` rebuilds the whole view on every call, which makes
    /// such a loop quadratic in the subject length.
    ///
    /// Matching behaviour is identical to `find_utf16_into` for the same
    /// `text`/`start`/`sticky`: the view is only a cache of the `u16 -> u32`
    /// widening, never a different subject.
    pub fn find_view_into(
        &self,
        text:&[u16],
        units:&[u32],
        start:usize,
        sticky:bool,
        caps_buf:&mut Vec<Option<(usize,usize)>>,
    )->Result<Option<Match>,String>{
        if start>text.len()||units.len()!=text.len(){return Ok(None);}
        if let Some(native)=&self.external{
            let caps=native.captures_at_utf16(text,start).map_err(|e|format!("RangeError: RegExp match failed: {e}"))?;
            let Some(caps)=caps else{return Ok(None)};
            let full=caps.get_match();
            if sticky&&full.start()!=start{return Ok(None);}
            let groups=caps.iter().map(|c|c.map(|g|(g.start(),g.end()))).collect();
            return Ok(Some(Match{start:full.start(),end:full.end(),groups,names:self.names.clone()}));
        }
        if scan_on(){
            if let Some(r)=self.try_repeat_scan(units,start,sticky){return Ok(r);}
        }
        if literal_on(){
            if let Some(r)=self.try_literal_scan(units,start,sticky){return Ok(r);}
        }
        if let Some(r)=self.try_fixed_scan(units,start,sticky){return Ok(r);}
        let mut from=start;
        // In Unicode mode a starting low surrogate that follows a high
        // surrogate identifies the same code point (RegExpBuiltinExec).
        if self.flags.unicode&&from>0&&from<units.len()&&
            (0xd800..=0xdbff).contains(&units[from-1])&&(0xdc00..=0xdfff).contains(&units[from]){from-=1;}
        // A pattern whose first element is a non-multiline `^` can only match at
        // position 0. The spec search still begins at `start`, so any start past
        // 0 has no answer; try position 0 at most once instead of sweeping every
        // offset. (The surrogate rule above may have moved `from` back to 0.)
        let anchored_start=anchor_on()&&!self.flags.multiline&&match &self.root{
            Node::Start=>true,
            Node::Seq(items)=>matches!(items.first(),Some(Node::Start)),
            _=>false,
        };
        if anchored_start&&from!=0{return Ok(None);}
        // First-atom skip (`JX_REGEXP_FIRSTU`): a start where the program's
        // first consuming atom cannot match can never begin a match, so jump
        // over it instead of building an `Engine` and calling `m` there. The
        // predicate is the engine's own `atom_len`, so it can never disagree
        // with the matcher. Restricted to non-Unicode mode (the +1 sweep here
        // is unit-aligned) and to the unanchored case (`anchored_start` already
        // tries only position 0). Fail-closed: `first_atom_node` returns `None`
        // for any shape it cannot prove, leaving the full sweep.
        let first_node=if first_atom_on()&&!self.flags.unicode&&!anchored_start{first_atom_node(&self.root)}else{None};
        // The first-atom probe is STATELESS: `atom_len` takes `&self` and never
        // touches `steps`/`depth`/`caps`. Build it ONCE for the whole scan
        // instead of once per start position — on an unanchored non-match scan
        // this loop advances `from` up to `units.len()` times, so the per-
        // position `Engine` build was pure O(len) overhead (the "O(len) compare"
        // on a scan the brief names) with no answer to change.
        let probe=first_node.map(|_|Engine{re:self,units,caps:Vec::new(),steps:0,depth:0,eff_flags:self.flags});
        loop{
            if let (Some(node),Some(probe))=(first_node,probe.as_ref()){
                if sticky{
                    if from>=units.len()||probe.atom_len(node,from).is_none(){return Ok(None);}
                }else{
                    while from<units.len()&&probe.atom_len(node,from).is_none(){from+=1;}
                    if from>=units.len(){return Ok(None);}
                }
            }
            caps_buf.clear();
            caps_buf.resize(self.ngroups+1,None);
            let mut eng=Engine{re:self,units,caps:std::mem::take(caps_buf),steps:0,depth:0,eff_flags:self.flags};
            // A resource-limit hit is NOT "no match" (see `LIMIT_MARK`): the
            // capped search is re-decided on the spec engine instead.
            let hit=match eng.m(&self.root,from,&mut |_s,end|Ok(Some(end))){
                Ok(hit)=>hit,
                Err(e) if is_limit_error(&e)=>return self.spec_retry(text,start,sticky),
                Err(e)=>return Err(e),
            };
            if let Some(end)=hit{
                eng.caps[0]=Some((from,end));
                return Ok(Some(Match{start:from,end,groups:std::mem::take(&mut eng.caps),names:self.names.clone()}));
            }
            // Hand the buffer back so the next attempt reuses its capacity.
            *caps_buf=eng.caps;
            if sticky||anchored_start||from>=units.len(){return Ok(None);}
            from+=if self.flags.unicode&&(0xd800..=0xdbff).contains(&units[from])&&units.get(from+1).is_some_and(|u|(0xdc00..=0xdfff).contains(u)){2}else{1};
        }
    }

    /// Exact ECMAScript code-unit offsets. Unlike the legacy character-index
    /// adapter, this API never rounds a match across surrogate boundaries.
    pub fn find_utf16(&self,text:&[u16],start:usize,sticky:bool)->Result<Option<Match>,String>{
        let mut units_buf=Vec::new();
        let mut caps_buf=Vec::new();
        self.find_utf16_into(text,start,sticky,&mut units_buf,&mut caps_buf)
    }

    /// Leftmost match at or after `start` (char index). With `sticky`, only a
    /// match starting exactly at `start` counts.
    pub fn find(&self, text: &str, start: usize, sticky: bool) -> Result<Option<Match>, String> {
        if let Some(native)=&self.external {
            // Public JX match ranges are character indices. For full Unicode
            // text, use a UTF-16 indexed search and convert at boundaries.
            let mut units=Vec::<u16>::with_capacity(text.len());
            let mut positions=Vec::<(usize,usize)>::with_capacity(text.chars().count()+1);
            positions.push((0,0));
            for ch in text.chars() {
                let mut buf=[0_u16;2];
                let encoded=ch.encode_utf16(&mut buf);
                units.extend_from_slice(encoded);
                positions.push((units.len(),positions.len()));
            }
            let start16=positions.get(start).map(|p|p.0).unwrap_or(units.len());
            let captures=native.captures_at_utf16(&units,start16)
                .map_err(|e|format!("RangeError: RegExp match failed: {e}"))?;
            let Some(caps)=captures else{return Ok(None)};
            let to_char=|p:usize|->Result<usize,String>{
                positions.binary_search_by_key(&p,|x|x.0)
                    .map(|i|positions[i].1)
                    .map_err(|_|"RangeError: unsupported half-surrogate RegExp match".into())
            };
            let full=caps.get_match();
            if sticky && full.start()!=start16 {return Ok(None)}
            let mut groups=Vec::with_capacity(caps.len());
            for capture in caps.iter() {
                groups.push(match capture {
                    None=>None,
                    Some(g)=>Some((to_char(g.start())?,to_char(g.end())?))
                });
            }
            return Ok(Some(Match {
                start:to_char(full.start())?,end:to_char(full.end())?,
                groups,names:self.names.clone()
            }));
        }
        // The engine matches on UTF-16 code units. When every character is a
        // single unit — the common BMP case, and the only case the interpreter
        // routes here (non-BMP text goes to `find_utf16`) — the unit and
        // character index spaces coincide, so the two translation tables are
        // identity maps and are skipped. Only genuinely non-BMP text builds and
        // pays for them.
        let mut units: Vec<u32> = Vec::with_capacity(text.len());
        let mut char_count = 0usize;
        let mut all_bmp = true;
        for ch in text.chars() {
            char_count += 1;
            let cp = ch as u32;
            if cp > 0xffff {
                all_bmp = false;
                let v = cp - 0x10000;
                units.push(0xD800 + (v >> 10));
                units.push(0xDC00 + (v & 0x3FF));
            } else {
                units.push(cp);
            }
        }
        // A start position past the last character cannot match anything, not
        // even an empty pattern: clamping it down to the end would let
        // `/(?:)/g` match forever at the final position, because `@@match`
        // keeps advancing `lastIndex` past the end and the matcher keeps
        // answering there.
        if start > char_count {
            return Ok(None);
        }
        // `unit_to_char[u]` is the character index unit `u` belongs to and
        // `char_to_unit[c]` is the unit index where character `c` starts. Both
        // stay empty for BMP text, where the index spaces are identical.
        let unit_to_char: Vec<usize>;
        let char_to_unit: Vec<usize>;
        if all_bmp {
            unit_to_char = Vec::new();
            char_to_unit = Vec::new();
        } else {
            // A unit boundary that falls between the two halves of a surrogate
            // pair has no character index of its own. The engine reports
            // character indices (the interpreter's strings are UTF-8 and cannot
            // hold a lone surrogate), so round outward: a match start moves
            // down to the character that owns the unit, a match end moves up
            // past it. That keeps the reported substring whole instead of
            // refusing.
            let mut u2c = Vec::with_capacity(units.len() + 1);
            let mut c2u = Vec::with_capacity(char_count + 1);
            let mut ci = 0usize;
            let mut idx = 0usize;
            for ch in text.chars() {
                c2u.push(idx);
                let width = if (ch as u32) > 0xffff { 2 } else { 1 };
                for _ in 0..width {
                    u2c.push(ci);
                    idx += 1;
                }
                ci += 1;
            }
            c2u.push(units.len());
            u2c.push(char_count);
            unit_to_char = u2c;
            char_to_unit = c2u;
        }
        let floor = |p: usize| -> usize {
            if all_bmp {
                if p >= units.len() {
                    char_count
                } else {
                    p
                }
            } else if p >= units.len() {
                char_count
            } else {
                unit_to_char[p]
            }
        };
        let ceil = |p: usize| -> usize {
            if all_bmp {
                p.min(char_count)
            } else if p == 0 || p >= units.len() || unit_to_char[p] != unit_to_char[p - 1] {
                floor(p)
            } else {
                unit_to_char[p] + 1
            }
        };
        let mut from = if all_bmp {
            start.min(units.len())
        } else {
            char_to_unit
                .get(start)
                .copied()
                .unwrap_or(units.len())
                .min(units.len())
        };
        loop {
            let mut eng = Engine {
                re: self,
                units: &units,
                caps: vec![None; self.ngroups + 1],
                steps: 0,
                depth: 0,
                eff_flags: self.flags,
            };
            let r = match eng.m(&self.root, from, &mut |_s, end| Ok(Some(end))) {
                Ok(r) => r,
                // A capped search is re-decided on the spec engine (see
                // `LIMIT_MARK`), never translated into "no match".
                Err(e) if is_limit_error(&e) => {
                    let unit_text: Vec<u16> = text.encode_utf16().collect();
                    let Some(m) = self.spec_retry(&unit_text, from, sticky)? else {
                        return Ok(None);
                    };
                    let mut groups = Vec::with_capacity(m.groups.len());
                    for g in &m.groups {
                        groups.push(match g {
                            Some((a, b)) => Some((floor(*a), ceil(*b))),
                            None => None,
                        });
                    }
                    return Ok(Some(Match {
                        start: floor(m.start),
                        end: ceil(m.end),
                        groups,
                        names: m.names,
                    }));
                }
                Err(e) => return Err(e),
            };
            if let Some(end) = r {
                eng.caps[0] = Some((from, end));
                // `Vec::new()` does not allocate, so patterns without named
                // groups (the common case) pay nothing here.
                let names = if self.names.is_empty() {
                    Vec::new()
                } else {
                    self.names.clone()
                };
                let mut groups = Vec::with_capacity(eng.caps.len());
                for g in &eng.caps {
                    groups.push(match g {
                        Some((a, b)) => Some((floor(*a), ceil(*b))),
                        None => None,
                    });
                }
                return Ok(Some(Match {
                    start: floor(from),
                    end: ceil(end),
                    groups,
                    names,
                }));
            }
            if sticky || from >= units.len() {
                return Ok(None);
            }
            from += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(pat: &str, flags: &str, text: &str) -> Option<(usize, usize, Vec<Option<String>>)> {
        let rx = Regex::compile(pat, flags).unwrap();
        rx.find(text, 0, flags.contains('y')).unwrap().map(|m| {
            let chars: Vec<char> = text.chars().collect();
            let g = m
                .groups
                .iter()
                .map(|g| g.map(|(a, b)| chars[a..b].iter().collect::<String>()))
                .collect();
            (m.start, m.end, g)
        })
    }

    /// A resource-cap hit must never become a *wrong* answer.
    ///
    /// `^(a?){20}a{20}$` over 20 `a`s exhausts the step cap in the internal
    /// matcher and **does** match (node: `true`, ~1 ms), so translating the cap
    /// into "no match" answered `false` — a silently wrong value. A capped
    /// search is now re-decided on the pinned spec engine: a match there is
    /// that match, a genuine absence is `None`, and only a search the fallback
    /// engine also cannot finish reports a catchable `RangeError`.
    #[test]
    fn resource_limits_never_change_an_answer() {
        // A reachable match behind the step cap must be reported as the match.
        let rx = Regex::compile("^(a?){20}a{20}$", "").unwrap();
        let subject: Vec<u16> = "a".repeat(20).encode_utf16().collect();
        let hit = rx.find_utf16(&subject, 0, false)
            .expect("an undecided search must not surface as an error here")
            .expect("^(a?){20}a{20}$ matches 20 a");
        assert_eq!((hit.start, hit.end), (0, 20));

        // Catastrophic backtracking on a non-matching subject: the answer is
        // "no match" (node's answer) when the fallback engine can decide it,
        // and a catchable RangeError when it cannot — never `Some`, never a
        // process failure.
        let rx = Regex::compile("^(a+)+$", "").unwrap();
        let bad: Vec<u16> = "a".repeat(24).encode_utf16().chain([b'X' as u16]).collect();
        match rx.find_utf16(&bad, 0, false) {
            Ok(None) => {}
            Err(e) => assert!(
                e.starts_with("RangeError: "),
                "an undecided search must report RangeError, got {e}"
            ),
            Ok(Some(m)) => panic!("^(a+)+$ must not match a trailing X: {m:?}"),
        }

        // The same subject without the trailing `X` still matches.
        let good: Vec<u16> = "a".repeat(24).encode_utf16().collect();
        let hit = rx.find_utf16(&good, 0, false).unwrap().expect("must match");
        assert_eq!((hit.start, hit.end), (0, 24));

        // A legitimate long linear scan is unaffected.
        let long: Vec<u16> = "a".repeat(200_000).encode_utf16().collect();
        let hit = Regex::compile("a+$", "").unwrap().find_utf16(&long, 0, false)
            .unwrap().expect("long scan must match");
        assert_eq!((hit.start, hit.end), (0, 200_000));
    }

    /// `compile_shared` hands back the *same* immutable program for the same
    /// `(source, flags)` and distinct programs otherwise. It shares no mutable
    /// state: `lastIndex` lives on the RegExp object, not on `Regex`.
    #[test]
    fn compile_shared_reuses_the_program_by_source_and_flags() {
        let a = Regex::compile_shared("x+g", "g").unwrap();
        let b = Regex::compile_shared("x+g", "g").unwrap();
        assert!(std::sync::Arc::ptr_eq(&a, &b));
        assert!(!std::sync::Arc::ptr_eq(
            &a,
            &Regex::compile_shared("x+g", "").unwrap()
        ));
        assert!(!std::sync::Arc::ptr_eq(
            &a,
            &Regex::compile_shared("x*h", "g").unwrap()
        ));
        // A rejected pattern is never cached as a success.
        assert!(Regex::compile_shared("(", "").is_err());
    }

    #[test]
    fn literals_and_classes() {
        assert_eq!(m("abc", "", "xxabcxx"), Some((2, 5, vec![Some("abc".into())])));
        assert_eq!(m("[a-c]+", "", "--bbca--"), Some((2, 6, vec![Some("bbca".into())])));
        assert_eq!(m("[^a-c]+", "", "abcXYZ"), Some((3, 6, vec![Some("XYZ".into())])));
        assert_eq!(m("\\d+", "", "ab12cd"), Some((2, 4, vec![Some("12".into())])));
    }

    #[test]
    fn quantifiers_and_anchors() {
        assert_eq!(m("a*", "", "aaa"), Some((0, 3, vec![Some("aaa".into())])));
        assert_eq!(m("a+", "", "baa"), Some((1, 3, vec![Some("aa".into())])));
        assert_eq!(m("a{2,3}", "", "aaaa"), Some((0, 3, vec![Some("aaa".into())])));
        assert_eq!(m("x{2,4}?", "", "xxxxx"), Some((0, 2, vec![Some("xx".into())])));
        assert_eq!(m("^ab", "", "xab"), None);
        assert_eq!(m("^ab", "m", "x\nab"), Some((2, 4, vec![Some("ab".into())])));
        assert_eq!(m("ab$", "", "abx"), None);
    }

    #[test]
    fn groups_backrefs_alternation() {
        assert_eq!(
            m("(a|b)+", "", "abba"),
            Some((0, 4, vec![Some("abba".into()), Some("a".into())]))
        );
        assert_eq!(
            m("(\\w)\\1", "", "book"),
            Some((1, 3, vec![Some("oo".into()), Some("o".into())]))
        );
        assert_eq!(m("(?:ab)+c", "", "ababc"), Some((0, 5, vec![Some("ababc".into())])));
    }

    #[test]
    fn lookahead_and_flags() {
        assert_eq!(m("a(?=b)", "", "ab"), Some((0, 1, vec![Some("a".into())])));
        assert_eq!(m("a(?!b)", "", "ac"), Some((0, 1, vec![Some("a".into())])));
        assert_eq!(m("ABC", "i", "abc"), Some((0, 3, vec![Some("abc".into())])));
        assert_eq!(m("a.b", "s", "a\nb"), Some((0, 3, vec![Some("a\nb".into())])));
        assert_eq!(m("a.b", "", "a\nb"), None);
        assert_eq!(m("\\bword\\b", "", "a word here"), Some((2, 6, vec![Some("word".into())])));
    }

    #[test]
    fn sticky_and_search_from() {
        let rx = Regex::compile("ab", "y").unwrap();
        assert!(rx.find("xab", 0, true).unwrap().is_none());
        assert!(rx.find("ab", 0, true).unwrap().is_some());
        let rx = Regex::compile("b", "").unwrap();
        let m = rx.find("abc", 1, false).unwrap().unwrap();
        assert_eq!((m.start, m.end), (1, 2));
    }

    #[test]
    fn bad_patterns_rejected() {
        assert!(Regex::compile("(a", "").is_err());
        assert!(Regex::compile("a)", "").is_err());
        assert!(Regex::compile("[a", "").is_err());
        assert!(Regex::compile("a", "q").is_err());
        assert!(Regex::compile("*a", "").is_err());
    }

    #[test]
    fn lookbehind() {
        // V8 order: first alternative that can end exactly at pos wins.
        assert_eq!(
            m(".*(?<=(..|...|....))(.*)", "", "xabcd"),
            Some((0, 5, vec![Some("xabcd".into()), Some("cd".into()), Some("".into())]))
        );
        assert_eq!(m("(?<=a)b", "", "ab"), Some((1, 2, vec![Some("b".into())])));
        assert_eq!(m("(?<!a)b", "", "cb"), Some((1, 2, vec![Some("b".into())])));
        assert_eq!(m("(?<!a)b", "", "ab"), None);
    }

    #[test]
    fn named_groups() {
        assert_eq!(
            m("(?<w>a)(?<x>b)", "", "ab"),
            Some((0, 2, vec![Some("ab".into()), Some("a".into()), Some("b".into())]))
        );
    }

    #[test]
    fn named_backreferences() {
        // `\k<name>` resolves to the earlier group with that name.
        assert_eq!(
            m("(?<a>.)(?<b>.)\\k<a>\\k<b>", "", "abab"),
            Some((0, 4, vec![Some("abab".into()), Some("a".into()), Some("b".into())]))
        );
        assert_eq!(m("(?<x>a)\\k<x>", "", "aa"), Some((0, 2, vec![Some("aa".into()), Some("a".into())])));
        assert_eq!(m("(?<x>a)\\k<x>", "", "ab"), None);
        // Annex B: `\k` not followed by `<` is a literal `k`.
        assert_eq!(m("\\k", "", "k"), Some((0, 1, vec![Some("k".into())])));
        // A forward reference to a group named later in the pattern is legal.
        assert_eq!(
            m("\\k<a>(?<a>b)", "", "bab"),
            Some((0, 1, vec![Some("b".into()), Some("b".into())]))
        );
        // With no named group anywhere in the pattern, an unresolvable
        // `\k<…>` degrades to the literal `k` and the `<…>` text re-parses as
        // ordinary pattern characters (Annex B).
        assert_eq!(
            m("\\k<z>", "", "k<z>"),
            Some((0, 4, vec![Some("k<z>".into())]))
        );
        assert_eq!(
            m("\\k<a\\.>", "", "k<a.>"),
            Some((0, 5, vec![Some("k<a.>".into())]))
        );
        // …but once the pattern names *any* group, an unresolvable `\k<…>` is a
        // SyntaxError in every mode — including a malformed or unterminated
        // `<…>`. A wrong match here would be a wrong answer, so refuse.
        assert!(Regex::compile("(?<x>a)\\k<z>", "").is_err());
        assert!(Regex::compile("\\k<z>(?<x>a)", "").is_err());
        assert!(Regex::compile("(?<x>a)\\k<a\\.>", "").is_err());
        assert!(Regex::compile("(?<x>a)\\k<>", "").is_err());
        assert!(Regex::compile("(?<x>a)\\k<a", "").is_err());
        assert!(Regex::compile("\\k<z>", "u").is_err());
        assert!(Regex::compile("\\k<z>", "v").is_err());
        // With the `u` flag, `\k` without `<` is a SyntaxError.
        assert!(Regex::compile("\\k", "u").is_err());
    }

    #[test]
    fn single_char_repetition_is_iterative() {
        // A single-character atom repeated over a long run must not recurse
        // once per character (that hit the depth cap). Greedy and lazy, and
        // bounded and unbounded, all keep their backtracking order.
        let long: String = "a".repeat(50_000);
        assert_eq!(m("a+", "", &long), Some((0, 50_000, vec![Some(long.clone())])));
        assert_eq!(m("^\\p{ASCII}+$", "u", &long), Some((0, 50_000, vec![Some(long.clone())])));
        // Lazy takes the shortest admissible run.
        assert_eq!(m("a+?b", "", "aaab"), Some((0, 4, vec![Some("aaab".into())])));
        // Bounded repetition stops at the cap.
        assert_eq!(m("a{2,4}", "", "aaaaa"), Some((0, 4, vec![Some("aaaa".into())])));
        assert_eq!(m("a{2,4}?", "", "aaaaa"), Some((0, 2, vec![Some("aa".into())])));
        // Below `min` there is no match at all.
        assert_eq!(m("a{5}", "", "aaaa"), None);
        // A capturing body still uses the recursive path and still captures.
        assert_eq!(
            m("(?<x>a)+", "", "aaa"),
            Some((0, 3, vec![Some("aaa".into()), Some("a".into())]))
        );
    }

    #[test]
    fn decimal_escapes_and_octal() {
        // A `\N` whose number exceeds the total group count is a legacy octal
        // escape, not a backreference — including when the group it would name
        // appears *later* in the pattern (a legal forward reference).
        assert_eq!(m("\\1(A)", "", "AA"), Some((0, 1, vec![Some("A".into()), Some("A".into())])));
        assert_eq!(m("\\1", "", "\u{0001}"), Some((0, 1, vec![Some("\u{0001}".into())])));
        assert_eq!(m("\\8", "", "8"), Some((0, 1, vec![Some("8".into())])));
        assert_eq!(m("\\12", "", "\n"), Some((0, 1, vec![Some("\n".into())])));
        assert_eq!(m("\\123", "", "{"), None);
        assert_eq!(m("\\400", "", " 0"), Some((0, 2, vec![Some(" 0".into())])));
        // `\0…` is always octal (group numbers are 1-based).
        assert_eq!(m("\\01", "", "\u{0001}"), Some((0, 1, vec![Some("\u{0001}".into())])));
        assert_eq!(m("\\00", "", "\u{0000}"), Some((0, 1, vec![Some("\u{0000}".into())])));
        assert_eq!(m("\\077", "", "?"), Some((0, 1, vec![Some("?".into())])));
        assert_eq!(m("\\0(a)\\1", "", "\u{0000}a\u{0000}"), None);
        // Under `u` a decimal escape that is not a valid backreference is a
        // clean SyntaxError rather than a silent octal reinterpretation.
        assert!(Regex::compile("\\1", "u").is_err());
        assert!(Regex::compile("\\8", "u").is_err());
        assert!(Regex::compile("\\12", "u").is_err());
    }

    #[test]
    fn nullable_repetition_terminates() {
        // A body that can match the empty string must not recurse forever:
        // once `min` is satisfied the empty iteration is refused.
        assert_eq!(m("(a?b??)*", "", "ab"), Some((0, 2, vec![Some("ab".into()), Some("b".into())])));
        assert_eq!(m("(a?)*", "", "aa"), Some((0, 2, vec![Some("aa".into()), Some("a".into())])));
        assert_eq!(m("(a|)*", "", "aa"), Some((0, 2, vec![Some("aa".into()), Some("a".into())])));
        assert_eq!(m("(|a)*", "", "aa"), Some((0, 2, vec![Some("aa".into()), Some("a".into())])));
        assert_eq!(m("(a*)*", "", "aa"), Some((0, 2, vec![Some("aa".into()), Some("aa".into())])));
        assert_eq!(m("(a??)+", "", "aa"), Some((0, 2, vec![Some("aa".into()), Some("a".into())])));
        assert_eq!(m("(a?)*b", "", "aab"), Some((0, 3, vec![Some("aab".into()), Some("a".into())])));
        // A body that always matches empty still terminates and matches empty.
        assert_eq!(m("(?:)*", "", "aa"), Some((0, 0, vec![Some("".into())])));
    }

    #[test]
    fn flag_validation() {
        // A duplicate flag is a SyntaxError, not a silently merged set.
        assert!(Regex::compile("a", "gg").is_err());
        assert!(Regex::compile("a", "ii").is_err());
        assert!(Regex::compile("a", "dgimsuyg").is_err());
        // `u` and `v` are mutually exclusive.
        assert!(Regex::compile("a", "uv").is_err());
        assert!(Regex::compile("a", "vu").is_err());
        // An unknown letter (including whitespace) is a SyntaxError.
        assert!(Regex::compile("a", "x").is_err());
        assert!(Regex::compile("a", "g g").is_err());
        // Every valid subset parses, in any order.
        for f in ["", "g", "i", "m", "s", "y", "d", "u", "v", "gimsu", "gimsv", "dgimsuy", "ydgims"] {
            assert!(Regex::compile("a", f).is_ok(), "flags {f:?} should parse");
        }
    }

    #[test]
    fn unicode_property_escapes() {
        assert_eq!(m("^\\p{ASCII}+$", "u", "abc"), Some((0, 3, vec![Some("abc".into())])));
        assert_eq!(m("^\\p{ASCII}+$", "u", "ab\u{00e9}"), None);
        assert_eq!(m("^\\P{ASCII}+$", "u", "\u{00e9}"), Some((0, 1, vec![Some("\u{00e9}".into())])));
        assert_eq!(m("[\\p{ASCII}]", "u", "a"), Some((0, 1, vec![Some("a".into())])));
        assert_eq!(m("\\p{Alphabetic}+", "u", "ab\u{00e9}"), Some((0, 3, vec![Some("ab\u{00e9}".into())])));
        // Script / Script_Extensions selectors resolve to exact tables.
        assert_eq!(m("^\\p{Script=Latin}+$", "u", "abc"), Some((0, 3, vec![Some("abc".into())])));
        assert_eq!(m("^\\p{Script=Latin}+$", "u", "\u{05d0}"), None);
        assert_eq!(m("^\\p{sc=Greek}+$", "u", "\u{03b1}\u{03b2}"), Some((0, 2, vec![Some("\u{03b1}\u{03b2}".into())])));
        assert_eq!(m("^\\p{Script_Extensions=Greek}+$", "u", "\u{03b1}"), Some((0, 1, vec![Some("\u{03b1}".into())])));
        // `Letter` (L*) and `Alphabetic` are different properties: U+00AA is
        // Lo but not... it is Alphabetic; U+0300 is Mn — neither is a Letter.
        assert_eq!(m("^\\p{Letter}$", "u", "\u{0300}"), None);
        assert_eq!(m("^\\p{Alphabetic}$", "u", "\u{00aa}"), Some((0, 1, vec![Some("\u{00aa}".into())])));
        // `Assigned` excludes unassigned code points; `Any` does not.
        assert_eq!(m("^\\p{Assigned}$", "u", "\u{0378}"), None);
        assert_eq!(m("^\\p{Any}$", "u", "\u{0378}"), Some((0, 1, vec![Some("\u{0378}".into())])));
        // Unsupported properties are a clean SyntaxError, never a wrong match.
        // ECMAScript matches property names exactly, so a mis-cased or
        // mis-separated spelling is rejected just like an unknown one.
        assert!(Regex::compile("\\p{ascii}", "u").is_err());
        assert!(Regex::compile("\\p{WhiteSpace}", "u").is_err());
        assert!(Regex::compile("\\p{Block=Latin}", "u").is_err());
        // Properties of strings are valid only under `v`: still rejected.
        assert!(Regex::compile("\\p{Basic_Emoji}", "u").is_err());
        assert!(Regex::compile("\\p{RGI_Emoji}", "u").is_err());
        // `Emoji` is a single-code-point property, so it IS valid under `u`.
        assert_eq!(m("^\\p{Emoji}$", "u", "\u{2764}"), Some((0, 1, vec![Some("\u{2764}".into())])));
        // Without the unicode flag, Annex B: `\p` is a literal `p`.
        assert_eq!(m("\\p", "", "p"), Some((0, 1, vec![Some("p".into())])));
    }

    #[test]
    fn inline_modifiers() {
        // `(?i:…)` applies ignoreCase to the group only. (The `m` helper's
        // first capture is group 0 — the whole match.)
        assert_eq!(m("(?i:a)b", "", "Ab"), Some((0, 2, vec![Some("Ab".into())])));
        // The sibling `b` after the group stays case-sensitive.
        assert_eq!(m("(?i:a)b", "", "AB"), None);
        assert_eq!(m("a(?i:b)c", "", "aBc"), Some((0, 3, vec![Some("aBc".into())])));
        assert_eq!(m("a(?i:b)c", "", "aBC"), None);
        // `(?-i:…)` removes ignoreCase inside, even under an outer `i` flag.
        assert_eq!(m("(?-i:a)", "i", "a"), Some((0, 1, vec![Some("a".into())])));
        assert_eq!(m("(?-i:a)", "i", "A"), None);
        // Combined add/remove: `(?i-m:…)` sets i, clears m.
        assert_eq!(m("(?i-m:a)", "m", "A"), Some((0, 1, vec![Some("A".into())])));
        // Multiline scoped to the group: `(?m:^b)` matches at a line start.
        assert_eq!(m("(?m:^b)", "", "a\nb"), Some((2, 3, vec![Some("b".into())])));
        assert_eq!(m("^b", "", "a\nb"), None);
        // dotAll scoped to the group: `(?s:.)` matches a newline.
        assert_eq!(m("(?s:.)", "", "\n"), Some((0, 1, vec![Some("\n".into())])));
        assert_eq!(m("a(?-s:.)b", "s", "a\nb"), None);
        // Nested modifiers compose: inner `(?-i:…)` scopes only to `a`; `b` keeps
        // the outer `i`.
        assert_eq!(m("(?i:(?-i:a)b)", "", "ab"), Some((0, 2, vec![Some("ab".into())])));
        assert_eq!(m("(?i:(?-i:a)b)", "", "aB"), Some((0, 2, vec![Some("aB".into())])));
        assert_eq!(m("(?i:(?-i:a)b)", "", "Ab"), None);
        // Bodyless / invalid modifier syntax is a clean SyntaxError.
        assert!(Regex::compile("(?i)", "").is_err());
        assert!(Regex::compile("(?g:a)", "").is_err());
        assert!(Regex::compile("(?i", "").is_err());
    }

    /// `find_view_into` must answer exactly what `find_utf16_into` answers.
    ///
    /// It exists only so a loop that attempts many matches on one subject can
    /// hoist the `u16 -> u32` widening; that widening is a cache, never a
    /// different subject. Any divergence would be a wrong `split`/`replace`
    /// answer, so this walks every start position, sticky and non-sticky, over
    /// captures, empty matches, unicode mode, astral text and lone surrogates.
    #[test]
    fn hoisted_view_matches_the_rebuilding_path() {
        let subjects: Vec<Vec<u16>> = vec![
            Vec::new(),
            "a".encode_utf16().collect(),
            "a,b,,c".encode_utf16().collect(),
            "aaa".encode_utf16().collect(),
            "a1b22c".encode_utf16().collect(),
            "\u{1F600}x\u{1F600}".encode_utf16().collect(),
            // A lone high surrogate, then a lone low surrogate.
            vec![0xd800, b'x' as u16, 0xdc00],
            "éè-é".encode_utf16().collect(),
            "line1\nline2\n".encode_utf16().collect(),
        ];
        let patterns = [
            (",", ""),
            (",", "g"),
            (r"(\d)", ""),
            (r"(\d)|(b)", ""),
            (r"\d+", "g"),
            ("(?:)", ""),
            ("b?", ""),
            (".", "u"),
            ("(?:)", "u"),
            (r"\u{1F600}", "u"),
            (r"(?<n>\d)", ""),
            ("^|$", "m"),
            ("[0-9]", ""),
            ("x", "y"),
        ];
        for units in subjects {
            let view: Vec<u32> = units.iter().map(|u| *u as u32).collect();
            for (pat, flags) in patterns {
                let rx = Regex::compile(pat, flags).expect("test pattern compiles");
                let mut rebuild_units: Vec<u32> = Vec::new();
                let mut rebuild_caps: Vec<Option<(usize, usize)>> = Vec::new();
                let mut view_caps: Vec<Option<(usize, usize)>> = Vec::new();
                for start in 0..=units.len() + 1 {
                    for sticky in [true, false] {
                        let rebuilt = rx
                            .find_utf16_into(
                                &units,
                                start,
                                sticky,
                                &mut rebuild_units,
                                &mut rebuild_caps,
                            )
                            .expect("rebuilding path never fails here");
                        let hoisted = rx
                            .find_view_into(&units, &view, start, sticky, &mut view_caps)
                            .expect("hoisted view never fails here");
                        assert_eq!(
                            rebuilt.map(|m| (m.start, m.end, m.groups)),
                            hoisted.map(|m| (m.start, m.end, m.groups)),
                            "pattern `{pat}` flags `{flags}` subject {units:?} \
                             start {start} sticky {sticky}"
                        );
                    }
                }
            }
        }
    }


    #[test]
    fn single_rep_scan_matches_the_engine() {
        let subjects: Vec<Vec<u16>> = vec![
            Vec::new(),
            "aaa".encode_utf16().collect(),
            "  a1  b22 ".encode_utf16().collect(),
            "xyz".encode_utf16().collect(),
            "a\nb\n".encode_utf16().collect(),
            "\u{1F600}a".encode_utf16().collect(),
        ];
        let patterns = [
            (r"[a-z]+", ""),
            (r"[a-z]+", "g"),
            (r"[a-z]+?", ""),
            (r"\d+", "g"),
            (r"\s+", "g"),
            (r"\s*", "g"),
            (r"\s*?", ""),
            (r".+", ""),
            (r".*", "s"),
            (r"[^a ]+", "g"),
            (r"[A-Za-z]+", "i"),
            (r"[a-z]{2,}", ""),
            (r"[a-z]{0,2}", ""),
            (r"x+", "y"),
            // Group-wrapped repetition: root is Group{body: Rep{Class|Any}}.
            (r"([a-z]+)", ""),
            (r"([a-z]+)", "g"),
            (r"([a-z]+?)", ""),
            (r"(\d+)", "g"),
            (r"(\s+)", "g"),
            (r"([^a ]+)", "g"),
            (r"(?<w>[a-z]+)", "g"),
            (r"([a-z]{2,})", ""),
            // Leading non-multiline `^`: only position 0 can match.
            (r"^[a-z]+", ""),
            (r"^[a-z]+", "g"),
            (r"^the ", ""),
            (r"^\d+", "g"),
            (r"^", ""),
            (r"^.*", ""),
            (r"^[^a]+", "g"),
            (r"^a", "m"),
            (r"^^a", ""),
        ];
        for units in subjects {
            let view: Vec<u32> = units.iter().map(|u| *u as u32).collect();
            for (pat, flags) in patterns {
                let rx = Regex::compile(pat, flags).expect("test pattern compiles");
                for start in 0..=units.len() + 1 {
                    for sticky in [true, false] {
                        SCAN_ON.with(|c| c.set(false));
                        ANCHOR_ON.with(|c| c.set(false));
                        let mut caps: Vec<Option<(usize, usize)>> = Vec::new();
                        let engine = rx
                            .find_view_into(&units, &view, start, sticky, &mut caps)
                            .expect("engine path");
                        SCAN_ON.with(|c| c.set(true));
                        ANCHOR_ON.with(|c| c.set(true));
                        let mut caps2: Vec<Option<(usize, usize)>> = Vec::new();
                        let scan = rx
                            .find_view_into(&units, &view, start, sticky, &mut caps2)
                            .expect("scan path");
                        assert_eq!(
                            engine.map(|m| (m.start, m.end, m.groups)),
                            scan.map(|m| (m.start, m.end, m.groups)),
                            "pattern `{pat}` flags `{flags}` subject {units:?} start {start} sticky {sticky}"
                        );
                    }
                }
            }
        }
    }

    /// The fixed-length atom scan (`try_fixed_scan`) must agree with the
    /// recursive engine on every start/sticky combination.
    #[test]
    fn fixed_scan_matches_the_engine() {
        let subjects: Vec<Vec<u16>> = vec![
            Vec::new(),
            "a1b2c3".encode_utf16().collect(),
            "the quick 42 fox".encode_utf16().collect(),
            "0x1f0xAB".encode_utf16().collect(),
            "a\nb".encode_utf16().collect(),
            "\u{1F600}x1".encode_utf16().collect(),
            vec![0xd800, b'a' as u16, b'1' as u16, 0xdc00],
            "A1 B2".encode_utf16().collect(),
        ];
        let patterns = [
            (r"[a-z][0-9]", ""),
            (r"[a-z][0-9]", "g"),
            (r"[a-z][0-9]", "i"),
            (r"a.b", ""),
            (r"a.b", "s"),
            (r".", ""),
            (r".", "s"),
            (r"..", ""),
            (r"\d\d", "g"),
            (r"0x[0-9a-f][0-9a-f]", ""),
            (r"[^a]b", ""),
            (r"([a-z][0-9])", ""),
            (r"([a-z][0-9])", "g"),
            (r"[a-z][0-9]", "y"),
        ];
        for units in subjects {
            let view: Vec<u32> = units.iter().map(|u| *u as u32).collect();
            for (pat, flags) in patterns {
                let rx = Regex::compile(pat, flags).expect("test pattern compiles");
                for start in 0..=units.len() + 1 {
                    for sticky in [true, false] {
                        FIXED_ON.with(|c| c.set(false));
                        let mut caps: Vec<Option<(usize, usize)>> = Vec::new();
                        let engine = rx
                            .find_view_into(&units, &view, start, sticky, &mut caps)
                            .expect("engine path");
                        FIXED_ON.with(|c| c.set(true));
                        let mut caps2: Vec<Option<(usize, usize)>> = Vec::new();
                        let fast = rx
                            .find_view_into(&units, &view, start, sticky, &mut caps2)
                            .expect("fixed path");
                        assert_eq!(
                            engine.map(|m| (m.start, m.end, m.groups)),
                            fast.map(|m| (m.start, m.end, m.groups)),
                            "pattern `{pat}` flags `{flags}` subject {units:?} start {start} sticky {sticky}"
                        );
                    }
                }
            }
        }
    }

    /// The general first-atom skip (`JX_REGEXP_FIRSTU`) must agree with the
    /// full engine sweep on every start/sticky combination. Patterns below are
    /// *not* pure literal / pure repeat / fixed-length, so they reach the
    /// engine loop where the skip lives; several have a literal- or class-first
    /// atom that `first_atom_node` proves, so the skip is actually exercised.
    #[test]
    fn first_atom_skip_matches_the_engine() {
        let subjects: Vec<Vec<u16>> = vec![
            Vec::new(),
            "the quick 42 fox".encode_utf16().collect(),
            "0x1f0xAB tail".encode_utf16().collect(),
            "the [a-z]+ here".encode_utf16().collect(),
            "a\nb the x".encode_utf16().collect(),
            "\u{1F600}the x1".encode_utf16().collect(),
            vec![0xd800, b't' as u16, b'h' as u16, b'e' as u16, 0xdc00],
            "THE the The".encode_utf16().collect(),
        ];
        let patterns = [
            (r"the [a-z]+", ""),
            (r"the [a-z]+", "g"),
            (r"the [a-z]+", "i"),
            (r"the [a-z]+", "u"),
            (r"the [a-z]+", "y"),
            (r"0x[0-9a-f]+", ""),
            (r"\d+px", ""),
            (r"\d+px", "y"),
            (r"a+b", ""),
            (r"ab*c", ""),
            (r"(\w+)@", ""),
            (r"x[^a]+", ""),
            (r"a|b", ""),
            (r"^the ", ""),
            (r"^the ", "m"),
        ];
        // The skip must actually be reachable for at least the literal-first
        // and class-first shapes (otherwise this test proves nothing).
        assert!(first_atom_node(&Regex::compile("the [a-z]+", "").unwrap().root).is_some());
        assert!(first_atom_node(&Regex::compile(r"\d+px", "").unwrap().root).is_some());
        assert!(first_atom_node(&Regex::compile(r"a+b", "").unwrap().root).is_some());
        assert!(first_atom_node(&Regex::compile(r"a|b", "").unwrap().root).is_none());
        for units in subjects {
            let view: Vec<u32> = units.iter().map(|u| *u as u32).collect();
            for (pat, flags) in patterns {
                let rx = Regex::compile(pat, flags).expect("test pattern compiles");
                for start in 0..=units.len() + 1 {
                    for sticky in [true, false] {
                        FIRSTU_ON.with(|c| c.set(false));
                        let mut caps: Vec<Option<(usize, usize)>> = Vec::new();
                        let engine = rx
                            .find_view_into(&units, &view, start, sticky, &mut caps)
                            .expect("engine path");
                        FIRSTU_ON.with(|c| c.set(true));
                        let mut caps2: Vec<Option<(usize, usize)>> = Vec::new();
                        let skip = rx
                            .find_view_into(&units, &view, start, sticky, &mut caps2)
                            .expect("skip path");
                        assert_eq!(
                            engine.map(|m| (m.start, m.end, m.groups)),
                            skip.map(|m| (m.start, m.end, m.groups)),
                            "pattern `{pat}` flags `{flags}` subject {units:?} start {start} sticky {sticky}"
                        );
                    }
                }
            }
        }
    }

}
