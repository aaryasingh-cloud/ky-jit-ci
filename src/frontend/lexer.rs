// JX-IR Lexer — Phase 13 / Priority 1
//
// Tokenizer for the closed-world JavaScript subset.
//
// Rules honored (AGENTS.md §4):
//   6. No panics — every failure returns `Err(String)` carrying `line:col`.
//   7. Deterministic — same input → identical token stream.
//
// Automatic semicolon insertion is deliberately NOT implemented: the parser
// requires explicit semicolons, so the token stream is a pure function of the
// source text.

/// A reserved word. Everything the closed-world subset needs, plus `with`
/// (recognized so the closed-world parser can reject it with a good message),
/// `instanceof`, and the exception keywords `try`/`catch`/`finally`/`throw`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kw {
    Let,
    Const,
    Var,
    Function,
    Return,
    If,
    Else,
    While,
    For,
    Do,
    Switch,
    Case,
    Default,
    Break,
    Continue,
    True,
    False,
    Null,
    Undefined,
    New,
    TypeOf,
    Delete,
    Void,
    In,
    Of,
    InstanceOf,
    With,
    Try,
    Catch,
    Finally,
    Throw,
}

impl Kw {
    pub fn as_str(self) -> &'static str {
        match self {
            Kw::Let => "let",
            Kw::Const => "const",
            Kw::Var => "var",
            Kw::Function => "function",
            Kw::Return => "return",
            Kw::If => "if",
            Kw::Else => "else",
            Kw::While => "while",
            Kw::For => "for",
            Kw::Do => "do",
            Kw::Switch => "switch",
            Kw::Case => "case",
            Kw::Default => "default",
            Kw::Break => "break",
            Kw::Continue => "continue",
            Kw::True => "true",
            Kw::False => "false",
            Kw::Null => "null",
            Kw::Undefined => "undefined",
            Kw::New => "new",
            Kw::TypeOf => "typeof",
            Kw::Delete => "delete",
            Kw::Void => "void",
            Kw::In => "in",
            Kw::Of => "of",
            Kw::InstanceOf => "instanceof",
            Kw::With => "with",
            Kw::Try => "try",
            Kw::Catch => "catch",
            Kw::Finally => "finally",
            Kw::Throw => "throw",
        }
    }

    pub(crate) fn from_str(s: &str) -> Option<Kw> {
        Some(match s {
            "let" => Kw::Let,
            "const" => Kw::Const,
            "var" => Kw::Var,
            "function" => Kw::Function,
            "return" => Kw::Return,
            "if" => Kw::If,
            "else" => Kw::Else,
            "while" => Kw::While,
            "for" => Kw::For,
            "do" => Kw::Do,
            "switch" => Kw::Switch,
            "case" => Kw::Case,
            "default" => Kw::Default,
            "break" => Kw::Break,
            "continue" => Kw::Continue,
            "true" => Kw::True,
            "false" => Kw::False,
            "null" => Kw::Null,
            "undefined" => Kw::Undefined,
            "new" => Kw::New,
            "typeof" => Kw::TypeOf,
            "delete" => Kw::Delete,
            "void" => Kw::Void,
            "in" => Kw::In,
            "of" => Kw::Of,
            "instanceof" => Kw::InstanceOf,
            "with" => Kw::With,
            "try" => Kw::Try,
            "catch" => Kw::Catch,
            "finally" => Kw::Finally,
            "throw" => Kw::Throw,
            _ => return None,
        })
    }
}

/// A lexical token. Punctuators are unit variants; literals carry their value.
#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    // Literals and names
    Int(i64),
    /// A legacy octal / leading-zero integer literal (`010`, `08`): legal in
    /// sloppy mode (Annex B), an early error in strict mode. Carries the same
    /// value the decimal scan would produce, so sloppy behaviour is unchanged.
    LegacyOctal(i64),
    Float(f64),
    Str(String),
    /// Template literal with no substitutions.
    Template(String),
    /// Template literal whose cooked value contains an invalid escape
    /// sequence. Legal only when the template is tagged; the parser rejects
    /// it in untagged position (an untagged template with an invalid escape
    /// is an early error).
    TemplateInvalid(String),
    /// A regular expression literal `/pattern/flags`.
    Regex(String, String),
    /// `@` — decorator marker (parsed and dropped by the parser).
    At,
    Ident(String),
    Kw(Kw),

    // Grouping and punctuation
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Dot,
    Question,
    Colon,
    /// `=>`
    Arrow,

    // Arithmetic
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    PlusPlus,
    MinusMinus,

    // Assignment
    Assign,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,

    // Comparison
    EqEq,
    NotEq,
    EqEqEq,
    NotEqEq,
    Lt,
    Le,
    Gt,
    Ge,

    // Logical
    AndAnd,
    OrOr,
    Bang,

    // Bitwise
    Amp,
    Pipe,
    Caret,
    Tilde,
    Shl,
    Shr,
    UShr,
    AmpEq,
    PipeEq,
    CaretEq,
    ShlEq,
    ShrEq,
    UShrEq,

    Eof,
}

impl Tok {
    /// A short human-readable description, used in parser error messages.
    pub fn describe(&self) -> String {
        match self {
            Tok::Int(i) => format!("number `{}`", i),
            Tok::LegacyOctal(i) => format!("number `{}`", i),
            Tok::Float(f) => format!("number `{}`", f),
            Tok::Str(s) => format!("string literal \"{}\"", s),
            Tok::Template(s) => format!("template literal `{}`", s),
            Tok::TemplateInvalid(s) => format!("template literal `{}`", s),
            Tok::Regex(p, f) => format!("regular expression literal `/{}/{}`", p, f),
            Tok::At => "`@`".to_string(),
            Tok::Ident(n) => {
                // The markers the source pre-pass substitutes for `#` (a
                // private name) and for a `\uXXXX` escape inside an
                // identifier are not part of the source spelling, so they
                // must never leak into an error message
                // ("found identifier `\u{fdd1}new`" → "found identifier `new`").
                let shown = match n.strip_prefix(super::PRIVATE_SENTINEL) {
                    Some(rest) => format!("#{}", rest),
                    None => n.trim_start_matches(super::ESC_SENTINEL).to_string(),
                };
                format!("identifier `{}`", shown)
            }
            Tok::Kw(k) => format!("keyword `{}`", k.as_str()),
            Tok::LParen => "`(`".to_string(),
            Tok::RParen => "`)`".to_string(),
            Tok::LBrace => "`{`".to_string(),
            Tok::RBrace => "`}`".to_string(),
            Tok::LBracket => "`[`".to_string(),
            Tok::RBracket => "`]`".to_string(),
            Tok::Semi => "`;`".to_string(),
            Tok::Comma => "`,`".to_string(),
            Tok::Dot => "`.`".to_string(),
            Tok::Question => "`?`".to_string(),
            Tok::Colon => "`:`".to_string(),
            Tok::Arrow => "`=>`".to_string(),
            Tok::Plus => "`+`".to_string(),
            Tok::Minus => "`-`".to_string(),
            Tok::Star => "`*`".to_string(),
            Tok::Slash => "`/`".to_string(),
            Tok::Percent => "`%`".to_string(),
            Tok::PlusPlus => "`++`".to_string(),
            Tok::MinusMinus => "`--`".to_string(),
            Tok::Assign => "`=`".to_string(),
            Tok::PlusEq => "`+=`".to_string(),
            Tok::MinusEq => "`-=`".to_string(),
            Tok::StarEq => "`*=`".to_string(),
            Tok::SlashEq => "`/=`".to_string(),
            Tok::PercentEq => "`%=`".to_string(),
            Tok::EqEq => "`==`".to_string(),
            Tok::NotEq => "`!=`".to_string(),
            Tok::EqEqEq => "`===`".to_string(),
            Tok::NotEqEq => "`!==`".to_string(),
            Tok::Lt => "`<`".to_string(),
            Tok::Le => "`<=`".to_string(),
            Tok::Gt => "`>`".to_string(),
            Tok::Ge => "`>=`".to_string(),
            Tok::AndAnd => "`&&`".to_string(),
            Tok::OrOr => "`||`".to_string(),
            Tok::Bang => "`!`".to_string(),
            Tok::Amp => "`&`".to_string(),
            Tok::Pipe => "`|`".to_string(),
            Tok::Caret => "`^`".to_string(),
            Tok::Tilde => "`~`".to_string(),
            Tok::Shl => "`<<`".to_string(),
            Tok::Shr => "`>>`".to_string(),
            Tok::UShr => "`>>>`".to_string(),
            Tok::AmpEq => "`&=`".to_string(),
            Tok::PipeEq => "`|=`".to_string(),
            Tok::CaretEq => "`^=`".to_string(),
            Tok::ShlEq => "`<<=`".to_string(),
            Tok::ShrEq => "`>>=`".to_string(),
            Tok::UShrEq => "`>>>=`".to_string(),
            Tok::Eof => "end of input".to_string(),
        }
    }
}

/// A token with its 1-based source position.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub tok: Tok,
    pub line: u32,
    pub col: u32,
    pub(crate) source_start: usize,
    pub(crate) source_end: usize,
    /// True when this string literal contains an Annex B legacy octal escape
    /// (`\1`, `\052`, `\8`). Such an escape is an early error in strict mode,
    /// which the parser decides (it knows the enclosing strictness).
    pub octal: bool,
    /// True when this string literal contains an unpaired UTF-16 surrogate
    /// escape (`"\uD83D"` with no following low surrogate). A module export or
    /// import name must not contain one (node: "Invalid module export name:
    /// contains unpaired surrogate"), which the parser decides when it sees the
    /// name in a module position.
    pub lone_surrogate: bool,
    /// Original UTF-16 code units for legal ill-formed string literals.
    pub utf16_units: Option<Vec<u16>>,
}

impl Token {
    pub fn new(tok: Tok, line: u32, col: u32) -> Self {
        Self { tok, line, col, source_start: 0, source_end: 0, octal: false, lone_surrogate: false, utf16_units: None }
    }

    /// `line:col: message` — the canonical JX-IR error prefix.
    pub fn at(&self, msg: &str) -> String {
        format!("{}:{}: {}", self.line, self.col, msg)
    }
}

fn is_ident_start(c: char) -> bool {
    super::ident_start(c)
        || matches!(c, super::PRIVATE_SENTINEL | super::ESC_SENTINEL | super::TEMPLATE_STRING_SENTINEL | super::TEMPLATE_SITE_SENTINEL)
}

fn is_ident_char(c: char) -> bool {
    super::ident_char(c)
        || matches!(c, super::PRIVATE_SENTINEL | super::ESC_SENTINEL | super::TEMPLATE_STRING_SENTINEL | super::TEMPLATE_SITE_SENTINEL)
}

/// ECMAScript WhiteSpace and LineTerminator, not Unicode White_Space:
/// U+FEFF is included, while U+0085 (NEL) is not.
pub(super) fn is_js_space(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | '\u{000b}' | '\u{000c}' | ' ' |
        '\u{00a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}' |
        '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' |
        '\u{3000}' | '\u{feff}')
}

/// A named ordinary function declaration at an unambiguous statement boundary
/// ends a statement, not an expression. Consult this only at an ambiguous
/// slash, leaving the usual single-token lexical goal fast path unchanged.
/// Function expressions, arrow bodies and object literals are not declarations.
pub(super) fn after_named_function_decl(tokens: &[Token]) -> bool {
    fn matching_open(tokens: &[Token], end: usize, open: Tok, close: Tok) -> Option<usize> {
        if tokens.get(end)?.tok != close { return None; }
        let mut depth = 0usize;
        for i in (0..=end).rev() {
            if tokens[i].tok == close { depth += 1; }
            else if tokens[i].tok == open {
                depth -= 1;
                if depth == 0 { return Some(i); }
            }
        }
        None
    }
    let Some(end) = tokens.len().checked_sub(1) else { return false; };
    let Some(body) = matching_open(tokens, end, Tok::LBrace, Tok::RBrace) else { return false; };
    let Some(params_end) = body.checked_sub(1) else { return false; };
    let Some(params) = matching_open(tokens, params_end, Tok::LParen, Tok::RParen) else { return false; };
    let Some(name) = params.checked_sub(1) else { return false; };
    if !matches!(tokens[name].tok, Tok::Ident(_)) { return false; }
    let Some(keyword) = name.checked_sub(1) else { return false; };
    if tokens[keyword].tok != Tok::Kw(Kw::Function) { return false; }
    keyword == 0 || matches!(tokens[keyword - 1].tok, Tok::Semi | Tok::RBrace)
}

// A control-statement header ends before its body. A closing paren
// in an ordinary call or a grouping expression has a different lexical goal.
// Only scan backwards on ambiguous slash tokens.
fn matching_token_open(tokens: &[Token], end: usize, open: Tok, close: Tok) -> Option<usize> {
    if tokens.get(end)?.tok != close { return None; }
    let mut depth = 0usize;
    for i in (0..=end).rev() {
        if tokens[i].tok == close { depth += 1; }
        else if tokens[i].tok == open {
            depth -= 1;
            if depth == 0 { return Some(i); }
        }
    }
    None
}

fn control_header_ends_at(tokens: &[Token], end: usize) -> bool {
    let Some(open) = matching_token_open(tokens, end, Tok::LParen, Tok::RParen) else { return false; };
    let Some(mut head) = open.checked_sub(1) else { return false; };
    if matches!(&tokens[head].tok, Tok::Ident(n) if n == "await") &&
        head > 0 && tokens[head - 1].tok == Tok::Kw(Kw::For)
    { head -= 1; }
    if !matches!(tokens[head].tok, Tok::Kw(Kw::If | Kw::While | Kw::For | Kw::With)) {
        return false;
    }
    // Keywords are also valid property names: obj.if(x) / n is division.
    head == 0 || tokens[head - 1].tok != Tok::Dot
}

pub(super) fn after_control_statement(tokens: &[Token]) -> bool {
    let Some(end) = tokens.len().checked_sub(1) else { return false; };
    if tokens[end].tok == Tok::RParen { return control_header_ends_at(tokens, end); }
    if tokens[end].tok != Tok::RBrace { return false; }
    let Some(open) = matching_token_open(tokens, end, Tok::LBrace, Tok::RBrace) else { return false; };
    let Some(head) = open.checked_sub(1) else { return true; };
    control_header_ends_at(tokens, head)
}

/// True when a `/` following `prev` starts a regular-expression literal
/// rather than a division operator. After a token that can end an
/// expression — an identifier, a literal, `)`, `]`, `}`, `++`, `--` — `/`
/// is division; after anything else (an operator, `(`, `,`, `=`, `;`, `{`,
/// a keyword such as `return`/`typeof`, or the start of input) it starts a
/// regex. `yield`/`await` are identifiers in this lexer but act as operators
/// before an expression, so a `/` after them starts a regex.
fn regex_allowed_after(prev: Option<&Tok>) -> bool {
    match prev {
        None => true,
        Some(
            Tok::Int(_)
            | Tok::LegacyOctal(_)
            | Tok::Float(_)
            | Tok::Str(_)
            | Tok::Template(_)
            | Tok::TemplateInvalid(_)
            | Tok::Regex(..)
            | Tok::RParen
            | Tok::RBracket
            | Tok::RBrace
            | Tok::PlusPlus
            | Tok::MinusMinus,
        ) => false,
        // `await` gets the same treatment: inside an async function or a
        // module it is the operator, so `await /re/` is a regex (node
        // accepts `async function f() { await /1/; }` and top-level
        // `await /1/` in a module).
        Some(Tok::Ident(n)) => n == "yield" || n == "await",
        // `of` is a plain identifier in expression position (`instance/of/g`),
        // so a `/` after it is division; the other keywords are operators or
        // literals, and after the literal-valued ones (`true`/`null`/…) `/`
        // is division too.
        Some(Tok::Kw(Kw::Of)) => false,
        Some(Tok::Kw(k)) => !matches!(k, Kw::True | Kw::False | Kw::Null | Kw::Undefined),
        Some(_) => true,
    }
}

/// Tokenize `source`. Errors are `line:col: message`.
pub fn tokenize(source: &str) -> Result<Vec<Token>, String> {
    Lexer::new(source).tokenize()
}

pub struct Lexer {
    chars: Vec<char>,
    pos: usize,
    line: u32,
    col: u32,
    /// Set while scanning a string literal that contains a legacy octal
    /// escape; consumed by `tokenize` to mark the token.
    str_octal: bool,
    /// Set while scanning a string literal that contains an unpaired
    /// surrogate escape; consumed by `tokenize` to mark the token.
    str_lone_surrogate: bool,
    surrogate_offsets: Vec<(usize,u16)>,
    // Per-input private-use carrier block, absent from the original scalar
    // source. Only enabled for ill-formed UTF-16 eval input.
    raw_surrogate_base: Option<u32>,
}

impl Lexer {
    pub fn new(source: &str) -> Self {
        Self {
            chars: source.chars().collect(),
            pos: 0,
            line: 1,
            col: 1,
            str_octal: false,
            str_lone_surrogate: false,
            surrogate_offsets: Vec::new(),
            raw_surrogate_base: None,
        }
    }

    pub(super) fn with_raw_surrogate_base(mut self,base:Option<u32>)->Self{
        self.raw_surrogate_base=base;self
    }
    fn raw_surrogate(&self,c:char)->Option<u16>{
        let base=self.raw_surrogate_base?;
        let n=(c as u32).checked_sub(base)?;
        (n<0x800).then(||0xd800+n as u16)
    }
    fn push_raw_char(&mut self,out:&mut String,c:char){
        if let Some(u)=self.raw_surrogate(c){
            self.str_lone_surrogate=true;
            self.surrogate_offsets.push((out.len(),u));
            out.push(char::REPLACEMENT_CHARACTER);
        }else{out.push(c);}
    }
    pub fn tokenize(mut self) -> Result<Vec<Token>, String> {
        let mut out = Vec::new();
        let mut prev: Option<Tok> = None;
        loop {
            self.skip_whitespace_and_comments()?;
            let (line, col) = (self.line, self.col);
            let c = match self.peek() {
                Some(c) => c,
                None => {
                    out.push(Token::new(Tok::Eof, line, col));
                    return Ok(out);
                }
            };
            // The parser represents Ellipsis as three Dot tokens. Consume
            // all three together so the last dot cannot become a .5 number.
            if c == '.' && self.peek_at(1) == Some('.') && self.peek_at(2) == Some('.') {
                for _ in 0..3 {
                    let mut t=Token::new(Tok::Dot,self.line,self.col);t.source_start=self.pos;
                    self.bump();t.source_end=self.pos;out.push(t);
                }
                prev = Some(Tok::Dot);
                continue;
            }
            // A `/` is a regex literal or a division operator depending on
            // the preceding token (see `regex_allowed_after`).
            let mut regex_ok = regex_allowed_after(prev.as_ref())
                || (c == '/' && matches!(prev, Some(Tok::RBrace | Tok::RParen))
                    && (after_control_statement(&out) || after_named_function_decl(&out)));
            // await/yield are contextual identifiers. When a regex cannot
            // close on this line, leave the slash for syntactic analysis
            // (the async/generator grammar still rejects a missing operand).
            if c == '/' && matches!(&prev, Some(Tok::Ident(n)) if n == "await" || n == "yield")
                && !super::regex_closes(&self.chars, self.pos) {
                regex_ok = false;
            }
            self.str_octal = false;
            self.str_lone_surrogate = false;
            self.surrogate_offsets.clear();
            let source_start=self.pos;
            let tok = self.scan_token(c, line, col, regex_ok)?;
            prev = Some(tok.clone());
            let mut token = Token::new(tok, line, col);
            token.source_start=source_start;token.source_end=self.pos;
            // A string literal with a legacy octal escape carries the marker
            // so the parser can reject it in strict mode.
            token.octal = std::mem::take(&mut self.str_octal);
            // A string literal with an unpaired surrogate escape carries the
            // marker so the parser can reject it as a module name.
            token.lone_surrogate = std::mem::take(&mut self.str_lone_surrogate);
            if !self.surrogate_offsets.is_empty(){
                if let Tok::Str(s)|Tok::Template(s)|Tok::Regex(s,_)=&token.tok{
                    let mut units=Vec::new();let mut prev=0;
                    for &(offset,unit) in &self.surrogate_offsets{
                        units.extend(s[prev..offset].encode_utf16());
                        units.push(unit);
                        prev=offset+'\u{fffd}'.len_utf8();
                    }
                    units.extend(s[prev..].encode_utf16());
                    token.utf16_units=Some(units);
                }
            }
            out.push(token);
        }
    }

    // -- character helpers ---------------------------------------------------

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<char> {
        self.chars.get(self.pos + offset).copied()
    }

    /// Consume one character, maintaining the line/column cursor.
    fn bump(&mut self) -> Option<char> {
        let c = self.chars.get(self.pos).copied();
        if c.is_some() {
            self.pos += 1;
            match c {
                // All four LineTerminator characters count for the line
                // number: `\n`, `\r`, U+2028 LINE SEPARATOR and U+2029
                // PARAGRAPH SEPARATOR (node treats `x\u2028++` as `x; ++`,
                // not a postfix increment).
                Some('\n') | Some('\r') | Some('\u{2028}') | Some('\u{2029}') => {
                    self.line = self.line.saturating_add(1);
                    self.col = 1;
                }
                _ => self.col = self.col.saturating_add(1),
            }
        }
        c
    }

    fn err_at(&self, line: u32, col: u32, msg: &str) -> String {
        format!("{}:{}: {}", line, col, msg)
    }

    fn slice(&self, from: usize, to: usize) -> String {
        self.chars
            .get(from..to)
            .map(|s| s.iter().collect::<String>())
            .unwrap_or_default()
    }

    // -- whitespace and comments --------------------------------------------

    fn skip_whitespace_and_comments(&mut self) -> Result<(), String> {
        loop {
            match self.peek() {
                Some(c) if is_js_space(c) => {
                    self.bump();
                }
                Some('/') if self.peek_at(1) == Some('/') => {
                    // Line comment: runs to end of line (or end of input).
                    // U+2028/U+2029 are LineTerminators too, so they end the
                    // comment as well — `// c<U+2028>???` leaves `???` as code
                    // (node: SyntaxError).
                    while let Some(c) = self.peek() {
                        if c == '\n' || c == '\r' || c == '\u{2028}' || c == '\u{2029}' {
                            break;
                        }
                        self.bump();
                    }
                }
                Some('/') if self.peek_at(1) == Some('*') => {
                    let (line, col) = (self.line, self.col);
                    self.bump();
                    self.bump();
                    // Block comments do NOT nest: the first `*/` closes the
                    // comment, so `/* a /* b */ c */` leaves ` c */` as code
                    // (node: SyntaxError on the stray `*/`).
                    loop {
                        match self.peek() {
                            None => {
                                return Err(self.err_at(line, col, "unterminated block comment"))
                            }
                            Some('*') if self.peek_at(1) == Some('/') => {
                                self.bump();
                                self.bump();
                                break;
                            }
                            Some(_) => {
                                self.bump();
                            }
                        }
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    // -- token dispatch ------------------------------------------------------

    fn scan_token(&mut self, c: char, line: u32, col: u32, regex_ok: bool) -> Result<Tok, String> {
        match c {
            '(' => {
                self.bump();
                Ok(Tok::LParen)
            }
            ')' => {
                self.bump();
                Ok(Tok::RParen)
            }
            '{' => {
                self.bump();
                Ok(Tok::LBrace)
            }
            '}' => {
                self.bump();
                Ok(Tok::RBrace)
            }
            '[' => {
                self.bump();
                Ok(Tok::LBracket)
            }
            ']' => {
                self.bump();
                Ok(Tok::RBracket)
            }
            ';' => {
                self.bump();
                Ok(Tok::Semi)
            }
            ',' => {
                self.bump();
                Ok(Tok::Comma)
            }
            '~' => {
                self.bump();
                Ok(Tok::Tilde)
            }
            '?' => {
                self.bump();
                Ok(Tok::Question)
            }
            ':' => {
                self.bump();
                Ok(Tok::Colon)
            }
            '.' => {
                // `.5` is a number; `.x` is the member operator.
                if self.peek_at(1).map(|c| c.is_ascii_digit()).unwrap_or(false) {
                    self.scan_number(line, col)
                } else {
                    self.bump();
                    Ok(Tok::Dot)
                }
            }
            '+' => {
                self.bump();
                match self.peek() {
                    Some('+') => {
                        self.bump();
                        Ok(Tok::PlusPlus)
                    }
                    Some('=') => {
                        self.bump();
                        Ok(Tok::PlusEq)
                    }
                    _ => Ok(Tok::Plus),
                }
            }
            '-' => {
                self.bump();
                match self.peek() {
                    Some('-') => {
                        self.bump();
                        Ok(Tok::MinusMinus)
                    }
                    Some('=') => {
                        self.bump();
                        Ok(Tok::MinusEq)
                    }
                    _ => Ok(Tok::Minus),
                }
            }
            '*' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    Ok(Tok::StarEq)
                } else {
                    Ok(Tok::Star)
                }
            }
            '/' if regex_ok => self.scan_regex(line, col),
            '/' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    Ok(Tok::SlashEq)
                } else {
                    Ok(Tok::Slash)
                }
            }
            '@' => {
                self.bump();
                Ok(Tok::At)
            }
            '%' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    Ok(Tok::PercentEq)
                } else {
                    Ok(Tok::Percent)
                }
            }
            '=' => {
                self.bump();
                match self.peek() {
                    Some('=') => {
                        self.bump();
                        if self.peek() == Some('=') {
                            self.bump();
                            Ok(Tok::EqEqEq)
                        } else {
                            Ok(Tok::EqEq)
                        }
                    }
                    Some('>') => {
                        self.bump();
                        Ok(Tok::Arrow)
                    }
                    _ => Ok(Tok::Assign),
                }
            }
            '!' => {
                self.bump();
                match self.peek() {
                    Some('=') => {
                        self.bump();
                        if self.peek() == Some('=') {
                            self.bump();
                            Ok(Tok::NotEqEq)
                        } else {
                            Ok(Tok::NotEq)
                        }
                    }
                    _ => Ok(Tok::Bang),
                }
            }
            '<' => {
                self.bump();
                match self.peek() {
                    Some('=') => {
                        self.bump();
                        Ok(Tok::Le)
                    }
                    Some('<') => {
                        self.bump();
                        if self.peek() == Some('=') {
                            self.bump();
                            Ok(Tok::ShlEq)
                        } else {
                            Ok(Tok::Shl)
                        }
                    }
                    _ => Ok(Tok::Lt),
                }
            }
            '>' => {
                self.bump();
                match self.peek() {
                    Some('=') => {
                        self.bump();
                        Ok(Tok::Ge)
                    }
                    Some('>') => {
                        self.bump();
                        match self.peek() {
                            Some('>') => {
                                self.bump();
                                if self.peek() == Some('=') {
                                    self.bump();
                                    Ok(Tok::UShrEq)
                                } else {
                                    Ok(Tok::UShr)
                                }
                            }
                            Some('=') => {
                                self.bump();
                                Ok(Tok::ShrEq)
                            }
                            _ => Ok(Tok::Shr),
                        }
                    }
                    _ => Ok(Tok::Gt),
                }
            }
            '&' => {
                self.bump();
                match self.peek() {
                    Some('&') => {
                        self.bump();
                        Ok(Tok::AndAnd)
                    }
                    Some('=') => {
                        self.bump();
                        Ok(Tok::AmpEq)
                    }
                    _ => Ok(Tok::Amp),
                }
            }
            '|' => {
                self.bump();
                match self.peek() {
                    Some('|') => {
                        self.bump();
                        Ok(Tok::OrOr)
                    }
                    Some('=') => {
                        self.bump();
                        Ok(Tok::PipeEq)
                    }
                    _ => Ok(Tok::Pipe),
                }
            }
            '^' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    Ok(Tok::CaretEq)
                } else {
                    Ok(Tok::Caret)
                }
            }
            '"' | '\'' => self.scan_string(c, line, col),
            '`' => self.scan_template(line, col),
            // The numeric pre-pass marks a literal the grammar rejects (a
            // misplaced `_` separator, a legacy-octal fraction, …) with this
            // control character; report it at the literal's own position.
            super::NUM_LIT_ERR => {
                Err(self.err_at(line, col, "invalid numeric literal"))
            }
            // The pre-pass marks a `\uXXXX` escape that cannot be part of an
            // identifier (`\u007B`, `this\u002E`, `1\u002C2`, `var\u0020x`, …)
            // with this control character; report it at its own position.
            super::ESC_ERR => {
                Err(self.err_at(
                    line,
                    col,
                    "invalid Unicode escape sequence (an escape may only appear inside an identifier)",
                ))
            }
            c if c.is_ascii_digit() => self.scan_number(line, col),
            c if is_ident_start(c) => self.scan_ident(),
            _ => Err(self.err_at(line, col, &format!("unexpected character `{}`", c))),
        }
    }

    fn scan_ident(&mut self) -> Result<Tok, String> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if is_ident_char(c) {
                self.bump();
            } else {
                break;
            }
        }
        let text = self.slice(start, self.pos);
        if let Some(name) = text.strip_prefix(super::PRIVATE_SENTINEL) {
            if !name.chars().next().is_some_and(super::ident_start) {
                return Err("SyntaxError: invalid private identifier start".into());
            }
        }
        match Kw::from_str(&text) {
            Some(kw) => Ok(Tok::Kw(kw)),
            None => Ok(Tok::Ident(text)),
        }
    }

    // -- numbers -------------------------------------------------------------

    fn scan_number(&mut self, line: u32, col: u32) -> Result<Tok, String> {
        // Hexadecimal: 0x / 0X
        if self.peek() == Some('0')
            && matches!(self.peek_at(1), Some('x') | Some('X'))
        {
            self.bump();
            self.bump();
            let digits_start = self.pos;
            while let Some(c) = self.peek() {
                if c.is_ascii_hexdigit() {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.pos == digits_start {
                return Err(self.err_at(line, col, "invalid numeric literal: no digits after `0x`"));
            }
            let raw = self.slice(digits_start, self.pos);
            if let Some(c) = self.peek() {
                if is_ident_start(c) {
                    return Err(self.err_at(
                        line,
                        col,
                        "invalid numeric literal: identifier immediately after number",
                    ));
                }
            }
            return Ok(hex_literal(&raw));
        }

        let start = self.pos;
        let mut is_float = false;

        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.bump();
            } else {
                break;
            }
        }

        // Annex B LegacyOctalIntegerLiteral ends before a member dot.
        // Preserve its sloppy-only token kind even though its value is base 8.
        let integer = self.slice(start, self.pos);
        if integer.len() > 1 && integer.starts_with('0')
            && integer.bytes().all(|b| matches!(b, b'0'..=b'7'))
            && !matches!(self.peek(), Some(c) if is_ident_char(c))
        {
            if let Ok(value) = i64::from_str_radix(&integer, 8) {
                return Ok(Tok::LegacyOctal(value));
            }
        }

        // Fractional part. The lexical grammar's longest-match rule makes a
        // `.` immediately after the integer digits part of the numeric
        // literal (`DecimalIntegerLiteral . DecimalDigits_opt`), so `1.foo`
        // is the number `1.` followed by the identifier `foo` — a SyntaxError
        // in node, not a member access. A *second* dot is a member access
        // (`0.5.toString()`, `1..toString()`), which the code below leaves
        // alone because only the first dot is consumed here.
        if self.peek() == Some('.') {
            is_float = true;
            self.bump();
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    self.bump();
                } else {
                    break;
                }
            }
        }

        // Exponent part.
        if matches!(self.peek(), Some('e') | Some('E')) {
            let save_pos = self.pos;
            let save_line = self.line;
            let save_col = self.col;
            self.bump();
            if matches!(self.peek(), Some('+') | Some('-')) {
                self.bump();
            }
            if matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                is_float = true;
                while let Some(c) = self.peek() {
                    if c.is_ascii_digit() {
                        self.bump();
                    } else {
                        break;
                    }
                }
            } else {
                // Not an exponent after all — rewind so `1e` reports cleanly.
                self.pos = save_pos;
                self.line = save_line;
                self.col = save_col;
                return Err(self.err_at(line, col, "invalid numeric literal: exponent has no digits"));
            }
        }

        if let Some(c) = self.peek() {
            if is_ident_start(c) {
                return Err(self.err_at(
                    line,
                    col,
                    "invalid numeric literal: identifier immediately after number",
                ));
            }
        }

        let raw = self.slice(start, self.pos);
        if is_float {
            match raw.parse::<f64>() {
                Ok(f) => Ok(Tok::Float(f)),
                Err(_) => {
                    Err(self.err_at(line, col, &format!("invalid numeric literal `{}`", raw)))
                }
            }
        } else {
            match raw.parse::<i64>() {
                Ok(i) => {
                    // `0` followed by more digits is a legacy octal (or
                    // non-octal decimal) literal: Annex B sloppy-only syntax,
                    // an early error in strict mode (the parser decides).
                    if raw.len() > 1 && raw.starts_with('0') {
                        Ok(Tok::LegacyOctal(i))
                    } else {
                        Ok(Tok::Int(i))
                    }
                }
                Err(_) => match raw.parse::<f64>() {
                    // Too large for i64: JS gives a double.
                    Ok(f) => Ok(Tok::Float(f)),
                    Err(_) => {
                        Err(self.err_at(line, col, &format!("invalid numeric literal `{}`", raw)))
                    }
                },
            }
        }
    }

    // -- strings -------------------------------------------------------------

    fn scan_string(&mut self, quote: char, line: u32, col: u32) -> Result<Tok, String> {
        self.bump(); // opening quote
        let mut out = String::new();
        let mut invalid = false;
        loop {
            match self.peek() {
                None => return Err(self.err_at(line, col, "unterminated string literal")),
                Some(c) if c == quote => {
                    self.bump();
                    return Ok(Tok::Str(out));
                }
                Some('\n') | Some('\r') => {
                    return Err(self.err_at(line, col, "unterminated string literal"));
                }
                Some('\\') => {
                    self.bump();
                    self.scan_escape(&mut out, false, &mut invalid)?;
                }
                Some(c) => {
                    self.push_raw_char(&mut out,c);
                    self.bump();
                }
            }
        }
    }

    fn scan_template(&mut self, line: u32, col: u32) -> Result<Tok, String> {
        self.bump(); // opening backtick
        let mut out = String::new();
        // In a template literal an invalid escape sequence does not error at
        // lex time: it is legal when the template is tagged (cooked value
        // `undefined`). The token is marked `TemplateInvalid` so the parser
        // can reject it in untagged position.
        let mut invalid = false;
        loop {
            match self.peek() {
                None => return Err(self.err_at(line, col, "unterminated template literal")),
                Some('`') => {
                    self.bump();
                    return Ok(if invalid { Tok::TemplateInvalid(out) } else { Tok::Template(out) });
                }
                Some('\\') => {
                    self.bump();
                    self.scan_escape(&mut out, true, &mut invalid)?;
                }
                Some('$') if self.peek_at(1) == Some('{') => {
                    return Err(self.err_at(
                        self.line,
                        self.col,
                        "template literal substitutions (`${...}`) are not supported \
                         in the closed-world subset",
                    ));
                }
                Some(c) => {
                    self.push_raw_char(&mut out,c);
                    self.bump();
                }
            }
        }
    }

    /// Scan a regular expression literal; the leading `/` is current. A `/`
    /// inside a `[...]` class does not end the literal, and `\` escapes the
    /// next character. Returns the pattern and the flag letters.
    fn scan_regex(&mut self, line: u32, col: u32) -> Result<Tok, String> {
        self.bump(); // opening `/`
        let mut pat = String::new();
        let mut in_class = false;
        loop {
            match self.peek() {
                None => {
                    return Err(self.err_at(line, col, "unterminated regular expression literal"))
                }
                Some('\n') | Some('\r') | Some('\u{2028}') | Some('\u{2029}') => {
                    return Err(self.err_at(line, col, "unterminated regular expression literal"));
                }
                Some('\\') => {
                    pat.push('\\');
                    self.bump();
                    match self.peek() {
                        // `RegularExpressionBackslashSequence` may not
                        // contain a LineTerminator, so `/\<LF>/` is a
                        // SyntaxError (node: "Invalid regular expression:
                        // missing /").
                        Some('\n') | Some('\r') | Some('\u{2028}') | Some('\u{2029}') => {
                            return Err(self.err_at(
                                line,
                                col,
                                "unterminated regular expression literal",
                            ))
                        }
                        Some(c) => {
                            self.push_raw_char(&mut pat,c);
                            self.bump();
                        }
                        None => {
                            return Err(
                                self.err_at(line, col, "unterminated regular expression literal")
                            )
                        }
                    }
                }
                Some('[') => {
                    in_class = true;
                    pat.push('[');
                    self.bump();
                }
                Some(']') => {
                    in_class = false;
                    pat.push(']');
                    self.bump();
                }
                Some('/') if !in_class => {
                    self.bump();
                    break;
                }
                Some(c) => {
                    self.push_raw_char(&mut pat,c);
                    self.bump();
                }
            }
        }
        let mut flags = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_alphabetic() {
                flags.push(c);
                self.bump();
            } else if c == '\\' {
                // Flags are IdentifierParts written literally: an escape
                // sequence is not a valid flag (`/./\u0067` is a SyntaxError
                // in node). The pre-pass copies such an escape verbatim so it
                // reaches this check instead of being decoded into a letter.
                return Err(self.err_at(
                    line,
                    col,
                    "invalid regular expression flags (an escape sequence is not a valid flag)",
                ));
            } else {
                break;
            }
        }
        // A RegExp *literal* has Early Errors for invalid flags and pattern
        // grammar.  Desugaring it into `new RegExp(...)` without validation
        // delayed these errors until runtime (or evaluated $DONOTEVALUATE).
        // Check the literal once here with our ECMA-262-capable parser.
        // This is separate from the dynamic RegExp constructor, which must
        // still throw its syntax failures at runtime.
        crate::runtime::regexp::Flags::parse(&flags)
            .map_err(|e| self.err_at(line, col, &e))?;
        // Early errors concern grammar, not regex execution resources.
        // Avoid compiling a regex just to parse a Script. The grammar-only
        // validator retains all syntax checks but does not impose the
        // compiler's size limits. Runtime construction keeps those limits.
        let validation=if self.surrogate_offsets.is_empty(){std::borrow::Cow::Borrowed(pat.as_str())}
        else{
            let mut units=Vec::new();let mut prev=0;
            for &(offset,unit) in &self.surrogate_offsets{
                units.extend(pat[prev..offset].encode_utf16());units.push(unit);
                prev=offset+char::REPLACEMENT_CHARACTER.len_utf8();
            }
            units.extend(pat[prev..].encode_utf16());
            std::borrow::Cow::Owned(crate::runtime::regexp::encode_utf16_pattern(&units,&flags)
                .map_err(|e|self.err_at(line,col,&e))?)
        };
        if !corvus_regex_ecma262::Regex::is_valid_pattern(&validation, &flags) {
            return Err(self.err_at(line, col, "invalid RegExp literal grammar"));
        }
        Ok(Tok::Regex(pat, flags))
    }

    /// In a template literal an invalid escape does not error: the cooked
    /// value is `undefined` (carried here as U+FFFD) and `invalid` is set so
    /// the token becomes `TemplateInvalid`. In a string literal (or an
    /// untagged template) the same escape is a syntax error. `consume`
    /// swallows the offending character when it is part of the escape (an
    /// unknown escape like `\$`); it is false for a malformed `\x`/`\u`
    /// escape, where the non-hex character (possibly the closing backtick)
    /// must be left in place.
    fn invalid_escape(
        &mut self,
        out: &mut String,
        tmpl: bool,
        invalid: &mut bool,
        err: String,
        consume: bool,
    ) -> Result<(), String> {
        if tmpl {
            *invalid = true;
            out.push('\u{FFFD}');
            if consume && self.peek().is_some() {
                self.bump();
            }
            Ok(())
        } else {
            Err(err)
        }
    }

    /// Combine consecutive escaped UTF-16 high/low surrogates into one
    /// scalar. Lone surrogates remain represented as U+FFFD.
    fn consume_low_surrogate_escape(&mut self, high: u32) -> Option<char> {
        if !(0xD800..=0xDBFF).contains(&high)
            || self.peek() != Some('\\')
            || self.peek_at(1) != Some('u')
        {
            return None;
        }
        let (low, chars_to_consume) = if self.peek_at(2) == Some('{') {
            let mut i = 3;
            let mut number = 0u32;
            while let Some(c) = self.peek_at(i) {
                if !c.is_ascii_hexdigit() { break; }
                number = number.checked_mul(16)?.checked_add(c.to_digit(16)?)?;
                i += 1;
            }
            if i == 3 || self.peek_at(i) != Some('}') {
                return None;
            }
            (number, i + 1)
        } else {
            let mut number = 0u32;
            for i in 2..6 {
                let digit = self.peek_at(i)?.to_digit(16)?;
                number = number * 16 + digit;
            }
            (number, 6)
        };
        if !(0xDC00..=0xDFFF).contains(&low) {
            return None;
        }
        let scalar = 0x10000 + (high - 0xD800) * 0x400 + (low - 0xDC00);
        let scalar = char::from_u32(scalar)?;
        for _ in 0..chars_to_consume { self.bump(); }
        Some(scalar)
    }

    /// Scan one escape sequence (the backslash is already consumed).
    /// `tmpl` selects template-literal rules (invalid escapes are tolerated
    /// and flagged); `invalid` collects the flag.
    fn scan_escape(
        &mut self,
        out: &mut String,
        tmpl: bool,
        invalid: &mut bool,
    ) -> Result<(), String> {
        let (line, col) = (self.line, self.col);
        let c = match self.peek() {
            Some(c) => c,
            None => return Err(self.err_at(line, col, "unterminated string literal")),
        };
        match c {
            'n' => {
                self.bump();
                out.push('\n');
            }
            't' => {
                self.bump();
                out.push('\t');
            }
            'r' => {
                self.bump();
                out.push('\r');
            }
            'b' => {
                self.bump();
                out.push('\u{8}');
            }
            'f' => {
                self.bump();
                out.push('\u{c}');
            }
            'v' => {
                self.bump();
                out.push('\u{b}');
            }
            '0' => {
                self.bump();
                // Annex B (sloppy mode): `\0` followed by an octal digit is
                // a legacy octal escape (`"\01"` is the char 1 in node), not
                // NUL + the digit. `\08`/`\09` are NUL + "8"/"9" as *values*,
                // but node still rejects them in strict mode ("Octal escape
                // sequences are not allowed in strict mode") and treats them
                // as NotEscapeSequence in a template (cooked value undefined),
                // so they carry the same markers.
                if matches!(self.peek(), Some(d) if d == '8' || d == '9') {
                    if tmpl {
                        *invalid = true;
                        out.push('\u{FFFD}');
                    } else {
                        self.str_octal = true;
                        out.push('\0');
                    }
                } else if matches!(self.peek(), Some(d) if ('0'..='7').contains(&d)) {
                    let mut v = 0u32;
                    let mut count = 0;
                    while count < 3 {
                        match self.peek() {
                            Some(d) if ('0'..='7').contains(&d) => {
                                v = v * 8 + d.to_digit(8).unwrap();
                                self.bump();
                                count += 1;
                            }
                            _ => break,
                        }
                    }
                    if tmpl {
                        // An octal escape is always invalid in a template:
                        // the cooked value is undefined (carried as U+FFFD)
                        // and the digits are consumed with the escape.
                        *invalid = true;
                        out.push('\u{FFFD}');
                    } else {
                        // Legacy octal escape in a string literal: legal in
                        // sloppy mode, an early error in strict mode.
                        self.str_octal = true;
                        out.push(char::from_u32(v).unwrap_or('\u{FFFD}'));
                    }
                } else {
                    out.push('\0');
                }
            }
            '1'..='7' => {
                // Annex B legacy octal escape, accepted by node in sloppy
                // string literals: `"\12"` is LF, `"\377"` is U+00FF. Up to
                // three octal digits when the first is 0-3, two when 4-7
                // (node: `"\400"` is "\40" + "0"). In a template literal an
                // octal escape is always invalid.
                let first = c.to_digit(8).unwrap();
                self.bump();
                let max_digits = if first <= 3 { 3 } else { 2 };
                let mut v = first;
                let mut count = 1;
                while count < max_digits {
                    match self.peek() {
                        Some(d) if ('0'..='7').contains(&d) => {
                            v = v * 8 + d.to_digit(8).unwrap();
                            self.bump();
                            count += 1;
                        }
                        _ => break,
                    }
                }
                if tmpl {
                    *invalid = true;
                    out.push('\u{FFFD}');
                } else {
                    // Legacy octal escape in a string literal: legal in
                    // sloppy mode, an early error in strict mode.
                    self.str_octal = true;
                    out.push(char::from_u32(v).unwrap_or('\u{FFFD}'));
                }
            }
            '8' | '9' => {
                // Annex B: `\8`/`\9` are the literal characters "8"/"9" in
                // sloppy string literals (invalid in templates, where the
                // cooked value is undefined). They are early errors in strict
                // mode too (a NonOctalDecimalEscapeSequence).
                self.bump();
                if tmpl {
                    *invalid = true;
                    out.push('\u{FFFD}');
                } else {
                    self.str_octal = true;
                    out.push(c);
                }
            }
            'x' => {
                self.bump();
                match self.scan_hex_digits(2, line, col, "\\x") {
                    Ok(v) => match char::from_u32(v) {
                        Some(ch) => out.push(ch),
                        None => {
                            return self.invalid_escape(
                                out,
                                tmpl,
                                invalid,
                                self.err_at(line, col, "invalid `\\x` escape sequence"),
                                false,
                            );
                        }
                    },
                    Err(e) => return self.invalid_escape(out, tmpl, invalid, e, false),
                }
            }
            'u' => {
                self.bump();
                if self.peek() == Some('{') {
                    self.bump();
                    let start = self.pos;
                    while let Some(c) = self.peek() {
                        if c.is_ascii_hexdigit() {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    if self.pos == start || self.peek() != Some('}') {
                        return self.invalid_escape(
                            out,
                            tmpl,
                            invalid,
                            self.err_at(line, col, "invalid `\\u{...}` escape sequence"),
                            false,
                        );
                    }
                    let raw = self.slice(start, self.pos);
                    self.bump(); // `}`
                    let v = u32::from_str_radix(&raw, 16)
                        .map_err(|_| self.err_at(line, col, "invalid `\\u{...}` escape sequence"))?;
                    if (0xD800..=0xDFFF).contains(&v) {
                        // A lone surrogate is a legal string code unit; Rust
                        // `String` cannot hold it, so carry U+FFFD.
                        let scalar = self.consume_low_surrogate_escape(v);
                        if scalar.is_none() {
                            self.str_lone_surrogate = true;
                            self.surrogate_offsets.push((out.len(),v as u16));
                        }
                        out.push(scalar.unwrap_or('\u{FFFD}'));
                    } else {
                        match char::from_u32(v) {
                            Some(ch) => out.push(ch),
                            None => {
                                return self.invalid_escape(
                                    out,
                                    tmpl,
                                    invalid,
                                    self.err_at(line, col, "invalid `\\u{...}` escape sequence"),
                                    false,
                                );
                            }
                        }
                    }
                } else {
                    match self.scan_hex_digits(4, line, col, "\\u") {
                        Ok(v) => {
                            if (0xD800..=0xDFFF).contains(&v) {
                                // Lone surrogate: legal in a string, carried as
                                // U+FFFD (Rust `String` cannot hold surrogates).
                                let scalar = self.consume_low_surrogate_escape(v);
                                if scalar.is_none() {
                                    self.str_lone_surrogate = true;
                            self.surrogate_offsets.push((out.len(),v as u16));
                                }
                                out.push(scalar.unwrap_or('\u{FFFD}'));
                            } else {
                                match char::from_u32(v) {
                                    Some(ch) => out.push(ch),
                                    None => {
                                        return self.invalid_escape(
                                            out,
                                            tmpl,
                                            invalid,
                                            self.err_at(
                                                line,
                                                col,
                                                "invalid `\\u` escape sequence (surrogate code point)",
                                            ),
                                            false,
                                        );
                                    }
                                }
                            }
                        }
                        Err(e) => return self.invalid_escape(out, tmpl, invalid, e, false),
                    }
                }
            }
            '\\' => {
                self.bump();
                out.push('\\');
            }
            '"' => {
                self.bump();
                out.push('"');
            }
            '\'' => {
                self.bump();
                out.push('\'');
            }
            '`' => {
                self.bump();
                out.push('`');
            }
            // Line continuation: backslash + LineTerminator (LF, CR, LS, PS)
            // contributes nothing.
            '\n' | '\r' | '\u{2028}' | '\u{2029}' => {
                self.bump();
                if c == '\r' && self.peek() == Some('\n') {
                    self.bump();
                }
            }
            // ECMAScript IdentityEscape/NonEscapeCharacter is valid.
            // Malformed hex and Unicode escapes stay invalid.
            _ => {
                self.bump();
                self.push_raw_char(out,c);
            }
        }
        Ok(())
    }

    /// Read exactly `n` hex digits for a `\x`/`\u` escape.
    fn scan_hex_digits(
        &mut self,
        n: usize,
        line: u32,
        col: u32,
        what: &str,
    ) -> Result<u32, String> {
        let start = self.pos;
        for _ in 0..n {
            match self.peek() {
                Some(c) if c.is_ascii_hexdigit() => {
                    self.bump();
                }
                _ => {
                    return Err(self.err_at(
                        line,
                        col,
                        &format!("invalid `{}` escape sequence: expected {} hex digits", what, n),
                    ));
                }
            }
        }
        let raw = self.slice(start, self.pos);
        u32::from_str_radix(&raw, 16)
            .map_err(|_| self.err_at(line, col, &format!("invalid `{}` escape sequence", what)))
    }
}

/// Convert a hex literal body to a token. Values that fit in `i64` stay
/// integers; larger ones degrade to `f64` (matching JS, where an integer
/// literal too large for the 64-bit range becomes a double).
fn hex_literal(raw: &str) -> Tok {
    let mut acc: u128 = 0;
    let mut overflow = false;
    for c in raw.chars() {
        let digit = c.to_digit(16).unwrap_or(0) as u128;
        match acc.checked_mul(16).and_then(|a| a.checked_add(digit)) {
            Some(v) => acc = v,
            None => {
                overflow = true;
                break;
            }
        }
    }
    if !overflow && acc <= i64::MAX as u128 {
        Tok::Int(acc as i64)
    } else {
        let mut f = 0.0f64;
        for c in raw.chars() {
            f = f * 16.0 + c.to_digit(16).unwrap_or(0) as f64;
        }
        Tok::Float(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(src: &str) -> Vec<Tok> {
        tokenize(src)
            .unwrap_or_else(|e| panic!("lex failed: {}", e))
            .into_iter()
            .map(|t| t.tok)
            .collect()
    }

    fn kinds(src: &str) -> Vec<Tok> {
        let mut v = toks(src);
        // Drop the trailing Eof for compact assertions.
        assert_eq!(v.last(), Some(&Tok::Eof));
        v.pop();
        v
    }

    fn err(src: &str) -> String {
        match tokenize(src) {
            Ok(_) => panic!("expected lex error for {:?}", src),
            Err(e) => e,
        }
    }

    // ---------- basics ----------

    #[test]
    fn test_empty_source_is_eof_only() {
        assert_eq!(toks(""), vec![Tok::Eof]);
        assert_eq!(toks("   \n\t "), vec![Tok::Eof]);
    }

    #[test]
    fn test_all_punctuators() {
        assert_eq!(
            kinds("( ) { } [ ] ; , . ? :"),
            vec![
                Tok::LParen,
                Tok::RParen,
                Tok::LBrace,
                Tok::RBrace,
                Tok::LBracket,
                Tok::RBracket,
                Tok::Semi,
                Tok::Comma,
                Tok::Dot,
                Tok::Question,
                Tok::Colon,
            ]
        );
    }

    #[test]
    fn test_all_arithmetic_and_assignment_operators() {
        // In a bare token soup a `/` after an operator would start a regex,
        // so the operators are exercised in expression position, where the
        // preceding identifier/literal makes `/` and `/=` division.
        assert_eq!(
            kinds("a + b - c * d / e % f"),
            vec![
                Tok::Ident("a".into()),
                Tok::Plus,
                Tok::Ident("b".into()),
                Tok::Minus,
                Tok::Ident("c".into()),
                Tok::Star,
                Tok::Ident("d".into()),
                Tok::Slash,
                Tok::Ident("e".into()),
                Tok::Percent,
                Tok::Ident("f".into()),
            ]
        );
        assert_eq!(
            kinds("a = b += c -= d *= e /= f %= g"),
            vec![
                Tok::Ident("a".into()),
                Tok::Assign,
                Tok::Ident("b".into()),
                Tok::PlusEq,
                Tok::Ident("c".into()),
                Tok::MinusEq,
                Tok::Ident("d".into()),
                Tok::StarEq,
                Tok::Ident("e".into()),
                Tok::SlashEq,
                Tok::Ident("f".into()),
                Tok::PercentEq,
                Tok::Ident("g".into()),
            ]
        );
    }

    #[test]
    fn test_all_comparison_operators() {
        assert_eq!(
            kinds("== != === !== < <= > >="),
            vec![
                Tok::EqEq,
                Tok::NotEq,
                Tok::EqEqEq,
                Tok::NotEqEq,
                Tok::Lt,
                Tok::Le,
                Tok::Gt,
                Tok::Ge,
            ]
        );
    }

    #[test]
    fn test_logical_and_bitwise_operators() {
        assert_eq!(
            kinds("&& || ! & | ^ ~ << >> >>> &= |= ^= <<= >>= >>>="),
            vec![
                Tok::AndAnd,
                Tok::OrOr,
                Tok::Bang,
                Tok::Amp,
                Tok::Pipe,
                Tok::Caret,
                Tok::Tilde,
                Tok::Shl,
                Tok::Shr,
                Tok::UShr,
                Tok::AmpEq,
                Tok::PipeEq,
                Tok::CaretEq,
                Tok::ShlEq,
                Tok::ShrEq,
                Tok::UShrEq,
            ]
        );
    }

    #[test]
    fn test_increment_decrement_and_arrow() {
        assert_eq!(kinds("++ -- =>"), vec![Tok::PlusPlus, Tok::MinusMinus, Tok::Arrow]);
    }

    #[test]
    fn test_adjacent_operators_are_maximal_munch() {
        // `a<<=b` must not lex as `a` `<` `<=` `b`.
        assert_eq!(kinds("a<<=b"), vec![Tok::Ident("a".into()), Tok::ShlEq, Tok::Ident("b".into())]);
        assert_eq!(kinds("a>>>=b"), vec![Tok::Ident("a".into()), Tok::UShrEq, Tok::Ident("b".into())]);
        assert_eq!(kinds("a===b"), vec![Tok::Ident("a".into()), Tok::EqEqEq, Tok::Ident("b".into())]);
        assert_eq!(kinds("a!==b"), vec![Tok::Ident("a".into()), Tok::NotEqEq, Tok::Ident("b".into())]);
    }

    // ---------- keywords and identifiers ----------

    #[test]
    fn test_all_keywords() {
        assert_eq!(
            kinds(
                "let const var function return if else while for do switch case default \
                 break continue true false null undefined new typeof delete void in of \
                 instanceof with try catch finally throw"
            ),
            vec![
                Tok::Kw(Kw::Let),
                Tok::Kw(Kw::Const),
                Tok::Kw(Kw::Var),
                Tok::Kw(Kw::Function),
                Tok::Kw(Kw::Return),
                Tok::Kw(Kw::If),
                Tok::Kw(Kw::Else),
                Tok::Kw(Kw::While),
                Tok::Kw(Kw::For),
                Tok::Kw(Kw::Do),
                Tok::Kw(Kw::Switch),
                Tok::Kw(Kw::Case),
                Tok::Kw(Kw::Default),
                Tok::Kw(Kw::Break),
                Tok::Kw(Kw::Continue),
                Tok::Kw(Kw::True),
                Tok::Kw(Kw::False),
                Tok::Kw(Kw::Null),
                Tok::Kw(Kw::Undefined),
                Tok::Kw(Kw::New),
                Tok::Kw(Kw::TypeOf),
                Tok::Kw(Kw::Delete),
                Tok::Kw(Kw::Void),
                Tok::Kw(Kw::In),
                Tok::Kw(Kw::Of),
                Tok::Kw(Kw::InstanceOf),
                Tok::Kw(Kw::With),
                Tok::Kw(Kw::Try),
                Tok::Kw(Kw::Catch),
                Tok::Kw(Kw::Finally),
                Tok::Kw(Kw::Throw),
            ]
        );
    }

    #[test]
    fn test_exception_keywords() {
        assert_eq!(
            kinds("try catch finally throw"),
            vec![Tok::Kw(Kw::Try), Tok::Kw(Kw::Catch), Tok::Kw(Kw::Finally), Tok::Kw(Kw::Throw)]
        );
        // Keyword prefixes stay identifiers.
        assert_eq!(
            kinds("trying catcher finallys throws"),
            vec![
                Tok::Ident("trying".into()),
                Tok::Ident("catcher".into()),
                Tok::Ident("finallys".into()),
                Tok::Ident("throws".into()),
            ]
        );
        // The words are still legal property names: `p.catch`, `p.try`.
        assert_eq!(
            kinds("p.catch p.try p.finally p.throw"),
            vec![
                Tok::Ident("p".into()),
                Tok::Dot,
                Tok::Kw(Kw::Catch),
                Tok::Ident("p".into()),
                Tok::Dot,
                Tok::Kw(Kw::Try),
                Tok::Ident("p".into()),
                Tok::Dot,
                Tok::Kw(Kw::Finally),
                Tok::Ident("p".into()),
                Tok::Dot,
                Tok::Kw(Kw::Throw),
            ]
        );
    }

    #[test]
    fn test_unicode_identifier_properties_preserve_spelling() {
        assert_eq!(kinds("a\u{0301}; ℘; w; a\u{200c};"),
            vec![Tok::Ident("a\u{0301}".into()), Tok::Semi,
                 Tok::Ident("℘".into()), Tok::Semi, Tok::Ident("w".into()),
                 Tok::Semi, Tok::Ident("a\u{200c}".into()), Tok::Semi]);
        assert!(tokenize("\u{0301}a;").is_err());
        assert!(tokenize("\u{200d}a;").is_err());
        assert!(super::super::parse(r"var a\u0301 = 1; var ℘ = 2;").is_ok());
        assert!(super::super::parse(r"class C { #\u0063lass; }").is_ok());
        assert!(super::super::parse(r"class C { #\u0301; }").is_err());
    }

    #[test]
    fn test_identifiers_with_dollar_and_underscore() {
        assert_eq!(
            kinds("$ _ $foo _bar a1 __x1__ CamelCase snake_case"),
            vec![
                Tok::Ident("$".into()),
                Tok::Ident("_".into()),
                Tok::Ident("$foo".into()),
                Tok::Ident("_bar".into()),
                Tok::Ident("a1".into()),
                Tok::Ident("__x1__".into()),
                Tok::Ident("CamelCase".into()),
                Tok::Ident("snake_case".into()),
            ]
        );
    }

    #[test]
    fn test_keyword_prefix_is_identifier() {
        assert_eq!(
            kinds("letters lets iff"),
            vec![
                Tok::Ident("letters".into()),
                Tok::Ident("lets".into()),
                Tok::Ident("iff".into()),
            ]
        );
    }

    // ---------- numbers ----------

    #[test]
    fn test_integer_literals() {
        assert_eq!(kinds("0 42 1000"), vec![Tok::Int(0), Tok::Int(42), Tok::Int(1000)]);
    }

    #[test]
    fn test_float_literals() {
        assert_eq!(
            kinds("1.5 0.25 .5 1. 3.14159"),
            vec![
                Tok::Float(1.5),
                Tok::Float(0.25),
                Tok::Float(0.5),
                Tok::Float(1.0),
                Tok::Float(3.14159),
            ]
        );
    }

    #[test]
    fn test_hex_literals() {
        assert_eq!(kinds("0x0 0xff 0xDEADBEEF 0X10"), vec![
            Tok::Int(0),
            Tok::Int(255),
            Tok::Int(3735928559),
            Tok::Int(16)
        ]);
    }

    #[test]
    fn test_exponent_literals() {
        assert_eq!(kinds("1e10 1E5 1.5e-3 2.5e+3 1e0"), vec![
            Tok::Float(1e10),
            Tok::Float(100000.0),
            Tok::Float(0.0015),
            Tok::Float(2500.0),
            Tok::Float(1.0)
        ]);
    }

    #[test]
    fn test_number_then_member_access() {
        // `1.5.toString()` — the dot must not be swallowed by the number.
        assert_eq!(
            kinds("1.5.toString"),
            vec![Tok::Float(1.5), Tok::Dot, Tok::Ident("toString".into())]
        );
        assert_eq!(
            kinds("1..toString"),
            vec![Tok::Float(1.0), Tok::Dot, Tok::Ident("toString".into())]
        );
    }

    #[test]
    fn test_huge_integer_literal_becomes_float() {
        assert_eq!(kinds("99999999999999999999"), vec![Tok::Float(1e20)]);
    }

    #[test]
    fn test_huge_hex_literal_becomes_float() {
        // 0xFFFFFFFFFFFFFFFF does not fit in i64 → double, like JS.
        assert_eq!(kinds("0xFFFFFFFFFFFFFFFF"), vec![Tok::Float(18446744073709551616.0)]);
        assert_eq!(kinds("0x7FFFFFFFFFFFFFFF"), vec![Tok::Int(i64::MAX)]);
    }

    // ---------- strings ----------

    #[test]
    fn test_string_literals_both_quotes() {
        assert_eq!(kinds("\"hello\""), vec![Tok::Str("hello".into())]);
        assert_eq!(kinds("'hello'"), vec![Tok::Str("hello".into())]);
        assert_eq!(kinds("\"\""), vec![Tok::Str(String::new())]);
    }

    #[test]
    fn test_string_escapes() {
        assert_eq!(kinds(r#""a\nb""#), vec![Tok::Str("a\nb".into())]);
        assert_eq!(kinds(r#""a\tb""#), vec![Tok::Str("a\tb".into())]);
        assert_eq!(kinds(r#""a\\b""#), vec![Tok::Str("a\\b".into())]);
        assert_eq!(kinds(r#""a\"b""#), vec![Tok::Str("a\"b".into())]);
        assert_eq!(kinds(r#"'a\'b'"#), vec![Tok::Str("a'b".into())]);
        assert_eq!(kinds(r#""a\0b""#), vec![Tok::Str("a\0b".into())]);
        assert_eq!(kinds(r#""\x41\x42""#), vec![Tok::Str("AB".into())]);
        assert_eq!(kinds(r#""\u0041\u00e9""#), vec![Tok::Str("A\u{e9}".into())]);
        assert_eq!(kinds(r#""\u{1F600}""#), vec![Tok::Str("\u{1F600}".into())]);
        assert_eq!(kinds("\"a\\\nb\""), vec![Tok::Str("ab".into())]);
        // Annex B legacy octal escapes (sloppy string literals; node
        // accepts them): `"\12"` is LF, `"\377"` is U+00FF, `"\400"` is
        // `"\40"` + "0", `"\8"`/`"\9"` are the literal digits, `"\01"` is
        // the char 1, and `"\08"` is NUL + "8".
        assert_eq!(kinds(r#""\12""#), vec![Tok::Str("\n".into())]);
        assert_eq!(kinds(r#""\377""#), vec![Tok::Str("\u{ff}".into())]);
        assert_eq!(kinds(r#""\400""#), vec![Tok::Str(" 0".into())]);
        assert_eq!(kinds(r#""\8\9""#), vec![Tok::Str("89".into())]);
        assert_eq!(kinds(r#""\01""#), vec![Tok::Str("\u{1}".into())]);
        assert_eq!(kinds(r#""\08""#), vec![Tok::Str("\u{0}8".into())]);
        // In a template literal an octal escape is invalid (tagged templates
        // cook it to undefined): the token is flagged, not an error.
        assert_eq!(
            kinds(r#"`\1`"#),
            vec![Tok::TemplateInvalid("\u{FFFD}".into())]
        );
    }

    #[test]
    fn test_template_literal() {
        assert_eq!(kinds("`hello world`"), vec![Tok::Template("hello world".into())]);
        assert_eq!(kinds("`a\\nb`"), vec![Tok::Template("a\nb".into())]);
        assert_eq!(kinds("``"), vec![Tok::Template(String::new())]);
    }

    // ---------- comments ----------

    #[test]
    fn test_line_comment() {
        assert_eq!(kinds("a // comment\nb"), vec![Tok::Ident("a".into()), Tok::Ident("b".into())]);
        assert_eq!(kinds("a // comment at eof"), vec![Tok::Ident("a".into())]);
        assert_eq!(kinds("// only a comment"), Vec::<Tok>::new());
    }

    #[test]
    fn test_block_comment() {
        assert_eq!(kinds("a /* block */ b"), vec![Tok::Ident("a".into()), Tok::Ident("b".into())]);
        assert_eq!(kinds("a /* multi\nline\ncomment */ b"), vec![
            Tok::Ident("a".into()),
            Tok::Ident("b".into())
        ]);
    }

    #[test]
    fn test_nested_block_comment() {
        // Block comments do not nest: the first `*/` ends the comment, so
        // what follows is code (node: `a /* x /* y */ + b` is `a + b`).
        assert_eq!(
            kinds("a /* outer /* inner */ + b"),
            vec![Tok::Ident("a".into()), Tok::Plus, Tok::Ident("b".into())],
        );
        // A stray `*/` left behind lexes as `*` `/`, and a `/` after `*`
        // starts a regex, so the rest of the line is an unterminated regex.
        // Node reports a SyntaxError on the same input ("Unexpected
        // identifier 'still'"), so the verdict matches.
        let e = err("a /* outer /* inner */ still outer */ b");
        assert!(
            e.contains("unterminated regular expression"),
            "got {}",
            e
        );
    }

    #[test]
    fn test_comment_between_operators() {
        // `a //c\n / b` is division, not a comment start.
        assert_eq!(kinds("a /*x*/ / b"), vec![
            Tok::Ident("a".into()),
            Tok::Slash,
            Tok::Ident("b".into())
        ]);
    }

    // ---------- positions ----------

    #[test]
    fn test_line_and_column_tracking() {
        let ts = tokenize("let x = 1;\n  y = 2;").unwrap();
        assert_eq!(ts[0].line, 1);
        assert_eq!(ts[0].col, 1);
        assert_eq!(ts[1].line, 1);
        assert_eq!(ts[1].col, 5);
        assert_eq!(ts[2].line, 1);
        assert_eq!(ts[2].col, 7);
        // `y` on line 2, column 3.
        let y = ts.iter().find(|t| t.tok == Tok::Ident("y".into())).unwrap();
        assert_eq!((y.line, y.col), (2, 3));
        let eof = ts.last().unwrap();
        assert_eq!((eof.line, eof.col), (2, 9));
    }

    #[test]
    fn test_error_positions_are_reported() {
        // `@` is the decorator token now, so another character pins the
        // position reporting.
        let e = err("let x = \\;");
        assert!(e.starts_with("1:9:"), "got {}", e);
        assert!(e.contains("unexpected character"), "got {}", e);

        // `$` is a valid identifier character, so it must NOT error.
        assert_eq!(kinds("$"), vec![Tok::Ident("$".into())]);

        let e = err("let x = 1;\n  # ;");
        assert!(e.starts_with("2:3:"), "got {}", e);
    }

    // ---------- error cases ----------

    #[test]
    fn test_unterminated_string() {
        let e = err("\"abc");
        assert!(e.contains("unterminated string literal"), "got {}", e);
        assert!(e.starts_with("1:1:"), "got {}", e);
    }

    #[test]
    fn test_newline_in_string_is_unterminated() {
        let e = err("\"abc\ndef\"");
        assert!(e.contains("unterminated string literal"), "got {}", e);
    }

    #[test]
    fn test_unterminated_template() {
        let e = err("`abc");
        assert!(e.contains("unterminated template literal"), "got {}", e);
    }

    #[test]
    fn test_unterminated_block_comment() {
        let e = err("a /* never closed");
        assert!(e.contains("unterminated block comment"), "got {}", e);
        assert!(e.starts_with("1:3:"), "got {}", e);
    }

    #[test]
    fn test_unexpected_character() {
        // `@` is the decorator token; the rest still error.
        for bad in ["#", "\\", "\u{1f600}"] {
            let e = err(bad);
            assert!(e.contains("unexpected character"), "got {} for {:?}", e, bad);
        }
    }

    #[test]
    fn test_invalid_escape_sequence() {
        // IdentityEscape in a string is allowed by ECMAScript.
        assert_eq!(kinds(r#""\q""#), vec![Tok::Str("q".into())]);
    }

    #[test]
    fn test_short_hex_escape() {
        let e = err(r#""\x4""#);
        assert!(e.contains("expected 2 hex digits"), "got {}", e);
        let e = err(r#""\u041""#);
        assert!(e.contains("expected 4 hex digits"), "got {}", e);
    }

    #[test]
    fn test_surrogate_unicode_escape_maps_to_replacement_char() {
        // A lone surrogate is a legal string code unit in JS; Rust `String`
        // cannot hold it, so the lexer carries U+FFFD instead of erroring.
        assert_eq!(kinds(r#""\uD800""#), vec![Tok::Str("\u{FFFD}".into())]);
        assert_eq!(kinds(r#""\u{DFFF}""#), vec![Tok::Str("\u{FFFD}".into())]);
    }

    #[test]
    fn test_hex_with_no_digits() {
        let e = err("0x");
        assert!(e.contains("no digits after `0x`"), "got {}", e);
    }

    #[test]
    fn test_number_immediately_followed_by_identifier() {
        let e = err("123abc");
        assert!(e.contains("identifier immediately after number"), "got {}", e);
    }

    #[test]
    fn test_bad_exponent() {
        let e = err("1e");
        assert!(e.contains("exponent has no digits"), "got {}", e);
    }

    #[test]
    fn test_template_substitution_rejected() {
        let e = err("`a${b}c`");
        assert!(e.contains("substitutions"), "got {}", e);
    }

    #[test]
    fn test_determinism_same_input_same_tokens() {
        let src = "let f = (a, b) => a + b * 2; // c\n/* d */ f(1, 2);";
        let a = tokenize(src).unwrap();
        let b = tokenize(src).unwrap();
        assert_eq!(a, b);
    }

    // ---------- regex literals vs division ----------

    #[test]
    fn test_regex_after_operator_or_start() {
        assert_eq!(kinds("x = /ab+c/gi;"), vec![
            Tok::Ident("x".into()),
            Tok::Assign,
            Tok::Regex("ab+c".into(), "gi".into()),
            Tok::Semi,
        ]);
        assert_eq!(kinds("return /x/"), vec![Tok::Kw(Kw::Return), Tok::Regex("x".into(), "".into())]);
        assert_eq!(kinds("f(a, /re/)"), vec![
            Tok::Ident("f".into()),
            Tok::LParen,
            Tok::Ident("a".into()),
            Tok::Comma,
            Tok::Regex("re".into(), "".into()),
            Tok::RParen,
        ]);
        assert_eq!(kinds("(/[/]/)"), vec![
            Tok::LParen,
            Tok::Regex("[/]".into(), "".into()),
            Tok::RParen,
        ]);
        // `yield`/`await` act as operators before an expression.
        assert_eq!(kinds("yield /abc/i"), vec![
            Tok::Ident("yield".into()),
            Tok::Regex("abc".into(), "i".into()),
        ]);
    }

    #[test]
    fn test_function_decl_regex_goal_and_ecmascript_whitespace() {
        assert!(kinds("function f(a = {}) {} /x/g;").contains(&Tok::Regex("x".into(), "g".into())));
        assert!(kinds("let f = function f() {} / 2;").contains(&Tok::Slash));
        assert!(kinds("let f = () => {} / 2;").contains(&Tok::Slash));
        assert_eq!(kinds("a;\u{feff}b;"), vec![Tok::Ident("a".into()), Tok::Semi, Tok::Ident("b".into()), Tok::Semi]);
        assert!(err("a;\u{0085}b;").contains("unexpected character"));
    }

    #[test]
    fn test_slash_after_expression_end_is_division() {
        assert_eq!(kinds("a / b"), vec![Tok::Ident("a".into()), Tok::Slash, Tok::Ident("b".into())]);
        assert_eq!(kinds("a/b/c"), vec![
            Tok::Ident("a".into()),
            Tok::Slash,
            Tok::Ident("b".into()),
            Tok::Slash,
            Tok::Ident("c".into()),
        ]);
        assert_eq!(kinds("(a) / 2"), vec![
            Tok::LParen,
            Tok::Ident("a".into()),
            Tok::RParen,
            Tok::Slash,
            Tok::Int(2),
        ]);
        assert_eq!(kinds("x++ / 2"), vec![
            Tok::Ident("x".into()),
            Tok::PlusPlus,
            Tok::Slash,
            Tok::Int(2),
        ]);
        assert_eq!(kinds("a /= 2"), vec![
            Tok::Ident("a".into()),
            Tok::SlashEq,
            Tok::Int(2),
        ]);
        assert_eq!(kinds("1 / 2"), vec![Tok::Int(1), Tok::Slash, Tok::Int(2)]);
    }

    #[test]
    fn test_unterminated_regex_errors() {
        let e = err("x = /abc");
        assert!(e.contains("unterminated regular expression"), "got {}", e);
    }

    // ---------- decorators ----------

    #[test]
    fn test_at_token() {
        assert_eq!(kinds("@dec"), vec![Tok::At, Tok::Ident("dec".into())]);
    }

    // ---------- escapes ----------

    #[test]
    fn test_surrogate_escape_pairs_decode_to_a_scalar() {
        let astral = "\u{1D306}".to_string();
        assert_eq!(kinds(r#""\uD834\uDF06""#), vec![Tok::Str(astral.clone())]);
        assert_eq!(kinds(r#""\u{D834}\u{DF06}""#), vec![Tok::Str(astral.clone())]);
        assert_eq!(kinds(r#""\uD834\u{DF06}""#), vec![Tok::Str(astral)]);
        assert_eq!(kinds(r#""\uD834x\uDF06""#),
            vec![Tok::Str("\u{FFFD}x\u{FFFD}".into())]);
    }

    #[test]
    fn test_lone_surrogate_escapes_map_to_replacement_char() {
        assert_eq!(kinds("\"\\uD800\""), vec![Tok::Str("\u{FFFD}".into())]);
        assert_eq!(kinds("\"\\uDC00\""), vec![Tok::Str("\u{FFFD}".into())]);
        assert_eq!(kinds("\"\\u{D800}\""), vec![Tok::Str("\u{FFFD}".into())]);
        // Valid escapes are untouched.
        assert_eq!(kinds("\"\\u0041\""), vec![Tok::Str("A".into())]);
    }

    #[test]
    fn test_line_continuation_ls_ps() {
        assert_eq!(kinds("\"a\\\u{2028}b\""), vec![Tok::Str("ab".into())]);
        assert_eq!(kinds("`a\\\u{2029}b`"), vec![Tok::Template("ab".into())]);
    }

    #[test]
    fn test_template_invalid_escape_flagged() {
        // Tagged-position template with an invalid escape: token is marked.
        assert_eq!(kinds("tag`\\1`"), vec![
            Tok::Ident("tag".into()),
            Tok::TemplateInvalid("\u{FFFD}".into()),
        ]);
        // `\$` is a NonEscapeCharacter, not an invalid escape: node accepts
        // `` `\$` `` (cooked value `$`) in tagged *and* untagged position.
        assert_eq!(kinds("tag`\\$`"), vec![
            Tok::Ident("tag".into()),
            Tok::Template("$".into()),
        ]);
        // Untagged invalid escape in a template is still flagged (the parser
        // rejects it); a valid template is not.
        assert_eq!(kinds("`\\1`"), vec![Tok::TemplateInvalid("\u{FFFD}".into())]);
        assert_eq!(kinds("`\\$`"), vec![Tok::Template("$".into())]);
        assert_eq!(kinds("`ok`"), vec![Tok::Template("ok".into())]);
        // String literals accept Annex B legacy octal escapes in sloppy mode
        // (node: `"\1"` is the char 1), so `"\1"` lexes; genuinely invalid
        // escapes (`\x` with no hex digits) still error at lex time.
        assert_eq!(kinds("\"\\1\""), vec![Tok::Str("\u{1}".into())]);
        let e = err("\"\\xZZ\"");
        assert!(e.contains("invalid `\\x` escape"), "got {}", e);
    }
}
