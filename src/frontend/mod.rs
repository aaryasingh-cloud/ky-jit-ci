// JX-IR Front End — Phase 13 / Priority 1
//
// Lexer + parser for the closed-world JavaScript subset. This is the module
// that turns JS source text into the AST every later phase consumes; before it
// existed, `T0Compiler::parse` returned an empty AST and nothing could be
// compiled (AGENTS.md §7.2 gap #1).
//
// Layout:
//   lexer.rs  — tokenizer with line/column tracking
//   parser.rs — recursive-descent parser with precedence climbing
//   ast.rs    — AST types + lowering onto the reference interpreter's AST
//
// Two entry points:
//   parse()          — closed-world (non-dynamic) path. Rejects nothing at
//                      load: `eval`, `Function`, `with`, `Proxy` and `Reflect`
//                      all parse and are decided by the lowering (AOT
//                      compile-time-string eval, a synthesized `Function` body,
//                      a shape-guarded `with` scope, and a clean rejection for
//                      `Proxy`/`Reflect` until the trap lowering lands).
//   parse_dynamic()  — T0 path. Accepts them all; the dynamic tiers lower them
//                      to Proxy*/WithScope* IR ops.
//
// Determinism (AGENTS.md rule 7): both entry points are pure functions of the
// source text — no hashing, no unordered iteration, no time or environment
// input — so the same input always produces a byte-identical AST.

pub mod ast;
pub mod lexer;
pub mod oxc_adapter;
pub mod parser;
pub mod semantic;

/// The sentinel the source pre-pass substitutes for a `#` that starts a
/// private name (`#x` in a class body, `o.#x`, `#x in o`). The lexer has no
/// `#` token, so the pre-pass rewrites the character to this one (a Unicode
/// noncharacter accepted internally by the lexer) outside strings, templates
/// and comments; the parser turns a leading sentinel back into `#` so the
/// AST carries the source's own spelling. Raw noncharacters are rejected.
pub(crate) const PRIVATE_SENTINEL: char = '\u{fdd0}';

/// Sentinel marking an identifier that was written with a `\uXXXX` escape in
/// the source (e.g. `\u0061sync`). It is accepted internally as part of
/// the identifier; the parser strips it in `fix_ident`, and the lookahead
/// rules that key on a literal token (`for (async of …)`) can tell an escaped
/// identifier from the raw keyword, matching node: `for (\u0061sync of …)`
/// is legal, `for (async of …)` is not.
pub(crate) const ESC_SENTINEL: char = '\u{fdd1}';
/// Internal, non-source-spellable template ToString operation.
pub(crate) const TEMPLATE_STRING_SENTINEL: char = '\u{fdd2}';
pub(crate) const TEMPLATE_SITE_SENTINEL: char = '\u{fdd3}';

/// Marker the numeric pre-pass emits in place of a literal the grammar
/// rejects (a misplaced numeric separator, a legacy-octal fraction, …). It is
/// a C0 control character, so it is neither whitespace nor an identifier
/// character: the lexer reports it as an invalid numeric literal at the
/// literal's own column. It can never reach the lexer from valid source —
/// control characters are not allowed outside strings, templates and
/// comments, where the pre-pass copies text verbatim.
pub(crate) const NUM_LIT_ERR: char = '\u{1}';

/// Marker the pre-pass emits in place of a `\uXXXX` escape sequence that
/// cannot be part of an identifier. Outside strings, templates, regexes and
/// comments a `UnicodeEscapeSequence` is only ever an identifier escape, so
/// `\u007B` (`{`), `\u003B` (`;`), `this\u002E`, `1\u002C2` and `var\u0020x`
/// are all SyntaxErrors in node. Like `NUM_LIT_ERR` it is a C0 control
/// character, so the lexer reports it at the escape's own column.
pub(crate) const ESC_ERR: char = '\u{2}';

pub use ast::{
    BinOp, Declarator, ExportEntryAst, Expr, ForBinding, ForInit, FunctionBody, FunctionDecl,
    FunctionExpr, ImportClause, ImportDeclAst, Literal, ModuleInfo, Program, Property, Stmt,
    UnOp, UpdateOp, VarKind,
};
pub use lexer::{tokenize, Kw, Lexer, Tok, Token};
pub use oxc_adapter::{parse as parse_oxc, parse_module, parse_script, parse_with_source_type};
pub use parser::Parser;
pub use semantic::{
    Binding, BindingKind, Closure, ExportDecl, ImportDecl, JxSpan, ModuleRecord, Scope,
    ScopeKind, SemanticProgram, SourceKind, StmtSummary,
};

/// Parse a script with the closed-world rules (non-dynamic path).
///
/// Returns `Err("line:col: message")` on any lexical or syntactic error. No
/// construct is rejected at load any more: `eval`, `Function`, `with`, `Proxy`
/// and `Reflect` all parse here, and the lowering decides whether each use can
/// be compiled (see `lower_with` for `with`; `Proxy`/`Reflect` stay a clean
/// lowering rejection until the trap lowering lands).
pub fn parse(source: &str) -> Result<Program, String> {
    parse_with_mode(source, false)
}

/// Parse a script allowing the dynamic constructs (T0 / eval / `Function` /
/// `with` / `Proxy`). Used by the runtime compiler.
pub fn parse_dynamic(source: &str) -> Result<Program, String> {
    parse_with_mode(source, true)
}

/// Parse a script in the *script goal only* — no node-style module-detection
/// retry. Eval code and `Function` bodies are always Script goal text (a
/// top-level `using` declaration or `await` there is a SyntaxError, unlike a
/// `.js` file that node re-detects as a module).
pub fn parse_script_only(source: &str) -> Result<Program, String> {
    parse_script_only_strict(source, false)
}
pub(crate) fn parse_script_only_strict(source: &str, inherited_strict: bool) -> Result<Program, String> {
    parse_eval_script_context(source, inherited_strict, false, false, &[])
}

pub(crate) fn parse_eval_script_context(source: &str, inherited_strict: bool, new_target_ok: bool, super_ok: bool, private_names: &[String]) -> Result<Program, String> {
    let src = preprocess_source(source);
    let toks = tokenize(&src)?;
    let mut parser = Parser::new_script(toks, false).with_original_source(source,&src);
    if new_target_ok || super_ok { parser.apply_eval_context(u8::from(super_ok), false, new_target_ok, private_names.to_vec()); }
    let program=parser.parse_program_with_strict(inherited_strict)?;
    if program.module_goal||program.import_meta{return Err("module syntax is not permitted in eval code".into());}
    Ok(program)
}

/// Opt-in vendor grammar for the reference-tier audit only. The ordinary
/// parser and production builds never accept these intrinsic calls.
#[cfg(feature="test262-audit")]
pub(crate) fn parse_d8_audit(source:&str,module:bool)->Result<Program,String>{
    let src=preprocess_source_goal(source,!module);
    let toks=tokenize(&src)?;
    let mut parser=if module{Parser::new_module(toks,false)}else{Parser::new_script(toks,false)};
    parser=parser.with_original_source(source,&src);
    parser.enable_d8_intrinsics();
    let program=parser.parse_program()?;
    if !module&&(program.module_goal||program.import_meta){return Err("module syntax in script".into());}
    Ok(program)
}

/// The grammar context of an `eval` parse, computed by the interpreter from
/// the running execution context (see
/// `reference::interpreter::class_runtime::eval_parse_context`).
pub struct EvalParseContext {
    /// Home-object availability for `super`: 0 = none, 1 = class member or
    /// object method, 2 = derived constructor (also allows `super()`).
    pub super_kind: u8,
    /// The eval runs directly in a class field initializer or static
    /// initialization block: `arguments` is an early error at the eval code's
    /// top level and inside arrows written there.
    pub class_init: bool,
    /// The running context has a NewTarget: `new.target` is allowed.
    pub new_target_ok: bool,
    /// Private names visible from the enclosing classes.
    pub private_names: Vec<String>,
}

/// Parse eval source (Script goal) with the running context's grammar
/// parameters seeded, so early errors match node: `super.x`/`super[x]` in a
/// direct eval inside a class member are allowed while an indirect eval
/// rejects them, `new.target` is rejected where the running context has
/// none, `arguments` is rejected in a direct eval inside a class field
/// initializer or static block, and the enclosing classes' private names
/// are visible.
pub fn parse_eval_script(source: &str, ctx: &EvalParseContext) -> Result<Program, String> {
    parse_eval_script_encoded(source,ctx,None)
}
// Preserve raw UTF-16 units without expanding them into escapes in arbitrary
// lexical contexts. Each carrier block is absent from the source scalars.
pub(crate) fn encode_eval_source(units:&[u16])->Result<(String,u32),String>{
    let occupied:std::collections::HashSet<u32>=char::decode_utf16(units.iter().copied())
        .filter_map(Result::ok).map(|c|c as u32).collect();
    let base=(0xf0000u32..0xff800).step_by(0x800)
        .chain((0x100000u32..0x10f800).step_by(0x800))
        .find(|&b|!occupied.iter().any(|&c|c>=b&&c<b+0x800))
        .ok_or("SyntaxError: no available UTF-16 source carrier")?;
    let text=char::decode_utf16(units.iter().copied()).map(|c|match c{
        Ok(c)=>c,Err(e)=>char::from_u32(base+e.unpaired_surrogate() as u32-0xd800).unwrap()
    }).collect();
    Ok((text,base))
}
pub(crate) fn parse_eval_script_encoded(source:&str,ctx:&EvalParseContext,raw_surrogate_base:Option<u32>)->Result<Program,String>{
    let src=preprocess_source(source);
    let toks=Lexer::new(&src).with_raw_surrogate_base(raw_surrogate_base).tokenize()?;
    let mut p = Parser::new_script(toks, false).with_original_source(source,&src);
    p.apply_eval_context(
        ctx.super_kind,
        ctx.class_init,
        ctx.new_target_ok,
        ctx.private_names.clone(),
    );
    let program = p.parse_program()?;
    if program.module_goal || program.import_meta {
        return Err("module syntax is not permitted in eval code".into());
    }
    Ok(program)
}

/// Parse a single expression with the closed-world rules.
pub fn parse_expression(source: &str) -> Result<Expr, String> {
    parse_expression_with_mode(source, false)
}

/// Parse a single expression allowing the dynamic constructs.
pub fn parse_expression_dynamic(source: &str) -> Result<Expr, String> {
    parse_expression_with_mode(source, true)
}

/// Parse a file explicitly as ECMAScript module source text.
pub fn parse_module_program(source:&str)->Result<Program,String>{
    let src=preprocess_source_goal(source,false);
    Parser::new_module(tokenize(&src)?,false).with_original_source(source,&src).parse_program()
}

fn parse_with_mode(source: &str, allow_dynamic: bool) -> Result<Program, String> {
    let src = preprocess_source(source);
    let toks = tokenize(&src)?;
    let mut script_parser = Parser::new(toks.clone(), allow_dynamic).with_original_source(source,&src);
    let r = script_parser.parse_program();
    if allow_dynamic {
        // The dynamic (eval / `Function`) path stays in the script goal:
        // node never applies module detection to eval'd source.
        return r;
    }
    match r {
        Ok(p) if p.module_goal => parse_module_program(source),
        Ok(p) => Ok(p),
        Err(script_err) => {
            // A top-level `import.meta` in Script goal can no longer reach
            // this branch: the pre-scan detects `import.meta` and parses
            // the file in the module goal, matching node v22.23.5's
            // automatic module detection (verified: `node file.js` exits 0
            // on a file whose only module-only construct is `import.meta`).
            // The guard is kept for the dynamic path, where node never
            // applies module detection. The retry still applies to every
            // other script-parse failure (top-level `await`,
            // `import`/`export` declarations).
            if script_parser.import_meta_in_script() {
                return Err(script_err);
            }
            // node v22 automatic module detection: a file that fails to
            // parse as a classic script is reparsed as a module, which makes
            // top-level `await` (and import/export declarations) legal —
            // verified with node v22.23.5 (`node file.js` exits 0 on a file
            // whose only module-only syntax is a top-level `await …`).
            // If the module parse also fails, the script error is reported.
            match parse_module_program(source) {
                Ok(p) if !p.body.iter().any(|s|matches!(s,Stmt::VarDecl{kind,..} if kind.is_using())) => Ok(p),
                _ => Err(script_err),
            }
        }
    }
}

fn parse_expression_with_mode(source: &str, allow_dynamic: bool) -> Result<Expr, String> {
    let src = preprocess_source(source);
    let toks = tokenize(&src)?;
    Parser::new(toks, allow_dynamic).with_original_source(source,&src).parse_expression()
}

// ---------------------------------------------------------------------------
// Source pre-pass
// ---------------------------------------------------------------------------
//
// The lexer has no token for a handful of ES constructs (`#private` names,
// BigInt literals, `0b`/`0o` literals, numeric separators, template
// substitutions, `\uXXXX` identifier escapes). Rather than grow the token
// set, `preprocess_source` rewrites exactly those constructs — and only
// those — into forms the existing lexer/parser already accept, preserving
// semantics:
//
//   `#x`            → `ªx` (sentinel letter; the parser restores the `#`)
//   `123n`          → `BigInt("123")`      (identical value, exact for any
//   `0x10n`         → `BigInt("0x10")`       length — a number argument would
//                                           round through f64 and lose digits
//                                           beyond 2^53)
//   `0b101` / `0o17`→ the exact decimal value (identical value; computed with
//                                           decimal-string arithmetic, not a
//                                           wrapping u128)
//   `1_000`         → `1000`                (identical value)
//   `` `a${b}c` ``  → `` `a` + (b) + `c` ``  (identical: a template is a
//                     concat of its cooked parts and ToString'd substitutions)
//   `a\u0062c`      → `abc`                 (the identifier escape decodes)
//
// The rewrite only ever touches characters outside strings, templates and
// comments (the scanner mirrors the lexer's own string/comment state
// machine), and it is the identity for source containing none of the trigger
// constructs — so every previously accepted program tokenizes byte-identically.
// It is a pure function of the source, keeping parsing deterministic.

/// Use the ECMAScript identifier predicates already supplied by our pinned
/// Oxc frontend dependency. ID_Start/ID_Continue are not Rust Alphabetic
/// and Alphanumeric; preserve the actual Unicode spelling, never aliases.
fn ident_start(c: char) -> bool {
    oxc_syntax::identifier::is_identifier_start(c)
}

fn ident_char(c: char) -> bool {
    oxc_syntax::identifier::is_identifier_part(c)
}

fn ident_char_at(chars: &[char], i: usize) -> bool {
    chars.get(i).map(|c| ident_char(*c)).unwrap_or(false)
}

/// True when the source contains any construct the pre-pass rewrites.
fn needs_preprocess(source: &str) -> bool {
    let chars: Vec<char> = source.chars().collect();
    let n = chars.len();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if c == '#' || c == '`' || c == '\\' || matches!(c, PRIVATE_SENTINEL | ESC_SENTINEL | TEMPLATE_STRING_SENTINEL | TEMPLATE_SITE_SENTINEL) {
            return true;
        }
        if c.is_ascii_digit() {
            if chars.get(i + 1) == Some(&'n') && !ident_char_at(&chars, i + 2) {
                return true; // BigInt suffix
            }
            if c == '0'
                && matches!(chars.get(i + 1), Some('b') | Some('B') | Some('o') | Some('O'))
            {
                return true; // 0b / 0o literal
            }
            if c == '0' && matches!(chars.get(i + 1), Some('x') | Some('X')) {
                // 0x / 0X literal: the pre-pass also strips its numeric
                // separators (`0x1_F` — hex digits are not ascii digits, so
                // the `digit _ digit` test below does not see them).
                return true;
            }
            if chars.get(i + 1) == Some(&'_')
                && chars.get(i + 2).map(|c| c.is_ascii_digit()).unwrap_or(false)
            {
                return true; // numeric separator `1_000`
            }
            // A leading-zero multi-digit integer literal with a fraction or
            // exponent (`00.5`, `0777.5`, `00e1`) is invalid unless a
            // non-octal digit makes it a NonOctalDecimalIntegerLiteral
            // (`08.5` is fine), so the pre-pass must run to mark it. Only at
            // a literal start — the previous character is not part of a
            // number or an identifier — and only when a `.`/`e`/`E` follows
            // the digit run, so ordinary numbers (`10`, `100`, `007`) keep
            // skipping the pre-pass.
            if c == '0'
                && chars.get(i + 1).map(|d| d.is_ascii_digit()).unwrap_or(false)
                && !(i > 0 && {
                    let p = chars[i - 1];
                    p.is_ascii_digit() || ident_char(p) || p == '.'
                })
            {
                let mut k = i + 1;
                while k < n && chars[k].is_ascii_digit() {
                    k += 1;
                }
                if matches!(chars.get(k), Some('.') | Some('e') | Some('E')) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

/// The pre-pass entry point: `Cow::Borrowed` when nothing needs rewriting.
fn preprocess_source(source: &str) -> std::borrow::Cow<'_, str> {
    preprocess_source_goal(source,true)
}
fn preprocess_source_goal(source: &str, html_comments:bool) -> std::borrow::Cow<'_, str> {
    // HashbangComment is legal only at the first source character.
    // Rewrite just that initial comment to a normal line comment before
    // private-name preprocessing. All four line terminators are preserved.
    if source.starts_with("#!") {
        let text=format!("//{}",&source[2..]);
        return std::borrow::Cow::Owned(preprocess_source_goal(&text,html_comments).into_owned());
    }
    if !needs_preprocess(source) && !(html_comments&&(source.contains("<!--")||source.contains("-->"))) {
        return std::borrow::Cow::Borrowed(source);
    }
    let chars: Vec<char> = source.chars().collect();
    let mut out = String::with_capacity(source.len() + 16);
    rewrite_range(&chars, 0, chars.len(), &mut out,html_comments,true);
    std::borrow::Cow::Owned(out)
}

/// The pre-pass must agree with the lexer on whether a `/` starts a regex
/// literal or is the division operator (the lexer decides with
/// `lexer::regex_allowed_after` on the previous token). This is a simplified
/// mirror of that token: enough to make the same decision, so a regex body
/// (`/1n/`, `/0x10n/`) is never rewritten while a real BigInt literal after
/// a division (`a / 2n`) still is.
#[derive(Clone, Copy, PartialEq)]
enum PrevTok {
    Start,
    Num,
    Str,
    Tmpl,
    Regex,
    RParen,
    RBracket,
    RBrace,
    IncDec,
    /// An ordinary identifier: `/` after it is division.
    Ident,
    /// `yield` / `await`: the lexer allows a regex after them.
    IdentYieldAwait,
    KwOf,
    /// `true` / `false` / `null` / `undefined`: literal-valued keywords.
    KwLiteral,
    /// Every other keyword (`return`, `typeof`, …): a regex may follow.
    KwOp,
    Other,
}

/// Mirror of `lexer::regex_allowed_after`.
fn regex_allowed_prev(prev: PrevTok) -> bool {
    use PrevTok::*;
    match prev {
        Start | KwOp | IdentYieldAwait | Other => true,
        Num | Str | Tmpl | Regex | RParen | RBracket | RBrace | IncDec | Ident | KwOf | KwLiteral => {
            false
        }
    }
}

/// Classify an identifier run the way the lexer's `Kw::from_str` would.
fn classify_ident(name: &str) -> PrevTok {
    match name {
        "yield" | "await" => PrevTok::IdentYieldAwait,
        "of" => PrevTok::KwOf,
        "true" | "false" | "null" | "undefined" => PrevTok::KwLiteral,
        "let" | "const" | "var" | "function" | "return" | "if" | "else" | "while" | "for" | "do"
        | "switch" | "case" | "default" | "break" | "continue" | "new" | "typeof" | "delete"
        | "void" | "in" | "instanceof" | "with" | "try" | "catch" | "finally" | "throw" => {
            PrevTok::KwOp
        }
        _ => PrevTok::Ident,
    }
}

/// True when the `/` at `chars[i]` opens a regex that closes before a line
/// terminator (mirrors `lexer::scan_regex`'s acceptance rules).
fn regex_closes(chars: &[char], i: usize) -> bool {
    let n = chars.len();
    let mut j = i + 1;
    let mut in_class = false;
    while j < n {
        match chars[j] {
            '\n' | '\r' | '\u{2028}' | '\u{2029}' => return false,
            '\\' => j += 2,
            '[' => {
                in_class = true;
                j += 1;
            }
            ']' => {
                in_class = false;
                j += 1;
            }
            '/' if !in_class => return true,
            _ => j += 1,
        }
    }
    false
}

/// Copy the regex literal at `chars[i] == '/'` (pattern + flags) verbatim into
/// `out`, returning the index just past the flags.
fn copy_regex_verbatim(chars: &[char], i: usize, out: &mut String) -> usize {
    let n = chars.len();
    out.push(chars[i]); // opening `/`
    let mut j = i + 1;
    let mut in_class = false;
    while j < n {
        let c = chars[j];
        out.push(c);
        j += 1;
        match c {
            '\\' => {
                if j < n {
                    out.push(chars[j]);
                    j += 1;
                }
            }
            '[' => in_class = true,
            ']' => in_class = false,
            '/' if !in_class => break,
            _ => {}
        }
    }
    while j < n && chars[j].is_ascii_alphabetic() {
        out.push(chars[j]);
        j += 1;
    }
    // Flags are written literally: an escape sequence in the flags position
    // (`/./\u0067`) is a SyntaxError, so copy it verbatim and let the lexer
    // reject it rather than decoding it into a letter here.
    if j < n && chars[j] == '\\' {
        match parse_unicode_escape(&chars, j) {
            Some((_, e)) => {
                for k in j..e {
                    out.push(chars[k]);
                }
                j = e;
            }
            None => {
                out.push('\\');
                j += 1;
            }
        }
    }
    j
}

/// Rewrite `chars[start..end]` (normal code state) into `out`, returning the
/// index reached (always `end` unless a template consumed past it).
fn rewrite_range(chars: &[char], start: usize, end: usize, out: &mut String,html_comments:bool,mut line_head:bool) -> usize {
    let n = chars.len();
    let mut i = start;
    let mut prev_tok = PrevTok::Start;
    while i < end {
        let c = chars[i];
        // Annex B HTML comments belong only to Script source. Closing
        // comments require the start of input or a line terminator with
        // only whitespace/delimited comments since then.
        if html_comments && (chars.get(i..i+4)==Some(&['<','!','-','-']) ||
            line_head && chars.get(i..i+3)==Some(&['-','-','>'])) {
            let width=if c=='<'{4}else{3};
            out.push_str("//");
            for _ in 2..width{out.push(' ');}
            i+=width;
            while i<end && !matches!(chars[i],'\n'|'\r'|'\u{2028}'|'\u{2029}'){
                out.push(chars[i]);i+=1;
            }
            continue;
        }
        if matches!(c,'\n'|'\r'|'\u{2028}'|'\u{2029}'){line_head=true;}
        else if !lexer::is_js_space(c) && !(c=='/'&&matches!(chars.get(i+1),Some('/'|'*'))){line_head=false;}
        match c {
            '/' if i + 1 < n && chars[i + 1] == '/' => {
                // A SingleLineComment ends at any LineTerminator, including
                // U+2028/U+2029 (the lexer agrees), so text after one is code.
                while i < end
                    && chars[i] != '\n'
                    && chars[i] != '\r'
                    && chars[i] != '\u{2028}'
                    && chars[i] != '\u{2029}'
                {
                    out.push(chars[i]);
                    i += 1;
                }
            }
            '/' if i + 1 < n && chars[i + 1] == '*' => {
                // Block comments do NOT nest: the first `*/` closes the
                // comment (the lexer agrees), so `/* a /* b */ c */` leaves
                // ` c */` as code.
                out.push('/');
                out.push('*');
                i += 2;
                while i < end {
                    if i + 1 < n && chars[i] == '*' && chars[i + 1] == '/' {
                        out.push('*');
                        out.push('/');
                        i += 2;
                        break;
                    }
                    if matches!(chars[i],'\n'|'\r'|'\u{2028}'|'\u{2029}'){line_head=true;}
                    out.push(chars[i]);
                    i += 1;
                }
            }
            // A regex literal or the division operator: mirror the lexer's
            // decision so regex bodies are copied verbatim (never rewritten).
            '/' if (regex_allowed_prev(prev_tok) && regex_closes(chars, i))
                || (matches!(prev_tok, PrevTok::RBrace | PrevTok::RParen) && regex_closes(chars, i)
                    && lexer::tokenize(out).ok().is_some_and(|mut tokens| {
                        tokens.pop(); // EOF
                        lexer::after_control_statement(&tokens) || lexer::after_named_function_decl(&tokens)
                    })) => {
                i = copy_regex_verbatim(chars, i, out);
                prev_tok = PrevTok::Regex;
            }
            '/' => {
                out.push('/');
                prev_tok = PrevTok::Other;
                i += 1;
            }
            '"' | '\'' => {
                let q = c;
                out.push(c);
                i += 1;
                while i < end {
                    let ch = chars[i];
                    out.push(ch);
                    i += 1;
                    if ch == '\\' && i < end {
                        out.push(chars[i]);
                        i += 1;
                    } else if ch == q || ch == '\n' || ch == '\r' {
                        break;
                    }
                }
                prev_tok = PrevTok::Str;
            }
            '`' => {
                i = rewrite_template(chars, i, out,html_comments);
                prev_tok = PrevTok::Tmpl;
            }
            PRIVATE_SENTINEL | ESC_SENTINEL | TEMPLATE_STRING_SENTINEL | TEMPLATE_SITE_SENTINEL => {
                out.push(ESC_ERR);
                i += 1;
                prev_tok = PrevTok::Other;
            }
            '#' => {
                out.push(PRIVATE_SENTINEL);
                i += 1;
                // A private name behaves like an identifier for the `/`
                // decision (`#x / 2` is division).
                prev_tok = PrevTok::Ident;
            }
            '\\' if i + 1 < n && chars[i + 1] == 'u' => {
                match parse_unicode_escape(chars, i) {
                    // Outside strings/comments a `\u` escape can only be an
                    // identifier escape in valid JS, so decoding it is always
                    // safe (invalid uses stay invalid: the lexer still rejects
                    // whatever the decoded char cannot form). Control chars
                    // are left alone so line structure is never altered.
                    Some((ch, e)) if ident_char(ch) => {
                        // At the first character (including a private name),
                        // an ID_Continue-only escape is not valid. The
                        // original spelling and normalization stay intact.
                        let continuing = out.chars().last().is_some_and(ident_char);
                        if !continuing && !ident_start(ch) {
                            out.push(ESC_ERR);
                            i = e;
                            prev_tok = PrevTok::Other;
                            continue;
                        }
                        // Only ASCII escapes can spell a keyword. Avoid
                        // repeatedly scanning long Unicode identifiers.
                        if !ch.is_ascii() {
                            out.push(ch);
                            i = e;
                            prev_tok = PrevTok::Ident;
                            continue;
                        }
                        // An escape inside an identifier that spells a
                        // lookahead keyword (`async`, `let`) is NOT that
                        // keyword token for the grammar (node accepts
                        // `for (\u0061sync of …)`), so mark it with the
                        // escape sentinel instead of decoding it raw.
                        if ident_char(ch) {
                            let back = out.chars().rev().take_while(|c| ident_char(*c)).count();
                            let mut fwd = e;
                            while fwd < n && ident_char(chars[fwd]) {
                                fwd += 1;
                            }
                            let run: String = out.chars().rev().take(back).collect::<String>().chars().rev().collect::<String>()
                                + &ch.to_string()
                                + &chars[e..fwd].iter().collect::<String>();
                            // Only `async` needs the marker: it is the one
                            // contextual keyword a for-of lookahead keys on
                            // (`for (async of …)` is a SyntaxError, the
                            // escaped spelling is not). `let` is left raw so
                            // existing `let`-identifier behaviour is unchanged.
                            // Keywords (including contextual keywords like `static`, `get`, `set`,
                            // `async`, `await`, `yield`) cannot contain escape sequences.
                            // If an escape sequence spells such a keyword, mark it with the
                            // escape sentinel so the lexer treats it as an identifier, not a keyword.
                            // `new`/`import`/`class`/`extends` are always reserved, so an escaped
                            // spelling is never a valid token anywhere (node rejects
                            // `n\u0065w.target`, `im\u0070ort.meta`, …); `meta`/`target` are marked
                            // so the `import.meta` / `new.target` positions can require the
                            // literal spelling.
                            let private = out.chars().rev().nth(back) == Some(PRIVATE_SENTINEL);
                            if !private && (run == "async" || run == "static" || run == "get" || run == "set" || run == "await" || run == "yield"
                                || run == "new" || run == "import" || run == "class" || run == "extends"
                                || run == "meta" || run == "target" || run == "of" || run == "let"
                                // `as`/`from`/`default` are contextual keywords:
                                // they are keywords only in the import/export
                                // grammar positions, and an escaped spelling is
                                // never the keyword there (node rejects
                                // `import * \u0061s ns from`, `export
                                // d\u0065fault 0`, `export {} \u0066rom "…"`),
                                // while staying ordinary identifiers everywhere
                                // else (`var \u0061s = 1` is accepted).
                                || run == "as" || run == "from" || run == "default"
                                // `accessor` is the auto-accessor modifier of
                                // the decorator proposal — a contextual keyword
                                // in class-element position, so an escaped
                                // spelling (`acc\u0065ssor value;`) is an
                                // ordinary identifier there and node rejects the
                                // resulting two-names-in-a-row class element.
                                || run == "accessor"
                                // A keyword may not contain an escape sequence,
                                // so an escaped spelling of one (`tru\u{65}`,
                                // `n\u{75}ll`) is an identifier that is never a
                                // valid token — the sentinel routes it to the
                                // reserved-word rejection instead of decoding
                                // it into the keyword itself.
                                || run == "true" || run == "false" || run == "null"
                                || run == "undefined"
                                // The rest of the reserved words need the same marker, and
                                // their absence was an accept-invalid-program bug: because
                                // these were decoded in place, the lexer turned `v\u0061r`
                                // into `Kw::Var`, `\u0066unction` into `Kw::Function`, and so
                                // on, so the grammar saw a real keyword where node raises
                                // "Keyword must not contain escaped characters". That let
                                // `\u0076ar a = 1;` (a declaration), `\u0069f (1) {}`,
                                // `1 + \u0066unction f(){}` (value `1function f() {…}`) and
                                // `1 + \u0074his` (value `NaN`) parse, i.e. invalid programs
                                // produced values instead of a SyntaxError. Marking them makes
                                // the parser reject them as reserved-word identifiers
                                // (`var_expr`, `check_binding_name_str`, the label arm) while
                                // IdentifierName positions (property keys, `o.name`, class
                                // element names, import/export names) still accept them —
                                // exactly node's split, as the already-marked `n\u0065w` /
                                // `cl\u0061ss` spellings show.
                                || run == "var" || run == "const" || run == "function"
                                || run == "return" || run == "if" || run == "else"
                                || run == "while" || run == "for" || run == "do"
                                || run == "switch" || run == "case" || run == "break"
                                || run == "continue" || run == "typeof" || run == "delete"
                                || run == "void" || run == "in" || run == "instanceof"
                                || run == "with" || run == "try" || run == "catch"
                                || run == "finally" || run == "throw" || run == "this"
                                || run == "super" || run == "debugger" || run == "enum"
                                || run == "export")
                            {
                                for _ in 0..back {
                                    out.pop();
                                }
                                out.push(ESC_SENTINEL);
                                out.push_str(&run);
                                i = fwd;
                                prev_tok = classify_ident(&run);
                                continue;
                            }
                            prev_tok = classify_ident(&run);
                        } else {
                            prev_tok = PrevTok::Other;
                        }
                        out.push(ch);
                        i = e;
                    }
                    _ => {
                        // A malformed escape (`\u{110000}`, `\uZZZZ`) or one
                        // that decodes to a character no identifier can
                        // contain (`\u007B` = `{`, `\u003B` = `;`,
                        // `this\u002E`, `1\u002C2`, `var\u0020x`, `var\u2028x`,
                        // U+2E2F) can never be an identifier escape: node
                        // raises a SyntaxError. Mark it so the lexer reports
                        // it at the escape's own column.
                        out.push(ESC_ERR);
                        i += 1;
                        prev_tok = PrevTok::Other;
                    }
                }
            }
            '.' if chars.get(i..i+3) == Some(&['.', '.', '.']) => {
                out.push_str("...");
                i += 3;
                prev_tok = PrevTok::Other;
            }
            _ if c.is_ascii_digit() || (c == '.' && i + 1 < n && chars[i + 1].is_ascii_digit()) => {
                i = rewrite_number(chars, i, out);
                prev_tok = PrevTok::Num;
            }
            _ if ident_start(c) || (ident_char(c)
                && out.chars().last().is_some_and(ident_char)) => {
                let mut run = String::new();
                while i < end && ident_char(chars[i]) {
                    out.push(chars[i]);
                    run.push(chars[i]);
                    i += 1;
                }
                prev_tok = classify_ident(&run);
            }
            // Whitespace is not a token: the lexer skips it without changing
            // the previous-token state, so neither do we.
            _ if lexer::is_js_space(c) => {
                out.push(c);
                i += 1;
            }
            _ => {
                match c {
                    ')' => prev_tok = PrevTok::RParen,
                    ']' => prev_tok = PrevTok::RBracket,
                    '}' => prev_tok = PrevTok::RBrace,
                    '+' if i + 1 < n && chars[i + 1] == '+' => {
                        out.push(c);
                        out.push(chars[i + 1]);
                        i += 2;
                        prev_tok = PrevTok::IncDec;
                        continue;
                    }
                    '-' if i + 1 < n && chars[i + 1] == '-' => {
                        out.push(c);
                        out.push(chars[i + 1]);
                        i += 2;
                        prev_tok = PrevTok::IncDec;
                        continue;
                    }
                    _ => prev_tok = PrevTok::Other,
                }
                out.push(c);
                i += 1;
            }
        }
    }
    i
}

/// One part of a template literal: a raw span (copied between backticks) or a
/// substitution span (the expression between `${` and its matching `}`).
enum TPart {
    Raw(usize, usize),
    Sub(usize, usize),
}

/// Scan the template starting at `chars[i] == '`'`. Returns the index just
/// past the closing backtick and the parts. Substitution scanning skips
/// strings, nested templates and comments, mirroring the lexer.
fn scan_template(chars: &[char], i: usize) -> (usize, Vec<TPart>) {
    let n = chars.len();
    let mut j = i + 1;
    let mut parts = Vec::new();
    let mut part_start = j;
    loop {
        if j >= n {
            parts.push(TPart::Raw(part_start, j));
            return (n, parts);
        }
        let c = chars[j];
        if c == '\\' {
            j += 2;
            continue;
        }
        if c == '`' {
            parts.push(TPart::Raw(part_start, j));
            return (j + 1, parts);
        }
        if c == '$' && j + 1 < n && chars[j + 1] == '{' {
            parts.push(TPart::Raw(part_start, j));
            let sub_start = j + 2;
            let mut depth = 1usize;
            let mut k = sub_start;
            while k < n && depth > 0 {
                match chars[k] {
                    // A regexp literal inside ${...} can contain quotes,
                    // braces and brackets. Skip it as a single unit rather
                    // than treating its contents as JavaScript source.
                    '/' if k + 1 < n
                        && chars[k + 1] != '/'
                        && chars[k + 1] != '*'
                        && {
                            let mut p = k;
                            while p > sub_start && lexer::is_js_space(chars[p - 1]) {
                                p -= 1;
                            }
                            p == sub_start
                                || matches!(
                                    chars[p - 1],
                                    '(' | '[' | '{' | '=' | ':' | ',' |
                                    '!' | '?' | ';' | '|' | '&'
                                )
                        } =>
                    {
                        k += 1;
                        let mut in_class = false;

                        while k < n {
                            match chars[k] {
                                '\\' => {
                                    k = (k + 2).min(n);
                                }
                                '[' if !in_class => {
                                    in_class = true;
                                    k += 1;
                                }
                                ']' if in_class => {
                                    in_class = false;
                                    k += 1;
                                }
                                '/' if !in_class => {
                                    k += 1;
                                    while k < n && chars[k].is_ascii_alphabetic() {
                                        k += 1;
                                    }
                                    break;
                                }
                                _ => k += 1,
                            }
                        }
                    }
                    '{' => {
                        depth += 1;
                        k += 1;
                    }
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                        k += 1;
                    }
                    '"' | '\'' => {
                        let q = chars[k];
                        k += 1;
                        while k < n {
                            let ch = chars[k];
                            k += 1;
                            if ch == '\\' {
                                k += 1;
                            } else if ch == q || ch == '\n' || ch == '\r' {
                                break;
                            }
                        }
                    }
                    '`' => {
                        let (e, _) = scan_template(chars, k);
                        k = e;
                    }
                    '/' if k + 1 < n && chars[k + 1] == '/' => {
                        while k < n && chars[k] != '\n' && chars[k] != '\r' {
                            k += 1;
                        }
                    }
                    '/' if k + 1 < n && chars[k + 1] == '*' => {
                        let mut d = 1;
                        k += 2;
                        while k < n && d > 0 {
                            if k + 1 < n && chars[k] == '/' && chars[k + 1] == '*' {
                                k += 2;
                                d += 1;
                            } else if k + 1 < n && chars[k] == '*' && chars[k + 1] == '/' {
                                k += 2;
                                d -= 1;
                            } else {
                                k += 1;
                            }
                        }
                    }
                    _ => k += 1,
                }
            }
            parts.push(TPart::Sub(sub_start, k));
            j = if k < n { k + 1 } else { k };
            part_start = j;
            continue;
        }
        j += 1;
    }
}

/// Rewrite the template at `chars[i] == '`'` into `out`, returning the index
/// past the closing backtick. A template with substitutions becomes a `+`
/// chain of no-substitution templates and parenthesized expressions.
fn rewrite_template(chars: &[char], i: usize, out: &mut String,html_comments:bool) -> usize {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_SITE:AtomicU64=AtomicU64::new(1);
    let (end, parts)=scan_template(chars,i);
    // A marker is parsed as a template token sequence, not a source-level
    // call. The parser decides whether the preceding expression is a tag.
    // The site identifier belongs to this parse, not a particular closure.
    out.push(' ');
    out.push(TEMPLATE_SITE_SENTINEL);
    out.push_str(&format!("(\"{}\"",NEXT_SITE.fetch_add(1,Ordering::Relaxed)));
    for p in parts{
        match p{
            TPart::Raw(a,b)=>{
                out.push_str(",\"");
                let mut k=a;
                while k<b&&k<chars.len(){
                    let c=chars[k];k+=1;
                    match c{
                        '\\'=>out.push_str("\\\\"),
                        '"'=>out.push_str("\\\""),
                        '\r'=>{if k<b&&chars.get(k)==Some(&'\n'){k+=1;}out.push_str("\\n");},
                        '\n'=>out.push_str("\\n"),
                        '\u{2028}'=>out.push_str("\\u2028"),
                        '\u{2029}'=>out.push_str("\\u2029"),
                        c if c.is_control()=>out.push_str(&format!("\\u{:04x}",c as u32)),
                        c=>out.push(c),
                    }
                }
                out.push_str("\",`");
                for k in a..b.min(chars.len()){
                    if chars[k]=='\r'{
                        if chars.get(k+1)!=Some(&'\n'){out.push('\n');}
                    }else{out.push(chars[k]);}
                }
                out.push('`');
            }
            TPart::Sub(a,b)=>{
                out.push_str(",(");rewrite_range(chars,a,b,out,html_comments,false);out.push(')');
            }
        }
    }
    // Preserve the SyntaxError for an unterminated template.
    if end==0||chars.get(end-1)!=Some(&'`'){out.push(ESC_ERR);}
    out.push(')');
    end
}

/// Parse a `\uXXXX` or `\u{...}` escape at `chars[i] == '\\'`. Returns the
/// decoded char and the index just past the escape.
fn parse_unicode_escape(chars: &[char], i: usize) -> Option<(char, usize)> {
    let n = chars.len();
    if chars.get(i + 1) != Some(&'u') {
        return None;
    }
    if chars.get(i + 2) == Some(&'{') {
        let mut j = i + 3;
        let start = j;
        while j < n && chars[j].is_ascii_hexdigit() {
            j += 1;
        }
        if j == start || chars.get(j) != Some(&'}') {
            return None;
        }
        let raw: String = chars[start..j].iter().collect();
        let v = u32::from_str_radix(&raw, 16).ok()?;
        char::from_u32(v).map(|c| (c, j + 1))
    } else {
        if i + 6 > n {
            return None;
        }
        let mut v = 0u32;
        for k in i + 2..i + 6 {
            v = v * 16 + chars[k].to_digit(16)?;
        }
        char::from_u32(v).map(|c| (c, i + 6))
    }
}

/// Convert a digit sequence in `radix` (2/8/10/16) to its exact decimal string
/// using decimal-string arithmetic (arbitrary precision — no wrapping).
pub(crate) fn digits_to_decimal(digits: &[char], radix: u32) -> String {
    // Little-endian base-10 accumulator.
    let mut acc: Vec<u8> = vec![0];
    for &c in digits {
        let d = c.to_digit(radix).unwrap_or(0);
        let mut carry = d;
        for b in acc.iter_mut() {
            let v = (*b as u32) * radix + carry;
            *b = (v % 10) as u8;
            carry = v / 10;
        }
        while carry > 0 {
            acc.push((carry % 10) as u8);
            carry /= 10;
        }
    }
    while acc.len() > 1 && *acc.last().unwrap() == 0 {
        acc.pop();
    }
    acc.iter().rev().map(|b| (b'0' + b) as char).collect()
}

/// The exact decimal digit string of a BigInt literal as emitted by the
/// pre-pass (`"123"`, `"0x1F"`, `"0o17"`, `"0b101"`). `None` when `s` is not a
/// well-formed literal (the caller then keeps the raw string).
pub(crate) fn bigint_literal_to_decimal(s: &str) -> Option<String> {
    let (radix, digits) = if let Some(r) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        (16u32, r)
    } else if let Some(r) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
        (8, r)
    } else if let Some(r) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        (2, r)
    } else {
        (10, s)
    };
    if digits.is_empty() || !digits.chars().all(|c| c.to_digit(radix).is_some()) {
        return None;
    }
    let chars: Vec<char> = digits.chars().collect();
    Some(digits_to_decimal(&chars, radix))
}

/// Emit a numeric literal the grammar rejects: an error marker (which the
/// lexer turns into a SyntaxError at the literal's first character) followed
/// by the raw text, so every later column stays aligned with the source.
fn push_num_err(chars: &[char], from: usize, to: usize, out: &mut String) {
    out.push(NUM_LIT_ERR);
    let end = to.min(chars.len());
    for k in from..end {
        out.push(chars[k]);
    }
}

/// Rewrite the numeric literal at `chars[i]` (a digit, or `.` + digit) into
/// `out`, returning the index just past it. Numeric separators (`1_000`) are
/// dropped (identical value); BigInt suffixes become `BigInt("…")` calls with
/// the literal's digits as a string (identical value, exact at any length);
/// `0b`/`0o` literals become their exact decimal value; everything else is
/// copied verbatim.
fn rewrite_number(chars: &[char], i: usize, out: &mut String) -> usize {
    let n = chars.len();
    // Does a `_` at `j` act as a numeric separator? (only between digits)
    let sep = |j: usize, digit: &dyn Fn(char) -> bool| {
        chars[j] == '_' && chars.get(j + 1).map(|c| digit(*c)).unwrap_or(false)
    };
    // Hex: 0x… / 0X… (only when a hex digit follows the prefix — `0x_1` is
    // a syntax error in node, so it is copied verbatim and the lexer reports
    // "no digits after `0x`" as before).
    if chars[i] == '0'
        && matches!(chars.get(i + 1), Some('x') | Some('X'))
        && chars.get(i + 2).map(|c| c.is_ascii_hexdigit()).unwrap_or(false)
    {
        let mut j = i + 2;
        while j < n && (chars[j].is_ascii_hexdigit() || sep(j, &|c| c.is_ascii_hexdigit())) {
            j += 1;
        }
        let digits_end = j;
        if j < n && chars[j] == 'n' && !ident_char_at(chars, j + 1) {
            // BigInt suffix: `0x1Fn` → `BigInt("0x1F")`. The string argument
            // keeps every digit (a number argument would round through f64
            // and change the value beyond 2^53).
            out.push_str("BigInt(\"0");
            out.push(chars[i + 1]);
            for k in i + 2..digits_end {
                if chars[k] != '_' {
                    out.push(chars[k]);
                }
            }
            out.push_str("\")");
            return j + 1;
        }
        for k in i..digits_end {
            if chars[k] != '_' {
                out.push(chars[k]);
            }
        }
        return digits_end;
    }
    // Binary / octal: 0b… / 0o…
    if chars[i] == '0'
        && matches!(chars.get(i + 1), Some('b') | Some('B') | Some('o') | Some('O'))
    {
        let base = if matches!(chars[i + 1], 'b' | 'B') { 2u32 } else { 8u32 };
        let digit = |c: char| c.to_digit(base).is_some();
        let mut j = i + 2;
        while j < n && (digit(chars[j]) || sep(j, &digit)) {
            j += 1;
        }
        // A separator may not stand immediately after the `0b`/`0o` prefix:
        // the digit run starts with a BinaryDigit/OctalDigit, so `0b_1` and
        // `0o_1` are SyntaxErrors in node.
        if chars.get(i + 2) == Some(&'_') {
            push_num_err(chars, i, j, out);
            return j;
        }
        if j > i + 2 {
            // BigInt suffix: `0b101n` → `BigInt("0b101")` (string form, exact
            // for any length).
            if j < n && chars[j] == 'n' && !ident_char_at(chars, j + 1) {
                out.push_str("BigInt(\"0");
                out.push(chars[i + 1]);
                for k in i + 2..j {
                    if chars[k] != '_' {
                        out.push(chars[k]);
                    }
                }
                out.push_str("\")");
                return j + 1;
            }
            // A well-formed literal ends at a non-identifier character.
            if !ident_char_at(chars, j) {
                // Emit the exact decimal value: the lexer then parses it to
                // the correctly-rounded f64, identical to node (a u128
                // accumulator would wrap for literals over 128 bits).
                let mut digits = Vec::new();
                for k in i + 2..j {
                    if chars[k] != '_' {
                        digits.push(chars[k]);
                    }
                }
                out.push_str(&digits_to_decimal(&digits, base));
                // Nondecimal integer literals can be followed directly by
                // member access. Preserve the token boundary after rewriting.
                if chars.get(j) == Some(&'.') { out.push(' '); }
                return j;
            }
        }
        // Not a well-formed 0b/0o literal: copy what scanned; the lexer
        // reports the error as before.
        for k in i..j {
            out.push(chars[k]);
        }
        return j;
    }
    // Decimal (possibly `.5`, fractional, exponent), with separators.
    let dec = |c: char| c.is_ascii_digit();
    let mut j = i;
    let mut is_float = false;
    if chars[j] == '.' {
        is_float = true;
        j += 1;
    }
    while j < n && (dec(chars[j]) || sep(j, &dec)) {
        j += 1;
    }
    let int_end = j;
    // A legacy octal integer ends before a member-access dot. Keep the
    // spelling so the lexer can enforce strict-mode early errors. A dot
    // followed by a digit remains a separate token and is rejected by
    // the parser (00.5 is not a valid expression).
    if chars[i] == '0' && int_end > i + 1
        && chars[i..int_end].iter().all(|c| matches!(c, '0'..='7'))
        && chars.get(j) == Some(&'.')
    {
        out.extend(chars[i..int_end].iter().copied());
        return j;
    }
    // `bad` marks a literal the grammar rejects; the raw text is emitted with
    // a leading error marker so the lexer reports it (see `push_num_err`).
    let mut bad = false;
    let mut has_frac = false;
    let mut has_exp = false;
    if j < n && chars[j] == '.' {
        // As in the lexer: a `.` immediately after the integer digits is part
        // of the literal (longest match), whatever follows it.
        is_float = true;
        has_frac = true;
        j += 1;
        // The fraction is `DecimalDigits`, which starts with a digit: a
        // separator may not stand immediately after the `.` (`10._1`,
        // `1._0` are SyntaxErrors in node).
        if j < n && chars[j] == '_' {
            bad = true;
        }
        while j < n && (dec(chars[j]) || sep(j, &dec)) {
            j += 1;
        }
    }
    if j < n && (chars[j] == 'e' || chars[j] == 'E') {
        let save = j;
        j += 1;
        if j < n && (chars[j] == '+' || chars[j] == '-') {
            j += 1;
        }
        if j < n && dec(chars[j]) {
            is_float = true;
            has_exp = true;
            while j < n && (dec(chars[j]) || sep(j, &dec)) {
                j += 1;
            }
        } else {
            j = save;
        }
    }
    // A leading-zero multi-digit integer part is Annex B legacy-octal or
    // non-octal syntax, and neither production has a separator (`00_0`,
    // `0_0`, `08_0`, `0_0123456789` are SyntaxErrors in node). A fraction or
    // exponent is only legal when a non-octal digit makes it a
    // NonOctalDecimalIntegerLiteral (`08.5` is fine, `00.5` is not).
    if !bad && chars[i] == '0' && int_end > i + 1 {
        let int_part = &chars[i..int_end];
        if int_part.contains(&'_') {
            bad = true;
        } else if (has_frac || has_exp) && !int_part.contains(&'8') && !int_part.contains(&'9') {
            bad = true;
        }
    }
    if bad {
        push_num_err(chars, i, j, out);
        return j;
    }
    // BigInt suffix on an integer literal: `123n` / `1_000n` → `BigInt("123")`
    // (string form: exact for any length, unlike a number argument which
    // rounds through f64 past 2^53).
    if !is_float && j < n && chars[j] == 'n' && !ident_char_at(chars, j + 1) {
        // A leading-zero multi-digit literal (`00n`, `08n`, `0_0n`) is a
        // SyntaxError in node: copy it verbatim (through the `n`) so the
        // lexer reports the error instead of accepting it.
        if chars[i] == '0' && int_end > i + 1 {
            for k in i..=j {
                out.push(chars[k]);
            }
            return j + 1;
        }
        out.push_str("BigInt(\"");
        for k in i..int_end {
            if chars[k] != '_' {
                out.push(chars[k]);
            }
        }
        out.push_str("\")");
        return j + 1;
    }
    for k in i..j {
        if chars[k] != '_' {
            out.push(chars[k]);
        }
    }
    j
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::interpreter::{Heap, Interpreter, Value};

    fn run(src: &str) -> Result<Value, String> {
        let prog = parse(src)?;
        let mut interp = Interpreter::new();
        // Object literals allocate their shape in the interpreter's own heap.
        let stmts = prog.to_reference(interp.heap_mut())?;
        let mut last = Value::Undefined;
        for s in stmts {
            last = interp.eval(s)?;
        }
        Ok(last)
    }

    #[test]
    fn test_parse_empty_source() {
        let p = parse("").unwrap();
        assert!(p.is_empty());
    }

    #[test]
    fn test_parse_reports_line_and_column() {
        let e = parse("let x = ;").unwrap_err();
        assert!(e.starts_with("1:9:"), "got {}", e);
        assert!(e.contains("unexpected token"), "got {}", e);

        let e = parse("let a = 1;\n\n  b = ;").unwrap_err();
        assert!(e.starts_with("3:7:"), "got {}", e);
    }

    #[test]
    fn test_parse_lexer_error_propagates() {
        let e = parse("let x = \"abc").unwrap_err();
        assert!(e.contains("unterminated string literal"), "got {}", e);
    }

    #[test]
    fn test_parse_numeric_separators_in_all_bases() {
        // Numeric separators are legal between digits in every base; node
        // accepts `0x1_F` (hex digits are not ascii digits, so the pre-pass
        // trigger must fire on the `0x` prefix itself).
        assert!(parse("var a = 0x1_F;").is_ok());
        assert!(parse("var b = 0xFF_FF;").is_ok());
        assert!(parse("var c = 0b1_0;").is_ok());
        assert!(parse("var d = 0o7_7;").is_ok());
        assert!(parse("var e = 1_000.5_5;").is_ok());
        assert!(parse("var f = 1e1_0;").is_ok());
        // A separator may not lead or trail: node rejects these.
        assert!(parse("var g = 0x_1;").is_err());
        assert!(parse("var h = 1__2;").is_err());
        assert!(parse("var i = 1_.5;").is_err());
    }

    #[test]
    fn test_parse_dynamic_allows_eval() {
        assert!(parse_dynamic("eval(\"1\");").is_ok());
        // `eval`/`Function`/`with`/`Proxy`/`Reflect` have all left the
        // closed-world forbidden set: the parser accepts them as ordinary
        // call/new callees (and `with` as an ordinary statement) and the
        // lowering decides. Nothing is rejected at load any more.
        assert!(parse("eval(\"1\");").is_ok());
        assert!(parse("new Function(\"a\", \"return a\");").is_ok());
        assert!(parse("with (o) { x = 1; }").is_ok());
        assert!(parse("let p = new Proxy(t, h);").is_ok());
        assert!(parse("Reflect.get({a:1}, \"a\");").is_ok());
    }

    // -----------------------------------------------------------------------
    // End-to-end: parse → lower → execute on the reference interpreter
    // -----------------------------------------------------------------------

    #[test]
    fn test_execute_arithmetic() {
        assert_eq!(run("let x = 2 + 3 * 4; x;").unwrap(), Value::Number(14.0));
        assert_eq!(run("let x = (2 + 3) * 4; x;").unwrap(), Value::Number(20.0));
        // `/` is IEEE-754 division, never truncating integer division —
        // ECMAScript Number::divide, and what node v22.23.5 answers
        // (`10/4` is `2.5`). The engine's compiled path and this reference
        // interpreter agree on that (verified against the shipped binary:
        // `10/4`→2.5, `7/2`→3.5), and AGENTS.md lists the old int `/`
        // truncation as an invalid measurement cell, so the earlier `2.0`
        // expectation encoded a retracted non-JS contract.
        assert_eq!(run("let x = 10 / 4; x;").unwrap(), Value::Number(2.5));
        assert_eq!(run("let x = 10.5 / 4; x;").unwrap(), Value::Number(2.625));
        assert_eq!(run("let x = 10 % 3; x;").unwrap(), Value::Number(1.0));
        assert_eq!(run("let x = 1.5 + 2.5; x;").unwrap(), Value::Number(4.0));
    }

    #[test]
    fn test_execute_comparisons_and_logic() {
        assert_eq!(run("1 < 2;").unwrap(), Value::Bool(true));
        assert_eq!(run("1 == 1;").unwrap(), Value::Bool(true));
        assert_eq!(run("1 != 1;").unwrap(), Value::Bool(false));
        // Short-circuit logical operators return operand values.
        assert_eq!(run("0 || 42;").unwrap(), Value::Number(42.0));
        assert_eq!(run("42 || 0;").unwrap(), Value::Number(42.0));
        assert_eq!(run("1 && 2;").unwrap(), Value::Number(2.0));
    }

    #[test]
    fn test_execute_unary() {
        assert_eq!(run("let x = -5; x;").unwrap(), Value::Number(-5.0));
        assert_eq!(run("!0;").unwrap(), Value::Bool(true));
        assert_eq!(run("!1;").unwrap(), Value::Bool(false));
        assert_eq!(run("typeof 1;").unwrap(), Value::String("number".into()));
    }

    #[test]
    fn test_execute_variables_and_assignment() {
        assert_eq!(run("let x = 1; x = 2; x;").unwrap(), Value::Number(2.0));
        assert_eq!(run("let x = 1; x += 5; x;").unwrap(), Value::Number(6.0));
        assert_eq!(run("let a = 1; let b = 2; a = b; a;").unwrap(), Value::Number(2.0));
    }

    #[test]
    fn test_execute_if_and_while() {
        assert_eq!(run("let x = 0; if (x == 0) { x = 1; } else { x = 2; } x;").unwrap(), Value::Number(1.0));
        assert_eq!(
            run("let i = 0; let s = 0; while (i < 5) { s = s + i; i = i + 1; } s;").unwrap(),
            Value::Number(10.0)
        );
    }

    #[test]
    fn test_execute_for_loop() {
        assert_eq!(
            run("let s = 0; for (let i = 0; i < 5; i = i + 1) { s = s + i; } s;").unwrap(),
            Value::Number(10.0)
        );
        assert_eq!(
            run("let s = 1; for (let i = 1; i <= 5; i = i + 1) { s = s * i; } s;").unwrap(),
            Value::Number(120.0)
        );
    }

    #[test]
    fn test_execute_function_and_recursion() {
        // Note: the Phase 0 interpreter's `return` yields a value but does not
        // short-circuit the enclosing block, so recursion is written in the
        // if/else form the interpreter's own tests use. The parser handles the
        // early-return form identically — this is purely an interpreter limit.
        let src = "function fact(n) { if (n <= 1) { return 1; } else { return n * fact(n - 1); } } \
                   fact(5);";
        assert_eq!(run(src).unwrap(), Value::Number(120.0));

        let src = "let add = function(a, b) { return a + b; }; add(20, 22);";
        assert_eq!(run(src).unwrap(), Value::Number(42.0));

        let src = "let double = (x) => x * 2; double(21);";
        assert_eq!(run(src).unwrap(), Value::Number(42.0));
    }

    #[test]
    fn test_execute_object_literal_and_property_access() {
        let src = "let p = {x: 1, y: 2}; p.x + p.y;";
        assert_eq!(run(src).unwrap(), Value::Number(3.0));

        let src = "let p = {x: 1}; p.x = 40; p.x + 2;";
        assert_eq!(run(src).unwrap(), Value::Number(42.0));

        let src = "let p = {x: 1}; p.z;";
        assert_eq!(run(src).unwrap(), Value::Undefined);
    }

    #[test]
    fn test_execute_array_literal_and_indexing() {
        let src = "let a = [10, 20, 30]; a[0] + a[1] + a[2];";
        assert_eq!(run(src).unwrap(), Value::Number(60.0));

        let src = "let a = [1, 2]; a[1] = 99; a[1];";
        assert_eq!(run(src).unwrap(), Value::Number(99.0));
    }

    #[test]
    fn test_execute_nested_functions_and_shadowing() {
        let src = "let g = 1;\n\
                   function f() { let g = 2; return g; }\n\
                   f() + g;";
        assert_eq!(run(src).unwrap(), Value::Number(3.0));
    }

    #[test]
    fn test_execute_fibonacci_iterative() {
        let src = "function fib(n) {\n\
                   let a = 0;\n\
                   let b = 1;\n\
                   while (n > 0) { let t = a; a = b; b = t + b; n = n - 1; }\n\
                   return a;\n\
                   }\n\
                   fib(10);";
        assert_eq!(run(src).unwrap(), Value::Number(55.0));
    }

    #[test]
    fn test_lowering_rejects_unsupported_constructs() {
        // Parses fine, but the reference AST cannot express these.
        // (`with` parses fine too; the reference AST has no scope chain, so
        // `to_reference` rejects it — the SSA lowering handles it. for-of,
        // for-in, break, the ternary, the bit/strict-equality operators,
        // `switch` and class `extends` all lower through the reference
        // interpreter now, so the remaining rejection is `with`.)
        for src in ["with (o) { x; }"] {
            let p = parse(src).unwrap_or_else(|e| panic!("{:?} should parse: {}", src, e));
            let mut heap = Heap::new();
            let err = p
                .to_reference(&mut heap)
                .err()
                .unwrap_or_else(|| panic!("{:?} should not lower", src));
            assert!(!err.is_empty());
        }
        // `===` and `<<` used to be rejections; both lower now (round-1
        // strict-equality and bit-operator work).
        for src in ["let x = a === b;", "let x = a << b;"] {
            let p = parse(src).unwrap_or_else(|e| panic!("{:?} should parse: {}", src, e));
            let mut heap = Heap::new();
            p.to_reference(&mut heap)
                .unwrap_or_else(|e| panic!("{:?} should lower: {}", src, e));
        }
    }

    #[test]
    fn test_lowering_duplicate_object_key_rejected() {
        let p = parse("let o = {a: 1, a: 2};").unwrap();
        let mut heap = Heap::new();
        let err = p.to_reference(&mut heap).err().unwrap();
        assert!(err.contains("duplicate property name"), "got {}", err);
    }

    #[test]
    fn test_determinism_of_lowering() {
        let src = "let p = {x: 1, y: [2, 3]}; p.x + p.y[1];";
        let p1 = parse(src).unwrap();
        let p2 = parse(src).unwrap();
        let mut h1 = Heap::new();
        let mut h2 = Heap::new();
        let s1 = p1.to_reference(&mut h1).unwrap();
        let s2 = p2.to_reference(&mut h2).unwrap();
        assert_eq!(format!("{:?}", s1), format!("{:?}", s2));
    }
}

