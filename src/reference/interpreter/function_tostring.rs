//! `Function.prototype.toString` (ES §20.2.4.6): the source text of a
//! function.
//!
//! Callables whose parser retained the original source span return those
//! exact bytes, including comments and whitespace. Dynamic constructors
//! retain their synthesized source separately. When original source cannot
//! be retained (e.g. a transformed lexical input), the host reports source
//! unavailable and returns a grammatical NativeFunction representation.
//! The AST pretty-printer below is diagnostic only; reconstructed text is
//! never substituted for a callable's ECMAScript [[SourceText]].

use super::{BinOp, ClassMemberKind, Expr, FnDef, Interpreter, ObjectProperty, ObjectRef, Param, Stmt, UnOp, UpdateOp, Value};

impl Interpreter {
    /// ECMAScript-visible source text, or NativeFunction syntax for a
    /// callable whose source is unavailable.
    pub(crate) fn function_to_string_value(&mut self, v: &Value) -> Result<String, String> {
        use super::species::{builtin_native_source,builtin_fn_name};
        if !self.is_callable(v){return Err("TypeError: Function.prototype.toString requires a callable".into());}
        Ok(match v{
            Value::Closure{func,..} if self.bound_functions.contains_key(func)=>builtin_native_source(""),
            Value::Closure{func,..}=>match self.callable_source.get(func){
                Some(s)=>s.as_str().to_owned(),
                None=>builtin_native_source(self.functions.get(*func).and_then(|f|f.name.as_deref()).unwrap_or("")),
            },
            Value::BuiltinMethod{method,..}=>builtin_native_source(&builtin_fn_name(method)),
            Value::Object(o)=>match self.class_source.get(&o.0){
                Some(s)=>s.as_str().to_owned(),
                None=>builtin_native_source(""),
            },
            _=>builtin_native_source(""),
        })
    }

    /// Diagnostic canonical rendering (not ECMAScript-visible source).
    #[allow(dead_code)]
    pub(crate) fn function_source_text(&self, v: &Value) -> Result<String, String> {
        Ok(match v {
            Value::Closure { func, .. } => {
                // A bound function has a synthetic empty `FnDef`; its source
                // is the target's, which node reports as native code.
                if self.bound_functions.contains_key(func) {
                    return Ok("function () { [native code] }".to_string());
                }
                let def = self
                    .functions
                    .get(*func)
                    .ok_or_else(|| "TypeError: not a function".to_string())?;
                // Only object-literal methods and class members carry a home
                // object, and only those print without the `function` keyword
                // (`m(){return 1;}`, not `function m(){return 1;}`).
                let is_method = !def.is_arrow && self.method_homes.contains_key(func);
                // A class member's home is the class object itself when the
                // member is `static`, and the prototype otherwise — the class
                // object is the one whose shape is named "Class".
                //
                // `static` is part of the *class body* text, not of the
                // method's own: node prints `C.sm.toString()` as `sm(){}`
                // and only shows `static sm(){}` inside `C.toString()`.
                // So the standalone form never carries it.
                //
                // `FnDef.name` holds the *inferred* name when the source
                // declared none (`var f = function(){}` binds `f` into the
                // definition), and node prints such a function with no name
                // at all. A method's name is its property key, which *is*
                // source text even though the front end leaves the function
                // itself unnamed — so only a plain function expression's
                // inferred name has to go.
                let mut def = (**def).clone();
                if !self.source_named_fns.contains(func) && !self.method_homes.contains_key(func) {
                    def.name = None;
                }
                Self::print_fn_def(&def, is_method, false)
            }
            // A class is a constructor object; its source is the class text.
            Value::Object(o) => {
                let sn = self.shape_name(*o);
                if sn.as_deref() == Some("Class") {
                    self.print_class_source(*o)
                } else {
                    return Err("TypeError: not a function".into());
                }
            }
            // Every builtin has no JS source text.
            _ => return Err("TypeError: not a function".into()),
        })
    }

    /// Print a class object as `class Name { …members… }`.
    ///
    /// The reference front end keeps no source spans, so the members are
    /// recovered from the objects the class built: instance methods live on
    /// the prototype, static methods on the class object itself, and each is
    /// a closure whose `FnDef` `print_fn_def` renders. Install order is
    /// source order within each group, but the two groups are not
    /// interleaved the way the source may have been — a class written
    /// `m(){} static s(){} n(){}` prints its statics last.
    fn print_class_source(&self, class: ObjectRef) -> String {
        // The class object's shape is
        // `["«ctor»", "length", "name", "prototype", "«super»"]`.
        const NAME_SLOT: usize = 2;
        const PROTO_SLOT: usize = 3;
        const SUPER_SLOT: usize = 4;
        let fields = &self.heap.get(class).fields;
        // The name slot holds the inferred name for an anonymous class
        // expression (`var E = class {}` binds `E` into it), and that is
        // not source text — node prints `class {}`.
        let name = if self.source_named_classes.contains(&class.0) {
            match fields.get(NAME_SLOT) {
                Some(Value::String(s)) if !s.is_empty() => s.to_string(),
                _ => String::new().into(),
            }
        } else {
            String::new()
        };
        let head = if name.is_empty() {
            "class".to_string()
        } else {
            format!("class {name}")
        };
        // `«super»` holds the *evaluated* heritage expression. A missing heritage
        // prints nothing; `null` and a builtin print as written, and a user
        // class prints as the identifier that referenced it — its name.
        let head = match fields.get(SUPER_SLOT) {
            Some(Value::Undefined) | None => head,
            Some(Value::Null) => format!("{head} extends null"),
            Some(s) => format!("{head} extends {}", self.print_value_source(s)),
        };
        let mut parts: Vec<String> = Vec::new();
        // The constructor prints first when the class declared one. The
        // default constructor is synthesized, not source text, so it is
        // skipped — and its `FnDef.name` is the *class* name, which has to
        // be replaced by the member name node prints.
        if let Some(Value::Closure { func, .. }) = fields.first() {
            if !self.default_ctors.contains(func) {
                if let Some(def) = self.functions.get(*func) {
                    let mut d = (**def).clone();
                    d.name = Some("constructor".to_string());
                    parts.push(Self::print_fn_def(&d, true, false));
                }
            }
        }
        // Instance members, in install (= source) order. The prototype's
        // `constructor` link is the class object itself (spec: it is `C`),
        // never a member to print.
        if let Some(Value::Object(proto)) = fields.get(PROTO_SLOT) {
            let proto = *proto;
            for (k, v) in self.own_named_fields(proto) {
                if k == "constructor" || k.starts_with('«') {
                    continue;
                }
                if let Some(s) = self.print_class_member(&k, &v, false) {
                    parts.push(s);
                }
            }
            // Instance fields are per-instance state, so they live in the
            // class's element record rather than on the prototype. Their
            // initialisers are the real source expressions.
            if let Some(e) = self.class_elements.get(&class.0) {
                for f in &e.fields {
                    parts.push(format!(
                        "{} = {};",
                        f.name,
                        f.init
                            .as_ref()
                            .map(|i| Self::print_expr(i))
                            .unwrap_or_else(|| "undefined".to_string())
                    ));
                }
            }
        }
        // Static members: the class object's own properties minus its
        // internal slots and the three spec-mandated own properties.
        for (k, v) in self.own_named_fields(class) {
            if matches!(k.as_str(), "length" | "name" | "prototype") || k.starts_with('«') {
                continue;
            }
            if let Some(s) = self.print_class_member(&k, &v, true) {
                parts.push(s);
            }
        }
        // node's class text is `class A {}` when empty and
        // `class B { m(){} }` otherwise — a space inside both braces.
        if parts.is_empty() {
            format!("{head} {{}}")
        } else {
            format!("{head} {{ {} }}", parts.join(" "))
        }
    }

    /// Render a *value* as the source text that would produce it, for the
    /// places where the AST kept an evaluated value instead of an expression
    /// (a class's heritage, a field's initialiser).
    ///
    /// A class in heritage position is a *reference* to it (`class extends B
    /// {}` names `B`), so only its name prints — not its body.
    fn print_value_source(&self, v: &Value) -> String {
        match v {
            // A builtin constructor is reachable by its bare name.
            Value::BuiltinMethod { method, .. } => method.clone(),
            Value::Object(o) if self.shape_name(*o).as_deref() == Some("Class") => {
                const NAME_SLOT: usize = 2;
                match self.heap.get(*o).fields.get(NAME_SLOT) {
                    Some(Value::String(s)) if !s.is_empty() => s.to_string(),
                    _ => self.print_class_source(*o),
                }
            }
            other => Self::print_const(other),
        }
    }

    /// One class member as source text: a method/accessor prints through
    /// `print_fn_def`, a field as `name = <initialiser>;`.
    fn print_class_member(&self, key: &str, v: &Value, is_static: bool) -> Option<String> {
        if let Value::Closure { func, .. } = v {
            let def = self.functions.get(*func)?;
            return Some(Self::print_fn_def(def, true, is_static));
        }
        // A field. The class object stores the *evaluated* initialiser, so
        // a literal prints as the literal it was written as and anything
        // else prints as a placeholder.
        if matches!(v, Value::Undefined) && key.starts_with('«') {
            return None;
        }
        Some(format!("{key} = {};", Self::print_const(v)))
    }

    /// An object's own named fields as `(name, value)` pairs, in slot order.
    ///
    /// Accessors are stored in `«get»name` / `«set»name` slots — the plain
    /// `name` slot is removed when the accessor is defined — so the prefix
    /// is stripped back off here. Every other `«…»` slot is an internal
    /// bookkeeping field and is dropped.
    fn own_named_fields(&self, o: ObjectRef) -> Vec<(String, Value)> {
        let obj = self.heap.get(o);
        let Some(shape) = self.heap.get_shape(obj.shape_id) else {
            return Vec::new();
        };
        // Names that own an accessor slot. Defining an accessor blanks the
        // plain same-named slot's value but leaves the field name in the
        // shape, so it has to be filtered out here.
        let accessors: Vec<&str> = shape
            .field_names
            .iter()
            .filter_map(|n| n.strip_prefix("«get»").or_else(|| n.strip_prefix("«set»")))
            .collect();
        let mut out = Vec::new();
        for (n, v) in shape.field_names.iter().zip(obj.fields.iter()) {
            if let Some(k) = n.strip_prefix("«get»").or_else(|| n.strip_prefix("«set»")) {
                // A getter-only (or setter-only) member still allocates both
                // slots; the missing half holds `undefined` and is not a
                // member to print.
                if !matches!(v, Value::Undefined) {
                    out.push((k.to_string(), v.clone()));
                }
                continue;
            }
            if n.starts_with('«') || accessors.iter().any(|a| *a == n.as_str()) {
                continue;
            }
            out.push((n.clone(), v.clone()));
        }
        out
    }

    /// Print a `FnDef` as `function name(params){ … }` (or the arrow /
    /// generator / async spelling).
    ///
    /// The layout is the compact one node prints for a function whose source
    /// was written that way — `function f(a){return a+1;}`, `m(){return 1;}`,
    /// `()=>{}` — because the reference front end keeps no source spans, so
    /// the original whitespace is unrecoverable and this is the closest
    /// canonical form.
    pub(crate) fn print_fn_def(def: &FnDef, is_method: bool, is_static: bool) -> String {
        let params = Self::print_params(&def.params);
        let body = Self::print_stmts_inline(&def.body);
        // A getter/setter's inferred name carries the `get `/`set ` prefix,
        // which is real syntax, not part of the name.
        let (prefix, name) = match def.name.as_deref() {
            Some(n) if n.starts_with("get ") => ("get ", &n[4..]),
            Some(n) if n.starts_with("set ") => ("set ", &n[4..]),
            Some(n) => ("", n),
            None => ("", ""),
        };
        if def.is_arrow {
            // An arrow with an expression body prints as `(a)=>e`; a block
            // body prints as `(a)=>{…}` even when its only statement is a
            // `return`, because that is the form the source used.
            let kw = if def.is_async { "async " } else { "" };
            if def.expr_body {
                if let [Stmt::Return(e)] = Self::body_stmts(&def.body) {
                    return format!("{kw}({params})=>{expr}", expr = Self::print_expr(e));
                }
            }
            return format!("{kw}({params})=>{{{body}}}");
        }
        let star = if def.is_generator { "*" } else { "" };
        // A method and an accessor print without the `function` keyword, but
        // they keep `async` (`async m(){}`) and `static` (`static sm(){}`) —
        // both are real source syntax node echoes verbatim.
        let kw = if def.is_async { "async " } else { "" };
        let stat = if is_static { "static " } else { "" };
        // A method and an accessor print without the `function` keyword.
        let head = if is_method || !prefix.is_empty() {
            let named = if name.is_empty() { String::new() } else { format!("{prefix}{name}") };
            format!("{stat}{kw}{star}{named}({params})")
        } else {
            let fkw = if def.is_async { "async function" } else { "function" };
            let named = if name.is_empty() { String::new() } else { format!(" {name}") };
            format!("{fkw}{star}{named}({params})")
        };
        if body.is_empty() {
            format!("{head}{{}}")
        } else {
            format!("{head}{{{body}}}")
        }
    }

    fn body_stmts(body: &Stmt) -> &[Stmt] {
        match body {
            Stmt::Block(v) => v.as_slice(),
            other => std::slice::from_ref(other),
        }
    }

    fn print_params(params: &[Param]) -> String {
        params
            .iter()
            .map(|p| {
                let mut s = if p.is_rest {
                    format!("...{}", p.name)
                } else {
                    p.name.clone()
                };
                if let Some(d) = &p.default {
                    s = format!("{s} = {}", Self::print_expr(d));
                }
                s
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Statements joined on one line (`return a+1;`), which is the shape
    /// node prints for a function whose source had no newline of its own.
    fn print_stmts_inline(body: &Stmt) -> String {
        Self::body_stmts(body)
            .iter()
            .map(Self::print_stmt)
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn print_stmt(s: &Stmt) -> String {
        match s {
            Stmt::Expr(e) => format!("{};", Self::print_expr(e)),
            Stmt::Let { name, init } => {
                // The front end lowers a function *declaration* to
                // `Let`/`Var` with an unnamed `FunctionEx`; node prints the
                // declaration form (`function inner(){}`), not the
                // assignment (`var inner = function(){}`).
                if let Expr::FunctionEx { params, body, name: None, is_generator, is_async, .. } = init {
                    let star = if *is_generator { "*" } else { "" };
                    let kw = if *is_async { "async function" } else { "function" };
                    return format!(
                        "{kw}{star} {name}({}) {{{}}}",
                        Self::print_params(params),
                        Self::print_stmts_inline(body)
                    );
                }
                format!("let {name}={};", Self::print_expr(init))
            }
            Stmt::Var { name, init } => {
                if let Expr::FunctionEx { params, body, name: None, is_generator, is_async, .. } = init {
                    let star = if *is_generator { "*" } else { "" };
                    let kw = if *is_async { "async function" } else { "function" };
                    return format!(
                        "{kw}{star} {name}({}) {{{}}}",
                        Self::print_params(params),
                        Self::print_stmts_inline(body)
                    );
                }
                format!("var {name}={};", Self::print_expr(init))
            }
            Stmt::VarHoist { name } => format!("var {name};"),
            Stmt::AssignVar { name, init } => format!("{name}={};", Self::print_expr(init)),
            Stmt::Return(e) => format!("return {};", Self::print_expr(e)),
            Stmt::Throw(e) => format!("throw {};", Self::print_expr(e)),
            Stmt::If { cond, then, else_ } => {
                let mut s = format!("if ({}) {}", Self::print_expr(cond), Self::print_stmt(then));
                if let Some(e) = else_ {
                    s.push_str(&format!(" else {}", Self::print_stmt(e)));
                }
                s
            }
            Stmt::While { cond, body } => {
                format!("while ({}) {}", Self::print_expr(cond), Self::print_stmt(body))
            }
            Stmt::DoWhile { body, cond } => {
                format!("do {} while ({});", Self::print_stmt(body), Self::print_expr(cond))
            }
            Stmt::For { init, cond, update, body, .. } => {
                let i = init.as_ref().map(|b| Self::print_stmt(b)).unwrap_or_default();
                let i = i.trim_end_matches(';').to_string();
                let c = cond.as_ref().map(|e| Self::print_expr(e)).unwrap_or_default();
                let u = update.as_ref().map(|e| Self::print_expr(e)).unwrap_or_default();
                format!("for ({i}; {c}; {u}) {}", Self::print_stmt(body))
            }
            Stmt::Block(v) => {
                let inner = v.iter().map(Self::print_stmt).collect::<Vec<_>>().join(" ");
                format!("{{{inner}}}")
            }
            Stmt::Seq(v) => v.iter().map(Self::print_stmt).collect::<Vec<_>>().join(" "),
            Stmt::Break(None) => "break;".to_string(),
            Stmt::Break(Some(l)) => format!("break {l};"),
            Stmt::Continue(None) => "continue;".to_string(),
            Stmt::Continue(Some(l)) => format!("continue {l};"),
            Stmt::TryCatch { try_block, catch_param, catch_block, finally_block } => {
                let mut s = format!("try {} ", Self::print_stmt(try_block));
                match catch_param {
                    Some(p) => s.push_str(&format!("catch ({p}) {} ", Self::print_stmt(catch_block))),
                    None => s.push_str(&format!("catch {} ", Self::print_stmt(catch_block))),
                }
                if let Some(f) = finally_block {
                    s.push_str(&format!("finally {}", Self::print_stmt(f)));
                }
                s.trim_end().to_string()
            }
            Stmt::TryFinally { try_block, finally_block } => {
                format!("try {} finally {}", Self::print_stmt(try_block), Self::print_stmt(finally_block))
            }
            // Lowering-only nodes (`LexicalHoist`, `Using`, destructuring
            // declarations, for-of/for-in, switch, with) carry no source shape
            // worth re-printing; a marker keeps the text honest.
            _ => "/* … */;".to_string(),
        }
    }

    fn print_expr(e: &Expr) -> String {
        match e {
            Expr::Const(v) => Self::print_const(v),
            Expr::Var(n) => n.clone(),
            Expr::Binary { op, left, right } => {
                format!("{}{}{}", Self::print_expr(left), Self::print_binop(*op), Self::print_expr(right))
            }
            Expr::Unary { op, arg } => {
                let a = Self::print_expr(arg);
                match op {
                    UnOp::Neg => format!("-{a}"),
                    UnOp::Plus => format!("+{a}"),
                    UnOp::Not => format!("!{a}"),
                    UnOp::BitNot => format!("~{a}"),
                    UnOp::TypeOf => format!("typeof {a}"),
                    UnOp::Void => format!("void {a}"),
                    UnOp::Delete => format!("delete {a}"),
                    UnOp::Yield => format!("yield {a}"),
                    UnOp::YieldStar => format!("yield* {a}"),
                    UnOp::Await => format!("await {a}"),
                }
            }
            Expr::Call { callee, args } => {
                let a = args.iter().map(Self::print_expr).collect::<Vec<_>>().join(", ");
                format!("{}({a})", Self::print_expr(callee))
            }
            Expr::New { callee, args } => {
                let a = args.iter().map(Self::print_expr).collect::<Vec<_>>().join(", ");
                format!("new {}({a})", Self::print_expr(callee))
            }
            Expr::GetProp { obj, key } => match key.as_ref() {
                Expr::Const(Value::String(k)) => format!("{}.{k}", Self::print_expr(obj)),
                other => format!("{}[{}]", Self::print_expr(obj), Self::print_expr(other)),
            },
            Expr::SetProp { obj, key, value } => {
                let target = match key.as_ref() {
                    Expr::Const(Value::String(k)) => format!("{}.{k}", Self::print_expr(obj)),
                    other => format!("{}[{}]", Self::print_expr(obj), Self::print_expr(other)),
                };
                format!("{target}={}", Self::print_expr(value))
            }
            Expr::Assign { target, op, value } => {
                let o = match op {
                    Some(b) => format!("{}=", Self::print_binop(*b)),
                    None => "=".to_string(),
                };
                format!("{}{o}{}", Self::print_expr(target), Self::print_expr(value))
            }
            Expr::Update { op, prefix, arg } => {
                let a = Self::print_expr(arg);
                let sym = match op {
                    UpdateOp::Inc => "++",
                    UpdateOp::Dec => "--",
                };
                if *prefix { format!("{sym}{a}") } else { format!("{a}{sym}") }
            }
            Expr::Ternary { cond, then, else_ } => format!(
                "{}?{}:{}",
                Self::print_expr(cond),
                Self::print_expr(then),
                Self::print_expr(else_)
            ),
            Expr::Array { elements } => {
                let e = elements.iter().map(Self::print_expr).collect::<Vec<_>>().join(", ");
                format!("[{e}]")
            }
            Expr::Object { properties } => {
                let p = properties
                    .iter()
                    .map(|prop| match prop {
                        ObjectProperty::KeyValue { key, value, shorthand, .. } => {
                            if *shorthand {
                                Self::print_expr(value)
                            } else {
                                format!("{}:{}", Self::print_expr(key), Self::print_expr(value))
                            }
                        }
                        ObjectProperty::Spread { arg } => format!("...{}", Self::print_expr(arg)),
                        ObjectProperty::Getter { key, body, .. } => {
                            format!("get {} {{{}}}", Self::print_expr(key), Self::print_stmts_inline(body))
                        }
                        ObjectProperty::Setter { key, param, body, .. } => {
                            format!("set {}({}) {{{}}}", Self::print_expr(key), param, Self::print_stmts_inline(body))
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                format!("{{{p}}}")
            }
            Expr::Template { parts } => {
                let mut s = String::from("`");
                for p in parts {
                    if let Expr::Const(Value::String(t)) = p {
                        s.push_str(t);
                    } else {
                        s.push_str(&format!("${{{}}}", Self::print_expr(p)));
                    }
                }
                s.push('`');
                s
            }
            Expr::Spread { arg } => format!("...{}", Self::print_expr(arg)),
            Expr::Function { params, body } => {
                format!("function({}) {{ {} }}", Self::print_params(params), Self::print_stmts_inline(body))
            }
            Expr::FunctionEx { params, body, name, is_generator, is_async, .. } => {
                let star = if *is_generator { "*" } else { "" };
                let kw = if *is_async { "async function" } else { "function" };
                let n = match name.as_deref() {
                    Some(n) if !n.is_empty() => format!(" {n}"),
                    _ => String::new(),
                };
                format!(
                    "{kw}{star}{n}({}) {{ {} }}",
                    Self::print_params(params),
                    Self::print_stmts_inline(body)
                )
            }
            Expr::Arrow { params, body, is_async, expr_body, .. } => {
                let kw = if *is_async { "async " } else { "" };
                // A lone `return e;` is the arrow's expression body only
                // when the source wrote it that way.
                if *expr_body {
                    if let [Stmt::Return(e)] = Self::body_stmts(body) {
                        return format!("{kw}({}) => {}", Self::print_params(params), Self::print_expr(e));
                    }
                }
                format!("{kw}({}) => {{{}}}", Self::print_params(params), Self::print_stmts_inline(body))
            }
            Expr::Class { name, superclass, members, .. } => {
                let head = match name.as_deref() {
                    Some(n) if !n.is_empty() => format!("class {n}"),
                    _ => "class".to_string(),
                };
                let head = match superclass {
                    Some(s) => format!("{head} extends {}", Self::print_expr(s)),
                    None => head,
                };
                let parts: Vec<String> = members
                    .iter()
                    .map(|m| {
                        let star = if m.is_generator { "*" } else { "" };
                        let kw = if m.is_async { "async " } else { "" };
                        let stat = if m.is_static { "static " } else { "" };
                        let params = Self::print_params(&m.params);
                        let body = m
                            .body
                            .as_ref()
                            .map(|b| Self::print_stmts_inline(b))
                            .unwrap_or_default();
                        let accessor = match m.kind {
                            ClassMemberKind::Getter => "get ",
                            ClassMemberKind::Setter => "set ",
                            _ => "",
                        };
                        if m.body.is_some() {
                            format!("{stat}{kw}{star}{accessor}{}({params}){{{body}}}", m.name)
                        } else {
                            let init = m
                                .init
                                .as_ref()
                                .map(|i| format!(" = {}", Self::print_expr(i)))
                                .unwrap_or_default();
                            format!("{stat}{}{init};", m.name)
                        }
                    })
                    .collect();
                if parts.is_empty() {
                    format!("{head} {{}}")
                } else {
                    format!("{head} {{ {} }}", parts.join(" "))
                }
            }
            _ => "/* … */".to_string(),
        }
    }

    fn print_const(v: &Value) -> String {
        match v {
            Value::Undefined => "undefined".to_string(),
            Value::Null => "null".to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) | Value::Number(f) => super::js_number_to_string(*f),
            Value::String(s) => format!("\"{s}\""),
            Value::Utf16String(u) => format!("\"{}\"", String::from_utf16_lossy(u)),
            _ => "/* … */".to_string(),
        }
    }

    fn print_binop(op: BinOp) -> &'static str {
        match op {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Mod => "%",
            BinOp::Pow => "**",
            BinOp::Eq => "===",
            BinOp::Ne => "!==",
            BinOp::LooseEq => "==",
            BinOp::LooseNe => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::And => "&&",
            BinOp::Or => "||",
            BinOp::NullishCoalesce => "??",
            BinOp::In => "in",
            BinOp::InstanceOf => "instanceof",
            BinOp::BitAnd => "&",
            BinOp::BitOr => "|",
            BinOp::BitXor => "^",
            BinOp::Shl => "<<",
            BinOp::Shr => ">>",
            BinOp::UShr => ">>>",
        }
    }
}