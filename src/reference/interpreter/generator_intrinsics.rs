//! Generator/async-generator intrinsics are ordinary prototype properties,
//! but the methods validate the actual receiver's internal state brand.
use super::{symbol_key, well_known_symbol, Interpreter, ObjectRef, Value};
use crate::ir::types::ElemKind;

impl Interpreter {
    pub(super) fn generator_prototype(&mut self, base: &str) -> ObjectRef {
        if let Some(p) = self.builtin_protos.get(base) {
            return *p;
        }
        let kind = if base == "Generator" {
            "GeneratorFunction"
        } else {
            "AsyncGeneratorFunction"
        };
        let tag = symbol_key(well_known_symbol("toStringTag").unwrap());
        let keys = vec![
            "constructor".into(),
            "next".into(),
            "return".into(),
            "throw".into(),
            tag.clone(),
        ];
        let shape = self.heap.create_shape(
            format!("{base}Prototype"),
            keys,
            vec![],
            0,
            ElemKind::PackedObject,
        );
        let p = self.heap.allocate(shape, 5);
        // Publish before completing the mutually referential function-kind
        // prototype pair. Construction itself cannot execute guest code.
        self.builtin_protos.insert(base.into(), p);
        let constructor = self.function_kind_proto(kind);
        self.heap.get_mut(p).fields[0] = Value::Object(constructor);
        for (index, op) in ["next", "return", "throw"].into_iter().enumerate() {
            self.heap.get_mut(p).fields[index + 1] = Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: format!("{base}Proto.{op}"),
            };
            self.property_attrs
                .insert((p.0, op.into()), (true, false, true));
        }
        self.heap.get_mut(p).fields[4] = Value::String(base.into());
        self.property_attrs
            .insert((p.0, "constructor".into()), (false, false, true));
        self.property_attrs.insert((p.0, tag), (false, false, true));
        let parent = if base == "Generator" {
            self.iterator_base_proto()
        } else {
            self.builtin_proto_for("AsyncIterator")
        };
        crate::vm::helpers::set_proto_link(self.heap.get_mut(p), Some(parent));
        p
    }

    pub(super) fn generator_intrinsic(
        &mut self,
        receiver: Value,
        base: &str,
        op: &str,
        args: Vec<Value>,
    ) -> Result<Value, String> {
        if !matches!(op, "next" | "return" | "throw") {
            return Err("TypeError: unknown generator operation".into());
        }
        let valid = matches!(&receiver,Value::Object(o) if self.heap.get_shape(self.heap.get(*o).shape_id)
            .is_some_and(|s|s.name==base&&s.field_names.starts_with(&["«queue»".into(),"«ret»".into(),"«pos»".into()]))
            &&self.heap.get(*o).fields.len()>=3);
        if !valid {
            let err = Err("TypeError: incompatible generator receiver".into());
            return if base == "AsyncGenerator" {
                Ok(self.promise_from_completion(err))
            } else {
                err
            };
        }
        let mut forwarded = Vec::with_capacity(args.len() + 1);
        forwarded.push(Value::String(op.into()));
        forwarded.extend(args);
        self.call_method(receiver, base, forwarded)
    }

    pub(super) fn dynamic_kind_function(
        &mut self,
        kind: &str,
        args: &[Value],
    ) -> Result<Value, String> {
        let mut parts = Vec::with_capacity(args.len());
        for a in args {
            parts.push(self.js_string_conversion(a)?);
        }
        let body = parts.last().cloned().unwrap_or_default();
        let params = if parts.len() > 1 {
            parts[..parts.len() - 1].join(",")
        } else {
            String::new()
        };
        let prefix = match kind {
            "Function" => "function",
            "GeneratorFunction" => "function*",
            "AsyncFunction" => "async function",
            "AsyncGeneratorFunction" => "async function*",
            _ => return Err("TypeError: unknown function kind".into()),
        };
        // The parameter and body strings must independently parse in
        // their respective grammar contexts; neither may escape its
        // delimiters and contribute tokens to the other.
        use crate::frontend::ast::{Stmt as AstStmt,Expr as AstExpr};
        let parse_function = |source:&str| -> Result<crate::frontend::ast::Program,String> {
            let p=crate::frontend::parse_script_only(source)?;
            if !matches!(p.body.as_slice(),[AstStmt::Expr(AstExpr::Function(f))] if !f.is_arrow&&f.class_expr.is_none()){
                return Err("Invalid dynamic function source".into());
            }
            Ok(p)
        };
        for source in [format!("({prefix}({params}\n) {{}})"),format!("({prefix}() {{\n{body}\n}})") ]{
            if let Err(e)=parse_function(&source){return self.raise_native_error("SyntaxError",e);}
        }
        // A Function constructor has a name property but no inner lexical
        // binding called anonymous. Use an anonymous expression, then set
        // the display name only after constructing its closure.
        let source=format!("({prefix}({params}\n) {{\n{body}\n}})");
        let program=match parse_function(&source){
            Ok(p)=>p,
            Err(e)=>return self.raise_native_error("SyntaxError",e),
        };
        let stmts = crate::reference::frontend_lower::lower_program(&program, self.heap_mut())?;
        // A dynamic constructor has the global lexical environment, never
        // the caller's local scope.
        let env = self.envs.len();
        self.envs.push(super::Env::new_fn(Some(1)));
        let prev = std::mem::replace(&mut self.current_env, env);
        let result = (|| {
            let [super::Stmt::Expr(e)] = stmts.as_slice() else {
                return Err("SyntaxError: invalid dynamic function body".into());
            };
            let f = self.eval_expr_ref(e)?;
            if let Value::Closure{func,..}=&f{
                if let Some(d)=self.fn_def_mut(*func){d.name=Some("anonymous".into());}
                // CreateDynamicFunction retains the synthesized declaration
                // spelling, even though evaluation uses an unnamed expression
                // to avoid creating an inner `anonymous` lexical binding.
                let text:std::sync::Arc<str>=format!("{prefix} anonymous({params}\n) {{\n{body}\n}}").into();
                let end=text.len();
                self.callable_source.insert(*func,crate::frontend::ast::SourceSpan{text,start:0,end});
            }else{
                return Err("SyntaxError: invalid dynamic function".into());
            }
            Ok(f)
        })();
        self.current_env = prev;
        result
    }
}
