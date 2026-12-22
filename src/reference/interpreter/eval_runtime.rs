//! Direct/indirect eval execution environments. Dynamic source is parsed
//! before creating bindings; the lexical record is private to each eval.
use super::{Interpreter, Value, Env, Stmt};
use crate::frontend::ast as fast;
use std::collections::HashSet;

// Annex B.3.2: sloppy block functions acquire a variable binding when
// replacing the declaration by var would not cross an intervening lexical
// declaration. Keep the block function lexical, and copy the value into
// the var record at the declaration's original evaluation point.
fn add_lexical_names(list: &[fast::Stmt], names: &mut HashSet<String>) {
    for st in list {
        match st {
            fast::Stmt::VarDecl { kind, decls } if *kind != fast::VarKind::Var => {
                for d in decls {
                    if let Some(p) = &d.pattern {
                        let mut ns=Vec::new(); p.bound_names(&mut ns); names.extend(ns);
                    } else { names.insert(d.name.clone()); }
                }
            }
            fast::Stmt::Class(c) => { names.insert(c.name.clone()); }
            _ => {}
        }
    }
}

pub(crate) fn annex_b_list(list: &mut Vec<fast::Stmt>, blocked: &HashSet<String>, nested: bool) {
    let mut local=blocked.clone();
    add_lexical_names(list,&mut local);
    let mut out=Vec::with_capacity(list.len());
    for mut st in std::mem::take(list) {
        annex_b_walk(&mut st,&local);
        let name=match &st {
            fast::Stmt::Function(f) if nested && !f.name.starts_with('«') && !local.contains(&f.name) => Some(f.name.clone()),
            _ => None,
        };
        out.push(st);
        if let Some(name)=name {
            out.push(fast::Stmt::VarDecl{kind:fast::VarKind::Var,decls:vec![fast::Declarator{name:name.clone(),init:Some(fast::Expr::Var(name)),pattern:None}]});
        }
    }
    *list=out;
}

fn annex_b_branch(st: &mut fast::Stmt, blocked: &HashSet<String>) {
    if matches!(st,fast::Stmt::Function(_)) {
        let mut list=vec![std::mem::replace(st,fast::Stmt::Empty)];
        annex_b_list(&mut list,blocked,true);
        *st=fast::Stmt::Block(list);
    } else { annex_b_walk(st,blocked); }
}

fn annex_b_walk(st:&mut fast::Stmt,blocked:&HashSet<String>) {
    use fast::Stmt::*;
    match st {
        Block(list)=>annex_b_list(list,blocked,true),
        If{then,else_,..}=>{
            annex_b_branch(then,blocked);
            if let Some(s)=else_{annex_b_branch(s,blocked);}
        }
        Switch{cases,..}=>{
            let mut local=blocked.clone();
            for case in cases.iter(){add_lexical_names(&case.body,&mut local);}
            for case in cases{annex_b_list(&mut case.body,&local,true);}
        }
        For{init,body,..}=>{
            let mut local=blocked.clone();
            if let fast::ForInit::Var{kind,decls}=init {
                if *kind!=fast::VarKind::Var {
                    for d in decls {
                        if let Some(p)=&d.pattern{let mut ns=Vec::new();p.bound_names(&mut ns);local.extend(ns);}
                        else{local.insert(d.name.clone());}
                    }
                }
            }
            annex_b_walk(body,&local);
        }
        ForIn{binding,body,..}|ForOf{binding,body,..}=>{
            let mut local=blocked.clone();
            match binding{
                fast::ForBinding::Decl(k,n) if *k!=fast::VarKind::Var=>{local.insert(n.clone());}
                fast::ForBinding::PatternDecl(k,p) if *k!=fast::VarKind::Var=>{let mut ns=Vec::new();p.bound_names(&mut ns);local.extend(ns);}
                _=>{}
            }
            annex_b_walk(body,&local);
        }
        While{body,..}|DoWhile{body,..}|With{body,..}=>annex_b_walk(body,blocked),
        Try{body,catch,finally}=>{
            annex_b_walk(body,blocked);
            if let Some(c)=catch {
                // Annex B permits var bindings to cross a simple catch
                // parameter. Destructuring catches are lowered to lexical
                // declarations in the catch body and remain blocked there.
                annex_b_walk(&mut c.body,blocked);
            }
            if let Some(f)=finally{annex_b_walk(f,blocked);}
        }
        _=>{}
    }
}


impl Interpreter {
    pub(super) fn perform_eval(&mut self, input: Value, direct: bool) -> Result<Value,String> {
        let (source,raw_surrogate_base)=match input{
            Value::String(s)=>(s,None),
            Value::Utf16String(u)=>{
                let (text,base)=crate::frontend::encode_eval_source(&u)?;
                (text.into(),Some(base))
            },
            other=>return Ok(other)
        };
        // A script made entirely of empty statements and nested empty blocks
        // has no bindings, operations or observable completion value. Parse
        // that grammar iteratively, without building a token or AST arena.
        // This also keeps very large valid no-op scripts off the Rust stack.
        let mut depth=0usize;
        let mut empty_script=true;
        for b in source.bytes(){
            match b {
                b'{' => depth+=1,
                b'}' if depth>0 => depth-=1,
                b'}' => {empty_script=false;break;}
                b';'|b' '|b'\t'|b'\r'|b'\n'|0x0b|0x0c=>{},
                _=>{empty_script=false;break;}
            }
        }
        if empty_script&&depth==0{return Ok(Value::Undefined);}

        let inherited_strict=direct&&self.strict_context();
        // Parse with inherited strictness for early errors as well as runtime
        // assignment rules. Indirect eval never inherits caller strictness.
        let text=if inherited_strict{
            if source.starts_with("#!"){
                let end=source.find(['\n','\r','\u{2028}','\u{2029}']).unwrap_or(source.len());
                format!("{}\n\"use strict\";\n{}",&source[..end],&source[end..])
            }else{format!("\"use strict\";\n{source}")}
        }else{source.to_string()};
        // Eval code is always Script goal text: no module-detection retry
        // (a top-level `using`/`await` in eval is a SyntaxError).
        let eval_ctx=self.eval_parse_context(direct);
        let mut program=match crate::frontend::parse_eval_script_encoded(&text,&eval_ctx,raw_surrogate_base){
            Ok(p)=>p,Err(e)=>return self.raise_native_error("SyntaxError",e),
        };
        // The inserted directive is only a parser-context marker; it must
        // not become the source's observable completion value.
        if inherited_strict{program.body.remove(0);}
        let strict=inherited_strict||program.body.iter().take_while(|s|matches!(s,fast::Stmt::Expr(fast::Expr::Lit(fast::Literal::Str(_))))).any(|s|matches!(s,fast::Stmt::Expr(fast::Expr::Lit(fast::Literal::Str(t))) if t=="use strict"));
        let parent=if direct{self.current_env}else{1};
        if !strict {
            let mut blocked=HashSet::new();
            let mut e=Some(parent);
            while let Some(i)=e{
                let env=&self.envs[i];
                blocked.extend(env.lexical.iter().cloned());
                if env.is_fn{break;}
                e=env.parent;
            }
            annex_b_list(&mut program.body,&blocked,false);
        }
        let mut stmts=crate::reference::frontend_lower::lower_eval_program(&program,self.heap_mut(),strict)?;
        let functions:std::collections::HashSet<String>=program.body.iter().filter_map(|s|{
            if let fast::Stmt::Function(f)=s {
                // The lowering strips parser metadata from the declaration
                // name. The suffix is the actual binding identifier.
                Some(f.name.rsplit('»').next().unwrap_or(&f.name).to_owned())
            }else{None}
        }).collect();
        // Sloppy eval's var declarations cannot cross a declarative lexical
        // binding on the way to the caller's variable environment.
        if !strict {
            let mut vars:std::collections::HashSet<String>=functions.clone();
            for st in &stmts {
                if let Stmt::VarHoist{name}=st{vars.insert(name.clone());}
            }
            let mut e=Some(parent);
            while let Some(i)=e {
                let env=&self.envs[i];
                if vars.iter().any(|n|env.lexical.contains(n)){return self.raise_native_error("SyntaxError","eval var conflicts with lexical declaration".into());}
                if env.is_fn{break;}
                e=env.parent;
            }
            if e==Some(0) {
                // Check every global declaration before creating any binding.
                let global=Value::Object(self.global_obj);
                let extensible=self.property_is_extensible(&global)?;
                let mut attrs=Vec::new();
                for name in &vars {
                    let d=self.property_current(&global,&Value::String(name.clone().into()))?;
                    if functions.contains(name) {
                        let allowed=match &d {
                            None=>extensible,
                            Some(d)=>d.configurable==Some(true)||(d.data()&&d.writable==Some(true)&&d.enumerable==Some(true)),
                        };
                        if !allowed{return Err("TypeError: cannot declare global function".into());}
                        if d.as_ref().map_or(true,|d|d.configurable==Some(true)){
                            attrs.push(name.clone());
                        }
                    } else if d.is_none(){
                        if !extensible{return Err("TypeError: cannot declare global variable".into());}
                        attrs.push(name.clone());
                    }
                }
                for name in attrs {
                    if functions.contains(&name){
                        // Configurable old accessor/data properties become
                        // data properties before eval function initialization.
                        let desc=super::property_ops::PropertyDesc{value:Some(Value::Undefined),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()};
                        if !self.property_define_normalized(&global,&Value::String(name.into()),&desc)?{return Err("TypeError: cannot declare global function".into());}
                    }else{
                        self.property_attrs.insert((self.global_obj.0,name),(true,true,true));
                    }
                }
            }
        }
        // Top-level eval functions are variable declarations, not block
        // lexical functions. Their closures capture the eval lexical record.
        for st in &mut stmts {
            if let Stmt::Let{name,init}=st {
                if functions.contains(name) {
                    *st=Stmt::Var{name:name.clone(),init:init.clone()};
                }
            }
        }
        let env=self.envs.len();
        self.envs.push(if strict{Env::new_fn(Some(parent))}else{Env::new(Some(parent))});
        self.envs[env].strict=strict;
        self.envs[env].eval_boundary=true;
        let previous=std::mem::replace(&mut self.current_env,env);
        let result=(||{
            let mut last=Value::Undefined;
            for st in stmts{
                let empty=matches!(&st,Stmt::UseStrict|Stmt::VarHoist{..}|Stmt::LexicalHoist{..}|Stmt::Let{..}|Stmt::Var{..}|Stmt::VarDestructure{..}|Stmt::LetDestructure{..})||super::Interpreter::stmt_empty_completion(&st);
                let v=self.exec_stmt(st)?;
                if !empty{last=v;}
            }
            Ok(last)
        })();
        self.current_env=previous;
        self.release_environment(env);
        result
    }
}
