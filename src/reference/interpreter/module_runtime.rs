//! File-backed ECMAScript module records and live import/export bindings.
//! The loader shares the interpreter's realm and Promise job queue. It never
//! substitutes a script for a module or resolves a missing module to an empty
//! namespace. Source/defer phases and full async cyclic linking remain separate.
use super::{Interpreter,Value,ObjectRef,Env,Stmt,Expr,symbol_key,well_known_symbol};
use crate::frontend::ast::{Program,ImportClause,ExportEntryAst,Declarator,VarKind};
use std::{collections::{BTreeMap,HashMap,HashSet},path::{Path,PathBuf}};

#[derive(Clone,Debug,PartialEq,Eq)]
pub(super) struct Binding { pub env:usize,pub name:String }
#[derive(Clone)]
enum Status { Linking,Linked,Evaluating,Evaluated,Failed(String,Option<Value>) }
#[derive(Clone,Copy)]
pub(super) enum ImportPhase{Evaluation,Source,Defer}
#[derive(Clone,Copy,Debug,PartialEq,Eq,Hash)]
pub(super) enum ModuleKind { JavaScript, Json, Text }
#[derive(Clone,Debug,PartialEq,Eq,Hash)]
pub(super) struct ModuleKey { path:PathBuf, kind:ModuleKind }
impl ModuleKey {
    fn js(path:PathBuf)->Self{Self{path,kind:ModuleKind::JavaScript}}
}
fn module_kind(attrs:&[(String,String)])->Result<ModuleKind,String>{
    let mut kind=ModuleKind::JavaScript;
    for (k,v) in attrs{
        kind=match (k.as_str(),v.as_str()){
            ("type","json")=>ModuleKind::Json,
            ("type","text")=>ModuleKind::Text,
            _=>return Err("TypeError: unsupported import attribute".into()),
        };
    }
    Ok(kind)
}
pub(super) struct ModuleRecord {
    env:usize, namespace:ObjectRef, status:Status,
    exports:BTreeMap<String,Binding>, deps:Vec<ModuleKey>, deferred_deps:Vec<ModuleKey>, has_tla:bool, body:Vec<Stmt>,
}
impl Interpreter {
    pub fn set_source_path(&mut self,path:&Path){
        self.source_path=Some(path.canonicalize().unwrap_or_else(|_|path.to_path_buf()));
    }
    pub(super) fn module_referrer(&self)->PathBuf{
        let mut env=Some(self.current_env);
        while let Some(i)=env{
            if let Some(p)=self.module_env_paths.get(&i){return p.clone();}
            env=self.envs[i].parent;
        }
        self.source_path.clone().unwrap_or_else(||PathBuf::from("./script.js"))
    }
    fn module_resolve_path(&mut self,base:&Path,spec:&str)->Result<PathBuf,String>{
        let path=if spec.starts_with("./")||spec.starts_with("../"){
            base.parent().unwrap_or(Path::new(".")).join(spec)
        }else if spec.starts_with("file://"){PathBuf::from(&spec[7..])}
        else if Path::new(spec).is_absolute(){PathBuf::from(spec)}
        else{return self.raise_native_error("SyntaxError",format!("unresolved module specifier {spec}"));};
        match path.canonicalize(){
            Ok(p)=>Ok(p),
            Err(_)=>self.raise_native_error("SyntaxError",format!("cannot resolve module {spec}")),
        }
    }
    pub(super) fn module_binding_value(&self,env:usize,name:&str)->Option<Value>{
        let mut b=Binding{env,name:name.into()};
        for _ in 0..256{
            if let Some(next)=self.module_imports.get(&(b.env,b.name.clone())){b=next.clone();continue;}
            return self.envs[b.env].vars.get(&b.name).cloned();
        }
        Some(Value::TdzSentinel)
    }
    pub(super) fn module_namespace_value(&mut self,o:ObjectRef,key:&str)->Option<Result<Value,String>>{
        if let Err(e)=self.module_namespace_trigger(o,Some(key)){return Some(Err(e));}
        let map=self.module_namespaces.get(&o.0)?;
        if let Some(b)=map.get(key){
            let v=self.module_binding_value(b.env,&b.name).unwrap_or(Value::TdzSentinel);
            return Some(if matches!(v,Value::TdzSentinel){self.raise_native_error("ReferenceError","module binding is uninitialized".into())}else{Ok(v)});
        }
        None
    }
    pub(super) fn module_namespace_trigger(&mut self,o:ObjectRef,key:Option<&str>)->Result<(),String>{
        let Some(path)=self.deferred_namespace_paths.get(&o.0).cloned()else{return Ok(());};
        if key.is_some_and(|k|k=="then"||k.starts_with("@@sym:")){return Ok(());}
        if matches!(self.modules[&path].status,Status::Evaluating){return Err("TypeError: deferred module is evaluating".into());}
        self.module_evaluate(&path).map(|_|())
    }
    fn module_deferred_namespace(&mut self,path:&ModuleKey)->Value{
        if let Some(o)=self.deferred_namespaces.get(path){return Value::Object(*o);}
        let mut map=self.modules[path].exports.clone();map.remove("then");
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap());
        let mut keys:Vec<String>=map.keys().cloned().collect();keys.push(tag.clone());
        let shape=self.heap.create_shape("ModuleNamespace".into(),keys.clone(),vec![],0,crate::ir::types::ElemKind::PackedObject);
        let o=self.heap.allocate(shape,keys.len());*self.heap.get_mut(o).fields.last_mut().unwrap()=Value::String("Deferred Module".into());
        for k in map.keys(){self.property_attrs.insert((o.0,k.clone()),(true,true,false));}
        self.property_attrs.insert((o.0,tag),(false,false,false));
        self.null_prototype_objects.insert(o.0);self.non_extensible.insert(o.0);
        self.module_namespaces.insert(o.0,map);self.deferred_namespaces.insert(path.clone(),o);self.deferred_namespace_paths.insert(o.0,path.clone());
        Value::Object(o)
    }
    fn module_gather_async(&mut self,path:&ModuleKey,seen:&mut HashSet<ModuleKey>)->Result<(),String>{
        if !seen.insert(path.clone()){return Ok(());}
        let r=&self.modules[path];
        if r.has_tla{self.module_evaluate(path)?;return Ok(());}
        let deps:Vec<_>=r.deps.iter().chain(&r.deferred_deps).cloned().collect();
        for dep in deps{self.module_gather_async(&dep,seen)?;}
        Ok(())
    }
    fn module_namespace_refresh(&mut self,path:&ModuleKey){
        let r=&self.modules[path];let ns=r.namespace;let map=r.exports.clone();
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap());
        let mut keys:Vec<String>=map.keys().cloned().collect();keys.push(tag.clone());
        let shape=self.heap.create_shape("ModuleNamespace".into(),keys.clone(),vec![],0,crate::ir::types::ElemKind::PackedObject);
        let obj=self.heap.get_mut(ns);obj.shape_id=shape;obj.fields=vec![Value::Undefined;keys.len()];
        *obj.fields.last_mut().unwrap()=Value::String("Module".into());
        for k in map.keys(){self.property_attrs.insert((ns.0,k.clone()),(true,true,false));}
        self.property_attrs.insert((ns.0,tag),(false,false,false));
        self.module_namespaces.insert(ns.0,map);
    }
    fn module_bind_import(&mut self,env:usize,local:String,source:&ModuleKey,imported:&str)->Result<(),String>{
        let Some(b)=self.modules[source].exports.get(imported).cloned()else{
            return self.raise_native_error("SyntaxError",format!("module does not export {imported}"));
        };
        self.envs[env].vars.insert(local.clone(),Value::TdzSentinel);
        self.envs[env].constants.insert(local.clone());
        self.module_imports.insert((env,local),b);Ok(())
    }
    fn module_bind_namespace(&mut self,env:usize,local:String,source:&ModuleKey){
        let ns=self.modules[source].namespace;
        self.envs[env].vars.insert(local.clone(),Value::Object(ns));
        self.envs[env].constants.insert(local);
    }
    fn module_link(&mut self,path:ModuleKey,program:Option<Program>)->Result<(),String>{
        if let Some(r)=self.modules.get(&path){
            if let Status::Failed(e,v)=&r.status{self.pending_exception=v.clone();return Err(e.clone());}
            return Ok(());
        }
        if path.kind!=ModuleKind::JavaScript{
            let source=std::fs::read_to_string(&path.path).map_err(|e|format!("TypeError: module read failed: {e}"))?;
            let value=match path.kind{
                ModuleKind::Json=>self.json_protocol("parse",&[Value::String(source.trim_start_matches('\u{feff}').to_string().into())])?,
                ModuleKind::Text=>Value::String(source.into()),
                ModuleKind::JavaScript=>unreachable!(),
            };
            let env=self.envs.len();self.envs.push(Env::new_fn(Some(1)));
            self.envs[env].strict=true;self.envs[env].captured=true;
            self.envs[env].vars.insert("default".into(),value);
            self.envs[env].constants.insert("default".into());
            let shape=self.heap.create_shape("ModuleNamespace".into(),vec![],vec![],0,crate::ir::types::ElemKind::PackedObject);
            let ns=self.heap.allocate(shape,0);self.null_prototype_objects.insert(ns.0);self.non_extensible.insert(ns.0);
            let exports=BTreeMap::from([("default".into(),Binding{env,name:"default".into()})]);
            self.modules.insert(path.clone(),ModuleRecord{env,namespace:ns,status:Status::Evaluated,exports,deps:vec![],deferred_deps:vec![],has_tla:false,body:vec![]});
            self.module_namespace_refresh(&path);return Ok(());
        }
        let mut program=match program{
            Some(p)=>p,
            None=>{
                let source=match std::fs::read_to_string(&path.path){
                    Ok(s)=>s,Err(e)=>return self.raise_native_error("SyntaxError",format!("module read failed: {e}")),
                };
                match crate::frontend::parse_module_program(&source){
                    Ok(p)=>p,Err(e)=>return self.raise_native_error("SyntaxError",e),
                }
            }
        };
        let info=program.module.take().unwrap_or_default();
        if let Some(i)=info.default_expr_index{
            let Some(crate::frontend::ast::Stmt::Expr(e))=program.body.get(i).cloned()else{return self.raise_native_error("SyntaxError","invalid default export".into());};
            program.body[i]=crate::frontend::ast::Stmt::VarDecl{kind:VarKind::Const,decls:vec![Declarator{name:"default".into(),init:Some(e),pattern:None}]};
        }
        let env=self.envs.len();self.envs.push(Env::new_fn(Some(1)));
        self.envs[env].strict=true;self.envs[env].captured=true;
        self.envs[env].vars.insert("this".into(),Value::Undefined);
        let meta=self.make_object_value(vec![("url".into(),Value::String(format!("file://{}",path.path.display()).into()))]);
        if let Value::Object(o)=meta{
            self.null_prototype_objects.insert(o.0);crate::vm::helpers::set_proto_link(self.heap.get_mut(o),None);
        }
        self.envs[env].vars.insert("«import.meta»".into(),meta);
        self.module_env_paths.insert(env,path.path.clone());
        let shape=self.heap.create_shape("ModuleNamespace".into(),vec![],vec![],0,crate::ir::types::ElemKind::PackedObject);
        let ns=self.heap.allocate(shape,0);self.null_prototype_objects.insert(ns.0);self.non_extensible.insert(ns.0);
        let mut exports=BTreeMap::new();
        for e in &info.exports{
            match e{
                ExportEntryAst::Local{exported,local}=>{exports.insert(exported.clone(),Binding{env,name:local.clone()});},
                ExportEntryAst::DefaultLocal(local)=>{exports.insert("default".into(),Binding{env,name:local.clone()});},
                ExportEntryAst::DefaultExpr=>{exports.insert("default".into(),Binding{env,name:"default".into()});},
                ExportEntryAst::ReExport{exported,..}=>{
                    let local=format!("«reexport»{exported}");self.envs[env].vars.insert(local.clone(),Value::TdzSentinel);
                    exports.insert(exported.clone(),Binding{env,name:local});
                },
                ExportEntryAst::Star{as_name:Some(name),..}=>{
                    let local=format!("«namespace»{name}");self.envs[env].vars.insert(local.clone(),Value::TdzSentinel);
                    exports.insert(name.clone(),Binding{env,name:local});
                },
                _=>{}
            }
        }
        self.modules.insert(path.clone(),ModuleRecord{env,namespace:ns,status:Status::Linking,exports,deps:vec![],deferred_deps:vec![],has_tla:info.has_tla,body:vec![]});
        self.module_namespace_refresh(&path);
        let result:Result<(),String>=(||{
            let stmts=crate::reference::frontend_lower::lower_program(&program,self.heap_mut())?;
            // Instantiation executes only hoisted declarations, not arbitrary
            // initializers. Lowering places these before executable statements.
            let mut nfunc=program.body.iter().filter(|s|matches!(s,crate::frontend::ast::Stmt::Function(_))).count();
            let mut rest=Vec::new();
            let old=std::mem::replace(&mut self.current_env,env);
            let inst=(||{
                let mut prefix=true;
                for s in stmts{
                    let hoist=prefix&&(matches!(s,Stmt::UseStrict|Stmt::VarHoist{..}|Stmt::LexicalHoist{..})||
                        (nfunc>0&&matches!(s,Stmt::Let{init:Expr::FunctionEx{..},..})));
                    if hoist{
                        if matches!(s,Stmt::Let{..}){nfunc-=1;}
                        self.exec_stmt(s)?;
                    }else{prefix=false;rest.push(s);}
                }
                Ok::<(),String>(())
            })();
            self.current_env=old;inst?;
            let mut deps=Vec::new();
            let mut deferred_deps=Vec::new();
            let mut resolved=HashMap::new();
            for (source,attributes) in info.imports.iter().map(|i|(&i.source,&i.attributes)).chain(info.exports.iter().filter_map(|e|match e{
                ExportEntryAst::ReExport{source,attributes,..}|ExportEntryAst::Star{source,attributes,..}=>Some((source,attributes)),_=>None})){
                let kind=module_kind(attributes)?;
                let request=(source.clone(),kind);
                if resolved.contains_key(&request){continue;}
                let p=ModuleKey{path:self.module_resolve_path(&path.path,source)?,kind};self.module_link(p.clone(),None)?;
                resolved.insert(request,p);
            }
            for i in info.imports{
                let p=&resolved[&(i.source.clone(),module_kind(&i.attributes)?)];
                if matches!(i.clause,ImportClause::DeferredNamespace(_)){if !deferred_deps.contains(p){deferred_deps.push(p.clone());}}
                else if !deps.contains(p){deps.push(p.clone());}
                match i.clause{
                    ImportClause::SideEffect=>{},
                    ImportClause::Default(n)=>self.module_bind_import(env,n,p,"default")?,
                    ImportClause::Source(_)=>return Err("TypeError: source-phase ModuleSource unavailable in reference local host".into()),
                    ImportClause::Namespace(n)=>self.module_bind_namespace(env,n,p),
                    ImportClause::DeferredNamespace(n)=>{
                        let v=self.module_deferred_namespace(p);self.envs[env].vars.insert(n.clone(),v);self.envs[env].constants.insert(n);
                    },
                    ImportClause::Named(list)=>for (name,local) in list{self.module_bind_import(env,local,p,&name)?;},
                    ImportClause::DefaultAndNamed(n,list)=>{self.module_bind_import(env,n,p,"default")?;for (name,local) in list{self.module_bind_import(env,local,p,&name)?;}},
                    ImportClause::DefaultAndNamespace(n,m)=>{self.module_bind_import(env,n,p,"default")?;self.module_bind_namespace(env,m,p);}
                }
            }
            for e in &info.exports{
                if let ExportEntryAst::ReExport{source,attributes,..}|ExportEntryAst::Star{source,attributes,..}=e{
                    let p=&resolved[&(source.clone(),module_kind(attributes)?)];if !deps.contains(p){deps.push(p.clone());}
                }
            }
            let mut explicit:HashSet<String>=self.modules[&path].exports.keys().cloned().collect();
            for e in &info.exports{
                match e{
                    ExportEntryAst::ReExport{source,imported,exported,attributes}=>{
                        let Some(b)=self.modules[&resolved[&(source.clone(),module_kind(attributes)?)]].exports.get(imported).cloned()else{
                            return self.raise_native_error("SyntaxError",format!("missing export {imported}"));
                        };
                        self.module_imports.insert((env,format!("«reexport»{exported}")),b);explicit.insert(exported.clone());
                    },
                    ExportEntryAst::Star{source,as_name:Some(name),attributes}=>{
                        let local=format!("«namespace»{name}");self.module_bind_namespace(env,local.clone(),&resolved[&(source.clone(),module_kind(attributes)?)]);
                        self.modules.get_mut(&path).unwrap().exports.insert(name.clone(),Binding{env,name:local});explicit.insert(name.clone());
                    },_=>{}
                }
            }
            let mut ambiguous=HashSet::new();
            for e in info.exports{
                if let ExportEntryAst::Star{source,as_name:None,attributes}=e{
                    let names=self.modules[&resolved[&(source.clone(),module_kind(&attributes)?)]].exports.clone();
                    let exports=&mut self.modules.get_mut(&path).unwrap().exports;
                    for (name,b) in names{
                        if name=="default"||explicit.contains(&name)||ambiguous.contains(&name){continue;}
                        if exports.get(&name).is_some_and(|old|old!=&b){exports.remove(&name);ambiguous.insert(name);}
                        else{exports.insert(name,b);}
                    }
                }
            }
            let r=self.modules.get_mut(&path).unwrap();r.deps=deps;r.deferred_deps=deferred_deps;r.body=rest;r.status=Status::Linked;
            self.module_namespace_refresh(&path);Ok(())
        })();
        if let Err(e)=&result{self.modules.get_mut(&path).unwrap().status=Status::Failed(e.clone(),self.pending_exception.clone());}
        result
    }
    fn module_validate_exports(&mut self,path:&ModuleKey,visited:&mut HashSet<ModuleKey>)->Result<(),String>{
        if !visited.insert(path.clone()){return Ok(());}
        let r=&self.modules[path];
        let bindings:Vec<_>=r.exports.values().cloned().collect();
        let deps:Vec<_>=r.deps.iter().chain(&r.deferred_deps).cloned().collect();
        for mut b in bindings{
            let mut seen=HashSet::new();
            loop{
                if !seen.insert((b.env,b.name.clone())){return self.raise_native_error("SyntaxError","circular export has no resolution".into());}
                if let Some(next)=self.module_imports.get(&(b.env,b.name.clone())){b=next.clone();continue;}
                if !self.envs[b.env].vars.contains_key(&b.name){return self.raise_native_error("SyntaxError","missing export binding".into());}
                break;
            }
        }
        for dep in deps{self.module_validate_exports(&dep,visited)?;}
        Ok(())
    }
    fn module_evaluate(&mut self,path:&ModuleKey)->Result<Value,String>{
        let r=&self.modules[path];let ns=Value::Object(r.namespace);
        match &r.status{
            Status::Evaluated|Status::Evaluating=>return Ok(ns),
            Status::Failed(e,v)=>{self.pending_exception=v.clone();return Err(e.clone());},
            Status::Linking=>return Err("TypeError: module is not linked".into()),
            Status::Linked=>{}
        }
        let (env,deps,deferred,body)=(r.env,r.deps.clone(),r.deferred_deps.clone(),r.body.clone());
        self.modules.get_mut(path).unwrap().status=Status::Evaluating;
        let result:Result<Value,String>=(||{
            for dep in deps{self.module_evaluate(&dep)?;}
            for dep in deferred{self.module_gather_async(&dep,&mut HashSet::new())?;}
            let old=std::mem::replace(&mut self.current_env,env);
            let result=(||{for s in body{self.exec_stmt(s)?;}Ok::<(),String>(())})();
            self.current_env=old;
            // Top-level `using`/`await using` in a module: dispose the
            // module environment's resources when evaluation completes.
            let result=self.dispose_env(env,result.map(|()|super::ExecResult::Value(Value::Undefined)));
            match result?{
                super::ExecResult::Throw(v)=>{let msg=self.uncaught_err(&v);self.pending_exception=Some(v);Err(msg)}
                _=>Ok(ns),
            }
        })();
        self.modules.get_mut(path).unwrap().status=match &result{
            Ok(_)=>Status::Evaluated,Err(e)=>Status::Failed(e.clone(),self.pending_exception.clone())
        };result
    }
    pub(super) fn module_top_level(&self)->bool{
        let mut env=Some(self.current_env);
        while let Some(i)=env{
            if self.module_env_paths.contains_key(&i){return true;}
            if self.envs[i].is_fn{return false;}
            env=self.envs[i].parent;
        }
        false
    }
    pub(super) fn module_await(&mut self,v:Value)->Result<Value,String>{
        let ctor=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Promise".into()};
        let p=self.promise_resolve_constructor(ctor,v)?;
        let Value::Object(o)=p else{return Err("TypeError: invalid module await promise".into());};
        self.promise_drain_jobs()?;
        self.unhandled_rejections.remove(&o.0);
        let fields=&self.heap.get(o).fields;
        let value=fields.get(1).cloned().unwrap_or(Value::Undefined);
        match fields.first(){
            Some(Value::String(state)) if state=="fulfilled"=>Ok(value),
            Some(Value::String(state)) if state=="rejected"=>{let msg=self.uncaught_err(&value);self.pending_exception=Some(value);Err(msg)},
            _=>Err("TypeError: module await remains pending".into())
        }
    }
    #[cfg(feature="test262-audit")]
    pub(super) fn audit_module_link(&mut self,program:&Program)->Result<(),String>{
        let path=ModuleKey::js(self.module_referrer());
        self.module_link(path.clone(),Some(program.clone()))?;
        self.module_validate_exports(&path,&mut HashSet::new())
    }
    #[cfg(feature="test262-audit")]
    pub(super) fn audit_module_evaluate(&mut self)->Result<Value,String>{
        let path=ModuleKey::js(self.module_referrer());
        let value=self.module_evaluate(&path)?;
        self.promise_drain_jobs()?;
        self.promise_host_checkpoint()?;
        Ok(value)
    }
    pub(super) fn module_entry(&mut self,program:&Program)->Result<Value,String>{
        let path=ModuleKey::js(self.module_referrer());
        self.module_link(path.clone(),Some(program.clone()))?;
        self.module_validate_exports(&path,&mut HashSet::new())?;
        self.module_evaluate(&path)?;
        Ok(Value::Undefined)
    }
    pub(super) fn module_import_job(&mut self,base:PathBuf,spec:String,phase:ImportPhase,kind:ModuleKind)->Result<Value,String>{
        let p=ModuleKey{path:self.module_resolve_path(&base,&spec)?,kind};
        if matches!(phase,ImportPhase::Source){
            let source=match std::fs::read_to_string(&p.path){
                Ok(s)=>s,Err(e)=>return self.raise_native_error("SyntaxError",format!("module read failed: {e}")),
            };
            if let Err(e)=crate::frontend::parse_module_program(&source){
                return self.raise_native_error("SyntaxError",e);
            }
            return self.raise_native_error("SyntaxError","source text module has no source-phase object".into());
        }
        self.module_link(p.clone(),None)?;
        self.module_validate_exports(&p,&mut HashSet::new())?;
        if matches!(phase,ImportPhase::Defer){
            self.module_gather_async(&p,&mut HashSet::new())?;return Ok(self.module_deferred_namespace(&p));
        }
        self.module_evaluate(&p)
    }
    pub(super) fn dynamic_import(&mut self,args:Vec<Value>,phase:ImportPhase)->Result<Value,String>{
        let result=(||{
            let spec=self.js_string_conversion(args.first().unwrap_or(&Value::Undefined))?;
            let mut attributes=vec![];
            if let Some(options)=args.get(1).filter(|v|!matches!(v,Value::Undefined)){
                if !self.property_is_object(options){return Err("TypeError: import options must be object".into());}
                let attrs=self.get_prop(options.clone(),Value::String("with".into()))?;
                if !matches!(attrs,Value::Undefined){
                    if !self.property_is_object(&attrs){return Err("TypeError: import attributes must be object".into());}

                    for k in self.property_own_keys(&attrs)?{
                        if !matches!(k,Value::String(_)){continue;}
                        let Some(d)=self.property_current(&attrs,&k)?else{continue;};
                        if d.enumerable!=Some(true){continue;}
                        let v=self.get_prop(attrs.clone(),k.clone())?;
                        let Value::String(name)=k else{unreachable!()};
                        let Value::String(value)=v else{return Err("TypeError: import attribute must be string".into());};
                        attributes.push((name.to_string(),value.to_string()));
                    }

                }
            }
            Ok::<(String,ModuleKind),String>((spec.to_string(),module_kind(&attributes)?))
        })();
        match result{
            Ok((spec,kind))=>{let base=self.module_referrer();Ok(self.promise_enqueue_module(base,spec,phase,kind))},
            Err(e)=>Ok(self.promise_from_completion(Err(e))),
        }
    }
}
