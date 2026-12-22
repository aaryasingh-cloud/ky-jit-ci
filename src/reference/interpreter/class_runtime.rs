//! Class elements are evaluated in the class lexical environment. Private
//! names have per-evaluation identities and are never ordinary properties.
use super::{ClassMemberKind,ClassMemberDef,Expr,Interpreter,ObjectRef,Value,Env};
use super::property_ops::PropertyDesc;

#[derive(Clone)]
pub(super) enum PrivateElement {
    Field(Value),
    Method(Value),
    Accessor{get:Option<Value>,set:Option<Value>},
}
#[derive(Clone)]
pub(super) struct ClassField {
    pub key: Value,
    pub init: Option<Box<Expr>>,
    pub name: String,
}
#[derive(Default)]
pub(super) struct ClassElements {
    pub env:usize,
    pub prototype:Option<ObjectRef>,
    pub fields:Vec<ClassField>,
    pub methods:Vec<(u64,PrivateElement)>,
}
impl Interpreter {
    pub(super) fn private_get(&mut self,receiver:Value,id:u64)->Result<Value,String>{
        let element=self.private_elements.get(&id).and_then(|es|es.iter().find(|(r,_)|self.same_value(r,&receiver))).map(|(_,e)|e.clone()).ok_or("TypeError: private element is not present")?;
        match element{
            PrivateElement::Field(v)|PrivateElement::Method(v)=>Ok(v),
            PrivateElement::Accessor{get:Some(f),..}=>self.call_scoped(f,vec![],Some(receiver)),
            _=>Err("TypeError: private accessor has no getter".into())
        }
    }
    pub(super) fn private_set(&mut self,receiver:Value,id:u64,value:Value)->Result<Value,String>{
        let idx=self.private_elements.get(&id).and_then(|es|es.iter().position(|(r,_)|self.same_value(r,&receiver))).ok_or("TypeError: private element is not present")?;
        let e=self.private_elements[&id][idx].1.clone();
        match e{
            PrivateElement::Field(_)=>{self.private_elements.get_mut(&id).unwrap()[idx].1=PrivateElement::Field(value.clone());},
            PrivateElement::Accessor{set:Some(f),..}=>{self.call_scoped(f,vec![value.clone()],Some(receiver))?;},
            _=>return Err("TypeError: private element is not writable".into())
        }
        Ok(value)
    }
    pub(super) fn private_has(&self,receiver:&Value,id:u64)->bool{
        self.private_elements.get(&id).is_some_and(|es|es.iter().any(|(r,_)|self.same_value(r,receiver)))
    }
    pub(super) fn private_add(&mut self,receiver:Value,id:u64,element:PrivateElement)->Result<(),String>{
        // ES AddPrivateElement: the receiver must be an object that does not
        // already hold this element and is still extensible — adding a
        // private field to a sealed/frozen object is a TypeError (node:
        // `class B extends A { #x; constructor(){ super(); } }` with a
        // non-extensible base throws when the field is installed).
        if !self.property_is_object(&receiver)||self.private_has(&receiver,id)||!self.property_is_extensible(&receiver)?{
            return Err("TypeError: cannot add private element".into());
        }
        self.private_elements.entry(id).or_default().push((receiver,element));Ok(())
    }
    pub(super) fn class_private_method(list:&mut Vec<(u64,PrivateElement)>,id:u64,kind:ClassMemberKind,f:Value){
        if let Some((_,PrivateElement::Accessor{get,set}))=list.iter_mut().find(|(key,_)|*key==id){
            if kind==ClassMemberKind::Getter{*get=Some(f);}else{*set=Some(f);}
        }else{
            let e=match kind{
                ClassMemberKind::Getter=>PrivateElement::Accessor{get:Some(f),set:None},
                ClassMemberKind::Setter=>PrivateElement::Accessor{get:None,set:Some(f)},
                _=>PrivateElement::Method(f),
            };
            list.push((id,e));
        }
    }
    pub(super) fn class_key(&mut self,m:&ClassMemberDef)->Result<Value,String>{
        if m.computed_key.is_none() && m.name.starts_with('#'){
            return self.lookup_var(&format!("«private»{}",m.name)).ok_or("SyntaxError: unknown private name".into());
        }
        if let Some(e)=&m.computed_key{let v=self.eval_expr((**e).clone())?;return self.prop_key_value(&v);}
        Ok(Value::String(m.name.clone().into()))
    }
    pub(super) fn class_define_method(&mut self,home:ObjectRef,key:&Value,m:&ClassMemberDef,f:Value)->Result<(),String>{
        let d=match m.kind{
            ClassMemberKind::Getter=>PropertyDesc{get:Some(f),enumerable:Some(false),configurable:Some(true),..Default::default()},
            ClassMemberKind::Setter=>PropertyDesc{set:Some(f),enumerable:Some(false),configurable:Some(true),..Default::default()},
            _=>PropertyDesc{value:Some(f),writable:Some(true),enumerable:Some(false),configurable:Some(true),..Default::default()},
        };
        if !self.property_define_normalized(&Value::Object(home),key,&d)?{return Err("TypeError: class method definition rejected".into());}
        Ok(())
    }
    pub(super) fn class_field(&mut self,receiver:Value,home:ObjectRef,env:usize,field:ClassField)->Result<(),String>{
        let inner=self.envs.len();self.envs.push(Env::new_fn(Some(env)));
        self.envs[inner].strict=true;
        self.envs[inner].vars.insert("this".into(),receiver.clone());
        self.envs[inner].vars.insert("«new.target»".into(),Value::Undefined);
        let old=std::mem::replace(&mut self.current_env,inner);
        self.home_stack.push(home);
        let result=(||{
            // An anonymous function/class expression (or one the lowering
            // named with the empty string) takes the field's name as its
            // `name` property (node: `class C { static field = function(){} }`
            // gives `C.field.name === "field"`).
            let anonymous=match field.init.as_deref(){
                Some(Expr::FunctionEx{name,..})=>name.as_deref().map_or(true,str::is_empty),
                Some(Expr::Arrow{..})=>true,
                Some(Expr::Class{name,..})=>name.as_deref().map_or(true,str::is_empty),
                _=>false,
            };
            if let Some(init)=field.init.as_deref(){self.stash_class_name(init,&field.name);}
            let v=match field.init{Some(e)=>self.eval_expr(*e)?,None=>Value::Undefined};
            if anonymous{
                self.infer_anonymous_class_name(&v,&field.name);
                if let Value::Closure{func,..}=&v{if let Some(d)=self.fn_def_mut(*func){if d.name.as_deref().map_or(true,str::is_empty){d.name=Some(field.name.clone());}}}
            }
            if let Value::Symbol(id)=field.key{
                if self.private_symbols.contains(&id){return self.private_add(receiver,id,PrivateElement::Field(v));}
            }
            let d=PropertyDesc{value:Some(v),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()};
            if !self.property_define_normalized(&receiver,&field.key,&d)?{return Err("TypeError: class field definition rejected".into());}
            Ok(())
        })();
        self.home_stack.pop();self.current_env=old;self.release_environment(inner);result
    }
    pub(super) fn initialize_class_instance(&mut self,class:ObjectRef,receiver:Value)->Result<(),String>{
        let Some(elements)=self.class_elements.get(&class.0) else{return Ok(());};
        let (env,home,fields,methods)=(elements.env,elements.prototype.unwrap(),elements.fields.clone(),elements.methods.clone());
        // InitializeInstanceElements checks extensibility once for the whole
        // private method/accessor list, before installing any method. Fields
        // still perform their own checks after evaluating their initializers.
        // The distinction is observable through a proxy's isExtensible trap.
        if !methods.is_empty(){
            if !self.property_is_object(&receiver)||!self.property_is_extensible(&receiver)?{
                return Err("TypeError: cannot add private element".into());
            }
            for (id,e) in methods{
                if self.private_has(&receiver,id){return Err("TypeError: cannot add private element".into());}
                self.private_elements.entry(id).or_default().push((receiver.clone(),e));
            }
        }
        for field in fields{self.class_field(receiver.clone(),home,env,field)?;}
        Ok(())
    }

    /// The grammar context of an `eval` parse, derived from the running
    /// execution context. Indirect eval runs in the global scope: no home
    /// object, no `new.target`, no class-initializer context, no private
    /// names. A direct eval inherits the innermost function-like
    /// environment's `«new.target»` binding: a constructor call environment
    /// (`«class»` present) allows `super.x` and, when derived, `super()`; a
    /// field-initializer / static-block / method-call environment whose
    /// parent is a class environment allows `super.x` (and is a
    /// class-initializer context for `arguments` when it has no own
    /// `arguments` binding, i.e. it is not a method call); an object-literal
    /// method is recognized by its home object on the `home_stack`. Private
    /// names are collected from the whole environment chain.
    pub(super) fn eval_parse_context(&self,direct:bool)->crate::frontend::EvalParseContext{
        use crate::frontend::EvalParseContext;
        if !direct{
            return EvalParseContext{super_kind:0,class_init:false,new_target_ok:false,private_names:Vec::new()};
        }
        let mut private_names:Vec<String>=Vec::new();
        let mut e=Some(self.current_env);
        while let Some(i)=e{
            for k in self.envs[i].vars.keys(){
                if let Some(n)=k.strip_prefix("«private»"){
                    if !private_names.iter().any(|p|p==n){private_names.push(n.to_string());}
                }
            }
            e=self.envs[i].parent;
        }
        let class_envs:std::collections::HashSet<usize>=self.class_elements.values().map(|c|c.env).collect();
        let mut super_kind=0u8;
        let mut class_init=false;
        let mut new_target_ok=false;
        let mut e=Some(self.current_env);
        while let Some(i)=e{
            if self.envs[i].vars.contains_key("«new.target»"){
                new_target_ok=true;
                if self.envs[i].vars.contains_key("«class»"){
                    // Constructor call environment: `super()` is legal only
                    // in a derived constructor («derived_this_pending»).
                    super_kind=if self.envs[i].vars.contains_key("«derived_this_pending»"){2}else{1};
                }else if self.envs[i].parent.is_some_and(|p|class_envs.contains(&p)){
                    // Field initializer, static block, or class-method call
                    // (the method's call environment sits directly on the
                    // class environment). Method calls get an `arguments`
                    // binding; field/static environments do not.
                    super_kind=1;
                    class_init=self.envs[i].lazy_arguments.is_none();
                }else if !self.home_stack.is_empty()
                    && !self.envs[i].parent.is_some_and(|mut p| loop {
                        if self.envs[p].vars.contains_key("«new.target»") { break true; }
                        match self.envs[p].parent { Some(q) => p = q, None => break false, }
                    })
                {
                    // Object-literal method called directly: the home object
                    // on the stack belongs to this call, and no enclosing
                    // function environment (which would carry «new.target»)
                    // sits above it. A plain function nested inside a method
                    // has the method's call environment among its ancestors
                    // and gets no home of its own: node rejects `super` in a
                    // direct eval there (superPropEvalInsideNested).
                    super_kind=1;
                }
                break;
            }
            e=self.envs[i].parent;
        }
        EvalParseContext{super_kind,class_init,new_target_ok,private_names}
    }
}
