//! Bound function exotic slots, without evaluating synthetic JS wrappers.
use super::{Interpreter,Value,FnDef,Stmt};
#[derive(Clone)]
pub(super) struct BoundFunction {
    pub(super) target:Value,
    pub(super) receiver:Value,
    pub(super) args:Vec<Value>,
}
impl Interpreter {
    pub(super) fn bind_function(&mut self,target:Value,receiver:Value,args:Vec<Value>)->Result<Value,String>{
        if !self.is_callable(&target){return Err("TypeError: bind target is not callable".into());}
        let prototype=self.property_get_prototype(&target)?;
        let length_key=Value::String("length".into());
        let n=if self.property_current(&target,&length_key)?.is_some(){
            match self.get_prop(target.clone(),length_key)?{
                Value::Number(n)|Value::Float(n)=>n,
                Value::Int(n)=>n as f64,
                _=>0.0
            }
        }else{0.0};
        let length=(n.trunc()-args.len() as f64).max(0.0);
        let name=match self.get_prop(target.clone(),Value::String("name".into()))?{Value::String(s)=>s,_=>String::new().into()};
        let func=self.functions.len();let env=self.current_env;
        self.functions.push(std::sync::Arc::new(FnDef{params:vec![],body:Stmt::Block(vec![]),name:None,is_generator:false,is_async:false,is_arrow:false,expr_body:false,strict:true}));
        self.bound_functions.insert(func,BoundFunction{target,receiver,args});
        self.fn_prototypes.insert((func,env),prototype);
        let props=self.fn_props.entry((func,env)).or_default();
        props.insert("name".into(),Value::String(format!("bound {name}").into()));
        props.insert("length".into(),Value::Number(length));
        Ok(Value::Closure{func,env})
    }
}
