//! Value-stack continuations shared by suspending expressions. A frame holds
//! already evaluated operands/references, so resuming cannot replay a getter,
//! call, coercion, or iterator step. Synchronous subtrees use the normal
//! interpreter and its existing fast paths. Unsupported shapes are rejected
//! by eligibility analysis rather than pretending to implement suspension.
use super::{Interpreter,Expr,Value,UnOp,BinOp,ObjectRef,ObjectProperty,ClassMemberDef};
use super::async_direct::free;

#[derive(Clone)]
enum Destination {
    Call { func:Value, recv:Option<Value>, home:Option<ObjectRef>, direct_eval:bool },
    New(Value),
    Array,
}
#[derive(Clone)]
enum Frame {
    Unary(UnOp),
    BinaryLeft(BinOp,Expr),
    BinaryRight(BinOp,Value),
    Ternary(Expr,Expr),
    MemberBase(Expr,Option<Vec<Expr>>),
    MemberKey(Value,Option<Vec<Expr>>),
    Callee(Vec<Expr>,bool,bool),
    List { dest:Destination, values:Vec<Value>, holes:Vec<usize>, rest:std::vec::IntoIter<Expr>, spread:bool },
    Assign(Expr,Option<BinOp>,Option<Value>),
    ToString,
    ObjectKey{obj:ObjectRef,prop:ObjectProperty,rest:std::vec::IntoIter<ObjectProperty>},
    ObjectValue{obj:ObjectRef,prop:ObjectProperty,rest:std::vec::IntoIter<ObjectProperty>},
    ObjectSpread{obj:ObjectRef,rest:std::vec::IntoIter<ObjectProperty>},
    /// A class expression whose heritage and/or computed keys suspend. ES
    /// ClassDefinitionEvaluation evaluates the superclass first, then every
    /// member's computed key in source order, so the frame carries the
    /// partially evaluated class: `next` is the member whose key is being
    /// evaluated, `super_done` records that the heritage value arrived (a base
    /// class starts with it set). Member bodies and field initializers are
    /// closures that run later, so they never suspend on this path.
    Class{name:Option<String>,members:Vec<ClassMemberDef>,next:usize,superclass:Option<Value>,super_done:bool,hint:Option<String>,source:Option<crate::frontend::ast::SourceSpan>},
}
#[derive(Clone,Default)]
pub(super) struct ExpressionMachine { frames:Vec<Frame> }
pub(super) enum ExpressionStep {
    Complete(Value),
    Suspend(UnOp,Value,ExpressionMachine),
}
enum Input { Eval(Expr), Value(Value) }

pub(super) fn supported(e:&Expr, generator:bool, asynchronous:bool)->bool {
    if free(e){return true;}
    let sub=|e:&Expr|supported(e,generator,asynchronous);
    match e{
        Expr::Unary{op,arg}=>match op{
            UnOp::Await=>asynchronous&&sub(arg),
            UnOp::Yield|UnOp::YieldStar=>generator&&sub(arg),
            UnOp::Delete=>false,
            _=>sub(arg),
        },
        Expr::Binary{left,right,..}|Expr::GetProp{obj:left,key:right}=>sub(left)&&sub(right),
        Expr::Ternary{cond,then,else_}=>sub(cond)&&sub(then)&&sub(else_),
        Expr::Call{callee,args}=>{
            !matches!(callee.as_ref(),Expr::Var(n) if n=="\u{fdd3}")&&sub(callee)&&args.iter().all(|a|match a{Expr::Spread{arg}=>sub(arg),_=>sub(a)})
        },
        Expr::New{callee,args}=>sub(callee)&&args.iter().all(|a|match a{Expr::Spread{arg}=>sub(arg),_=>sub(a)}),
        Expr::Array{elements}|Expr::NewArray{elements,..}=>elements.iter().all(|a|match a{Expr::Spread{arg}=>sub(arg),_=>sub(a)}),
        Expr::Object{properties}=>properties.iter().all(|p|match p{
            ObjectProperty::KeyValue{key,value,..}=>sub(key)&&sub(value),
            ObjectProperty::Getter{key,..}|ObjectProperty::Setter{key,..}=>sub(key),
            ObjectProperty::Spread{arg}=>sub(arg),
        }),
        Expr::Assign{target,value,..}=>free(target)&&matches!(target.as_ref(),Expr::Var(_)|Expr::GetProp{..}|Expr::SuperGet{..}|Expr::EnvRef{..}|Expr::WithRef{..}|Expr::SuperRef{..})&&sub(value),
        // A class definition evaluates its heritage, then each member's
        // computed key, in source order — both may suspend. Field
        // initializers are closures evaluated at construction time, so they
        // are not on this path (and a `yield` in one is a parse error anyway).
        Expr::Class{superclass,members,..}=>
            superclass.as_deref().is_none_or(sub)
            &&members.iter().all(|m|m.computed_key.as_deref().is_none_or(sub)&&m.init.as_deref().is_none_or(sub)),
        _=>false,
    }
}
fn short(op:BinOp,v:&Value,i:&Interpreter)->bool{
    match op{
        BinOp::And=>!i.to_bool(v.clone()),BinOp::Or=>i.to_bool(v.clone()),
        BinOp::NullishCoalesce=>!matches!(v,Value::Null|Value::Undefined),
        _=>false,
    }
}
/// Index of the first member whose computed key still has to be evaluated.
/// Keys already replaced by a constant (their value arrived) are skipped, so
/// this doubles as the "advance" step after a key completes.
fn next_class_key(members:&[ClassMemberDef],from:usize)->usize{
    let mut i=from;
    while i<members.len()&&members[i].computed_key.as_deref().is_none_or(free){i+=1;}
    i
}
impl ExpressionMachine {
    pub(super) fn start(i:&mut Interpreter,e:Expr)->Result<ExpressionStep,String>{
        Self::default().drive(i,Input::Eval(e))
    }
    pub(super) fn resume(self,i:&mut Interpreter,value:Value)->Result<ExpressionStep,String>{
        self.drive(i,Input::Value(value))
    }
    fn list(&mut self,i:&mut Interpreter,dest:Destination,mut values:Vec<Value>,mut holes:Vec<usize>,mut rest:std::vec::IntoIter<Expr>)->Result<Input,String>{
        while let Some(arg)=rest.next(){
            if matches!(&arg,Expr::Var(n) if n=="«array-hole»")&&matches!(&dest,Destination::Array){
                holes.push(values.len());values.push(Value::Undefined);continue;
            }
            let (e,spread)=match arg{Expr::Spread{arg}=>(*arg,true),other=>(other,false)};
            self.frames.push(Frame::List{dest,values,holes,rest,spread});
            return Ok(Input::Eval(e));
        }
        let result=match dest{
            Destination::Call{func,recv,home,direct_eval}=>{
                if direct_eval&&matches!(&func,Value::BuiltinMethod{receiver,method} if method=="eval"&&matches!(receiver.as_ref(),Value::Null)){
                    i.perform_eval(values.into_iter().next().unwrap_or(Value::Undefined),true)?
                }else{i.call_scoped_home(func,values,recv,home)?}
            },
            Destination::New(func)=>i.construct_with_new_target(func.clone(),values,func)?,
            Destination::Array=>{
                let out=i.make_array(values);
                if let Value::Object(o)=out{
                    if !holes.is_empty(){i.array_holes.insert(o.0,holes.into_iter().collect());}
                    Value::Object(o)
                }else{out}
            }
        };
        Ok(Input::Value(result))
    }
    fn object_list(&mut self,i:&mut Interpreter,obj:ObjectRef,mut rest:std::vec::IntoIter<ObjectProperty>)->Result<Input,String>{
        while let Some(prop)=rest.next(){
            match &prop{
                ObjectProperty::Spread{arg} if !free(arg)=>{
                    let e=(**arg).clone();self.frames.push(Frame::ObjectSpread{obj,rest});return Ok(Input::Eval(e));
                }
                ObjectProperty::KeyValue{key,computed:true,..}|ObjectProperty::Getter{key,computed:true,..}|ObjectProperty::Setter{key,computed:true,..} if !free(key)=>{
                    let e=key.clone();self.frames.push(Frame::ObjectKey{obj,prop,rest});return Ok(Input::Eval(e));
                }
                ObjectProperty::KeyValue{key,value,computed,..} if !free(value)=>{
                    let mut prop=prop.clone();
                    let e=value.clone();
                    if *computed{
                        let k=i.eval_expr(key.clone())?;let k=i.prop_key_value(&k)?;
                        if let ObjectProperty::KeyValue{key,..}=&mut prop{*key=Expr::Const(k);}
                    }
                    self.frames.push(Frame::ObjectValue{obj,prop,rest});return Ok(Input::Eval(e));
                }
                _=>i.eval_object_property(obj,prop)?,
            }
        }
        Ok(Input::Value(Value::Object(obj)))
    }
    fn drive(mut self,i:&mut Interpreter,mut input:Input)->Result<ExpressionStep,String>{
        loop{
            input=match input{
                Input::Eval(e) if free(&e)=>Input::Value(i.eval_expr(e)?),
                Input::Eval(e)=>match e{
                    Expr::Unary{op,arg}=>{self.frames.push(Frame::Unary(op));Input::Eval(*arg)},
                    Expr::Binary{op,left,right}=>{self.frames.push(Frame::BinaryLeft(op,*right));Input::Eval(*left)},
                    Expr::Ternary{cond,then,else_}=>{self.frames.push(Frame::Ternary(*then,*else_));Input::Eval(*cond)},
                    Expr::GetProp{obj,key}=>{self.frames.push(Frame::MemberBase(*key,None));Input::Eval(*obj)},
                    Expr::Call{callee,args}=>{
                        match *callee{
                            Expr::GetProp{obj,key}=>{self.frames.push(Frame::MemberBase(*key,Some(args)));Input::Eval(*obj)},
                            Expr::Var(ref n) if n=="\u{fdd2}"=>{
                                if args.len()!=1{return Err("TypeError: invalid template substitution".into());}
                                self.frames.push(Frame::ToString);Input::Eval(args.into_iter().next().unwrap())
                            },
                            callee=>{
                                let direct=matches!(&callee,Expr::Var(n) if n=="eval");
                                self.frames.push(Frame::Callee(args,false,direct));Input::Eval(callee)
                            }
                        }
                    },
                    Expr::New{callee,args}=>{self.frames.push(Frame::Callee(args,true,false));Input::Eval(*callee)},
                    Expr::Array{elements}|Expr::NewArray{elements,..}=>self.list(i,Destination::Array,Vec::new(),Vec::new(),elements.into_iter())?,
                    Expr::Object{properties}=>{
                        let shape=i.heap.create_shape("Object".into(),vec![],vec![],0,crate::ir::types::ElemKind::PackedObject);
                        let obj=i.heap.allocate(shape,0);let proto=i.object_prototype();
                        crate::vm::helpers::set_proto_link(i.heap.get_mut(obj),Some(proto));
                        self.object_list(i,obj,properties.into_iter())?
                    }
                    Expr::Assign{target,op,value}=>{
                        let mut target=i.prepare_assignment_target(*target)?;
                        let prior=if let Some(op)=op{
                            i.normalize_reference_key(&mut target)?;
                            Some(i.eval_expr(target.clone())?)
                        }else{None};
                        if let (Some(op),Some(v))=(op,prior.as_ref()){
                            if short(op,v,i){input=Input::Value(v.clone());continue;}
                        }
                        self.frames.push(Frame::Assign(target,op,prior));Input::Eval(*value)
                    },
                    // Heritage first, then each computed key in source order.
                    // The evaluated values are substituted back as constants
                    // so `eval_class` sees an ordinary class expression.
                    Expr::Class{name,superclass,members,source}=>{
                        // The NamedEvaluation hint belongs to *this* class,
                        // so take it out of the interpreter before the
                        // heritage and computed keys run (any of them may
                        // itself be an anonymous class) and put it back for
                        // the final `eval_class`.
                        let hint=i.class_name_hint.take();
                        let next=next_class_key(&members,0);
                        if let Some(e)=superclass{
                            self.frames.push(Frame::Class{name,members,next,superclass:None,super_done:false,hint,source});
                            Input::Eval(*e)
                        }else if next<members.len(){
                            let e=members[next].computed_key.as_deref().cloned().unwrap();
                            self.frames.push(Frame::Class{name,members,next,superclass:None,super_done:true,hint,source});
                            Input::Eval(e)
                        }else{
                            i.class_name_hint=hint;
                            Input::Value(i.eval_class(name,None,members,source)?)
                        }
                    },
                    _=>return Err("TypeError: unsupported suspended expression shape".into()),
                },
                Input::Value(v)=>{
                    let Some(frame)=self.frames.pop()else{return Ok(ExpressionStep::Complete(v));};
                    match frame{
                        Frame::Unary(op) if matches!(op,UnOp::Await|UnOp::Yield|UnOp::YieldStar)=>return Ok(ExpressionStep::Suspend(op,v,self)),
                        Frame::Unary(op)=>Input::Value(i.unop(op,v)?),
                        Frame::BinaryLeft(op,right)=>{
                            if short(op,&v,i){Input::Value(v)}
                            else if matches!(op,BinOp::And|BinOp::Or|BinOp::NullishCoalesce){Input::Eval(right)}
                            else{self.frames.push(Frame::BinaryRight(op,v));Input::Eval(right)}
                        },
                        Frame::BinaryRight(op,l)=>Input::Value(i.binop(op,l,v)?),
                        Frame::Ternary(yes,no)=>Input::Eval(if i.to_bool(v){yes}else{no}),
                        Frame::MemberBase(key,args)=>{self.frames.push(Frame::MemberKey(v,args));Input::Eval(key)},
                        Frame::MemberKey(base,args)=>{
                            let func=i.get_prop(base.clone(),v)?;
                            if let Some(args)=args{
                                let home=i.prop_home;
                                self.list(i,Destination::Call{func,recv:Some(base),home,direct_eval:false},Vec::new(),Vec::new(),args.into_iter())?
                            }else{Input::Value(func)}
                        },
                        Frame::Callee(args,new,direct_eval)=>{
                            let dest=if new{Destination::New(v)}else{Destination::Call{func:v,recv:None,home:None,direct_eval}};
                            self.list(i,dest,Vec::new(),Vec::new(),args.into_iter())?
                        },
                        Frame::List{dest,mut values,holes,rest,spread}=>{
                            if spread{values.extend(i.iterable_to_list(v)?);}else{values.push(v);}
                            self.list(i,dest,values,holes,rest)?
                        },
                        Frame::Assign(target,op,prior)=>{
                            let v=match op{Some(op) if !matches!(op,BinOp::And|BinOp::Or|BinOp::NullishCoalesce)=>i.binop(op,prior.unwrap(),v)?,_=>v};
                            Input::Value(i.assign_to(target,v)?)
                        },
                        Frame::ToString=>Input::Value(i.to_string_value(&v)?),
                        Frame::ObjectSpread{obj,rest}=>{
                            i.eval_object_property(obj,ObjectProperty::Spread{arg:Box::new(Expr::Const(v))})?;
                            self.object_list(i,obj,rest)?
                        }
                        Frame::ObjectKey{obj,mut prop,rest}=>{
                            let k=i.prop_key_value(&v)?;
                            match &mut prop{
                                ObjectProperty::KeyValue{key,..}|ObjectProperty::Getter{key,..}|ObjectProperty::Setter{key,..}=>*key=Expr::Const(k),
                                _=>unreachable!()
                            }
                            if let ObjectProperty::KeyValue{value,..}=&prop{
                                if !free(value){
                                    let e=value.clone();self.frames.push(Frame::ObjectValue{obj,prop,rest});
                                    input=Input::Eval(e);continue;
                                }
                            }
                            i.eval_object_property(obj,prop)?;
                            self.object_list(i,obj,rest)?
                        }
                        Frame::ObjectValue{obj,mut prop,rest}=>{
                            if let ObjectProperty::KeyValue{value,..}=&mut prop{*value=Expr::Const(v);}
                            i.eval_object_property(obj,prop)?;
                            self.object_list(i,obj,rest)?
                        }
                        Frame::Class{name,mut members,mut next,mut superclass,mut super_done,hint,source}=>{
                            if !super_done{superclass=Some(v);super_done=true;}
                            else{
                                let k=i.prop_key_value(&v)?;
                                if let Some(slot)=members.get_mut(next).and_then(|m|m.computed_key.as_mut()){*slot=Box::new(Expr::Const(k));}
                                next+=1;
                            }
                            next=next_class_key(&members,next);
                            if next<members.len(){
                                let e=members[next].computed_key.as_deref().cloned().unwrap();
                                self.frames.push(Frame::Class{name,members,next,superclass,super_done,hint,source});
                                Input::Eval(e)
                            }else{
                                let super_expr=superclass.map(|v|Box::new(Expr::Const(v)));
                                i.class_name_hint=hint;
                                Input::Value(i.eval_class(name,super_expr,members,source)?)
                            }
                        }
                    }
                }
            };
        }
    }
}
