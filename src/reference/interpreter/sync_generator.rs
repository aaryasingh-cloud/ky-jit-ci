//! Resumable synchronous generators for statement-position yield and yield*.
//! Ordinary functions keep their existing execution path. Nested expression
//! suspension is deliberately excluded until expression continuations exist.
//! A destructuring assignment whose target hides a `yield` (`[o[yield]] = v`,
//! `[a = yield] = v`, `for ([a = yield] of v)`) is the one exception: it is
//! driven by `Destr`, which steps the iterator one element at a time so the
//! machine suspends exactly where the spec evaluates the key or the default.
use super::{Interpreter,Value,Stmt,Expr,UnOp,ExecResult,Env,ObjectRef,ForOfTarget,ObjectProperty,DestructurePattern,ARRAY_ELEM_CAP};
use super::iterator_protocols::IteratorRecord;
#[derive(Clone)]
enum Resume{Expr,Return,Let(String),Var(String),Assign(String),LetPattern(DestructurePattern),VarPattern(DestructurePattern),Throw,Condition(Box<Stmt>,Option<Box<Stmt>>),Nested{machine:super::suspend_expr::ExpressionMachine,finish:Box<Resume>},ForOfBody(Box<Stmt>),Chain{target:Expr,then:Box<Resume>}}
enum Frame{
    Exec(Stmt),Seq(std::vec::IntoIter<Stmt>),Scope(usize,usize),DisposeScope(usize,usize),
    Try(Option<(Option<String>,Stmt)>,Option<Stmt>),AfterCatch(Option<Stmt>),Finally(ExecResult),
    While(Expr,Box<Stmt>),ForOf(IteratorRecord,ForOfTarget,Box<Stmt>),
    For{label:Option<String>,cond:Option<Expr>,update:Option<Expr>,body:Box<Stmt>,outer:Option<usize>,first:bool},
    /// `for (<array pattern> of it)` where the pattern hides a `yield`.
    ForOfDestr(IteratorRecord,ForOfTarget,Box<Stmt>),
    Pattern(PatternMachine<Resume>),
}
pub(super) struct SyncGenerator{env:usize,home:Option<ObjectRef>,frames:Vec<Frame>,resume:Option<Resume>,delegate:Option<(IteratorRecord,Resume)>,started:bool,completed:bool}
fn normal()->ExecResult{ExecResult::Value(Value::Undefined)}
fn no_yield(e:&Expr)->bool{
    match e{
        Expr::Unary{op:UnOp::Yield|UnOp::YieldStar,..}=>false,
        Expr::Unary{arg,..}|Expr::Spread{arg}|Expr::Update{arg,..}=>no_yield(arg),
        Expr::Binary{left,right,..}|Expr::GetProp{obj:left,key:right}|Expr::Assign{target:left,value:right,..}=>no_yield(left)&&no_yield(right),
        Expr::SetProp{obj,key,value}=>no_yield(obj)&&no_yield(key)&&no_yield(value),
        Expr::Call{callee,args}|Expr::New{callee,args}=>no_yield(callee)&&args.iter().all(no_yield),
        Expr::NewObject{fields,..}=>fields.iter().all(|(_,v)|no_yield(v)),
        Expr::NewArray{elements,..}|Expr::Array{elements}|Expr::Template{parts:elements}|Expr::SuperCall{args:elements}=>elements.iter().all(no_yield),
        Expr::Ternary{cond,then,else_}=>no_yield(cond)&&no_yield(then)&&no_yield(else_),
        Expr::SuperGet{key}=>no_yield(key),
        Expr::SuperMethodCall{key,args}=>no_yield(key)&&args.iter().all(no_yield),
        Expr::Object{properties}=>properties.iter().all(|p|match p{ObjectProperty::KeyValue{key,value,..}=>no_yield(key)&&no_yield(value),ObjectProperty::Getter{key,..}|ObjectProperty::Setter{key,..}=>no_yield(key),ObjectProperty::Spread{arg}=>no_yield(arg)}),
        Expr::Class{superclass,members,..}=>superclass.as_deref().is_none_or(no_yield)&&members.iter().all(|m|m.computed_key.as_deref().is_none_or(no_yield)&&m.init.as_deref().is_none_or(no_yield)),
        _=>true
    }
}
fn pattern_safe(p:&DestructurePattern)->bool{
    match p{
        DestructurePattern::Identifier(_)=>true,
        DestructurePattern::Array{elements,rest}=>elements.iter().all(|e|pattern_safe(&e.pattern)&&e.default.as_ref().is_none_or(no_yield))&&rest.as_deref().is_none_or(pattern_safe),
        DestructurePattern::Object{properties,..}=>properties.iter().all(|p|pattern_safe(&p.pattern)&&p.default.as_ref().is_none_or(no_yield)&&p.computed_key.as_ref().is_none_or(no_yield))
    }
}
fn direct(e:&Expr)->bool{super::suspend_expr::supported(e,true,false)}
/// `x = yield v` / `x = yield* v` whose target is a plain variable. The target
/// reference is just a binding, so the machine may suspend at the yield and
/// perform the store on resume without re-evaluating the target. Anything else
/// (member targets, compound operators) keeps the eager path.
fn assign_yield(e:&Expr)->bool{
    match e{
        Expr::Assign{target,op:None,value}=>matches!(target.as_ref(),Expr::Var(_))&&matches!(value.as_ref(),Expr::Unary{op:UnOp::Yield|UnOp::YieldStar,arg} if no_yield(arg)),
        _=>false
    }
}
/// Pattern references can suspend in nested arrays, object properties,
/// computed keys, reference bases and defaults. No binding is performed
/// until its own reference and source value are available.
fn pattern_ref(e:&Expr,g:bool,a:bool)->bool{
    let direct=|e:&Expr|super::suspend_expr::supported(e,g,a);
    match e{
        Expr::Var(_)|Expr::EnvRef{..}|Expr::WithRef{..}|Expr::SuperRef{..}=>true,
        Expr::SuperGet{key}=>super::async_direct::free(key),
        Expr::GetProp{obj,key}=>direct(obj)&&direct(key),
        Expr::Assign{target,op:None,value}=>pattern_ref(target,g,a)&&direct(value),
        Expr::Array{elements}=>elements.iter().all(|e|match e{Expr::Spread{arg}=>pattern_ref(arg,g,a),other=>pattern_ref(other,g,a)}),
        Expr::Object{properties}=>properties.iter().all(|p|match p{
            ObjectProperty::KeyValue{key,value,..}=>direct(key)&&pattern_ref(value,g,a),
            ObjectProperty::Spread{arg}=>pattern_ref(arg,g,a),_=>false
        }),_=>false
    }
}
pub(super) fn suspending_pattern(e:&Expr,g:bool,a:bool)->bool{
    matches!(e,Expr::Array{..}|Expr::Object{..})&&!super::async_direct::free(e)&&pattern_ref(e,g,a)
}
fn destr_pattern_expr(e:&Expr)->bool{suspending_pattern(e,true,false)}
/// `[…] = rhs` whose array pattern hides a `yield`. The right-hand side must be
/// yield-free so the iterator exists before the first suspension.
fn destr_assign(e:&Expr)->bool{
    match e{
        Expr::Assign{target,op:None,value}=>destr_pattern_expr(target)&&no_yield(value),
        _=>false
    }
}
/// A reference the driver may store into once the pattern is exhausted. The
/// reference is resolved before the pattern runs (so a getter cannot move it),
/// which is why any yield-free reference is admissible.
fn chain_target(e:&Expr)->bool{
    match e{
        Expr::Var(_)|Expr::EnvRef{..}|Expr::SuperGet{..}=>true,
        Expr::GetProp{obj,key}=>no_yield(obj)&&no_yield(key),
        Expr::Assign{target,op:None,value}=>chain_target(target)&&no_yield(value),
        _=>false
    }
}
/// `lhs = […] = rhs` where the destructuring pattern hides a `yield`. The
/// outer assignment is only a store, so it can wait for the inner one.
fn chain_assign(e:&Expr)->bool{
    match e{
        Expr::Assign{target,op:None,value}=>destr_assign(value)&&no_yield(target)&&chain_target(target),
        _=>false
    }
}
/// A stack of pending binding operations. Each open iterator has exactly
/// one slot and is closed inner-to-outer when a suspension is interrupted.
pub(super) struct PatternMachine<F>{
    tasks:Vec<PatternTask>,
    pub(super) active:Vec<Option<IteratorRecord>>,
    pub(super) original:Value,
    pub(super) finish:F,
    binding:Option<bool>,
}
enum PatternSource{
    Array{slot:usize,rest:bool,hole:bool},
    Property{object:Value,key:Value},
    ObjectRest{object:Value,excluded:Vec<Value>},
}
enum PatternTask{
    Bind(Expr,Value),
    ArrayNext{slot:usize,elements:std::vec::IntoIter<Expr>},
    ObjectNext{object:Value,properties:std::vec::IntoIter<ObjectProperty>,excluded:Vec<Value>},
    ObjectKey{object:Value,properties:std::vec::IntoIter<ObjectProperty>,excluded:Vec<Value>,target:Expr},
    Prepare(Expr,PatternSource),
    RefBase{key:Expr,source:PatternSource,default:Option<Expr>},
    RefKey{base:Value,source:PatternSource,default:Option<Expr>},
    Pull{target:Expr,source:PatternSource,default:Option<Expr>},
    Default{target:Expr,infer:bool},
}
fn binding_expr(p:DestructurePattern)->Expr{
    fn defaulted(p:DestructurePattern,d:Option<Expr>)->Expr{
        let t=binding_expr(p);match d{Some(v)=>Expr::Assign{target:Box::new(t),op:None,value:Box::new(v)},None=>t}
    }
    match p{
        DestructurePattern::Identifier(n)=>Expr::Var(n),
        DestructurePattern::Array{elements,rest}=>{
            let mut elements:Vec<_>=elements.into_iter().map(|e|if e.hole{Expr::Var("«array-hole»".into())}else{defaulted(e.pattern,e.default)}).collect();
            if let Some(p)=rest{elements.push(Expr::Spread{arg:Box::new(binding_expr(*p))});}Expr::Array{elements}
        },
        DestructurePattern::Object{properties,rest}=>{
            let mut properties:Vec<_>=properties.into_iter().map(|p|{
                let computed=p.computed_key.is_some();let key=p.computed_key.unwrap_or(Expr::Const(Value::String(p.key.into())));
                ObjectProperty::KeyValue{key,value:defaulted(p.pattern,p.default),computed,shorthand:false,method:false}
            }).collect();
            if let Some(n)=rest{properties.push(ObjectProperty::Spread{arg:Box::new(Expr::Var(n))});}Expr::Object{properties}
        }
    }
}
pub(super) fn suspending_binding(p:&DestructurePattern,g:bool,a:bool)->bool{
    suspending_pattern(&binding_expr(p.clone()),g,a)
}
impl<F> PatternMachine<F>{
    pub(super) fn assignment(target:Expr,value:Value,finish:F)->Self{
        Self{tasks:vec![PatternTask::Bind(target,value.clone())],active:vec![],original:value,finish,binding:None}
    }
    pub(super) fn declaration(pattern:DestructurePattern,value:Value,var_mode:bool,finish:F)->Self{
        let mut p=Self::assignment(binding_expr(pattern),value,finish);p.binding=Some(var_mode);p
    }
}
pub(super) fn supported(s:&Stmt)->bool{
    match s{
        Stmt::Block(v)|Stmt::Seq(v)=>v.iter().all(supported),
        Stmt::Expr(e)|Stmt::Return(e)=>direct(e)||assign_yield(e)||destr_assign(e)||chain_assign(e),
        Stmt::Let{init,..}|Stmt::Var{init,..}|Stmt::AssignVar{init,..}=>direct(init)||assign_yield(init)||destr_assign(init),
        Stmt::LetDestructure{pattern,init}|Stmt::VarDestructure{pattern,init}=> (pattern_safe(pattern)||suspending_binding(pattern,true,false))&&direct(init),
        Stmt::Throw(e)=>direct(e),
        Stmt::If{cond,then,else_}=>direct(cond)&&supported(then)&&else_.as_deref().is_none_or(supported),
        Stmt::While{cond,body}|Stmt::DoWhile{cond,body}=>no_yield(cond)&&supported(body),
        Stmt::TryCatch{try_block,catch_block,finally_block,..}=>supported(try_block)&&supported(catch_block)&&finally_block.as_deref().is_none_or(supported),
        Stmt::TryFinally{try_block,finally_block}=>supported(try_block)&&supported(finally_block),
        Stmt::ForOf{is_await:false,target,iterable,body}=>no_yield(iterable)&&supported(body)&&match target{ForOfTarget::Assign(e)=>no_yield(e)||destr_pattern_expr(e),_=>true},
        Stmt::For{init,cond,update,body,..}=>init.as_deref().is_none_or(supported)&&cond.as_ref().is_none_or(no_yield)&&update.as_ref().is_none_or(no_yield)&&supported(body),
        Stmt::ForIn{..}|Stmt::ForOf{..}|Stmt::Switch{..}|Stmt::With{..}=>false,
        _=>true
    }
}
enum Step{Run(ExecResult),Yield(Value)}
impl Interpreter{
    pub(super) fn sync_generator_register(&mut self,o:ObjectRef,body:Stmt,env:usize,home:Option<ObjectRef>){
        self.capture_environment(env);
        self.sync_generators.insert(o.0,SyncGenerator{env,home,frames:vec![Frame::Exec(body)],resume:None,delegate:None,started:false,completed:false});
    }
    fn sync_reason(&mut self,e:String)->ExecResult{ExecResult::Throw(self.pending_exception.take().unwrap_or_else(||self.make_error_from_msg(&e)))}
    fn sync_completion(&mut self,r:Result<ExecResult,String>)->ExecResult{match r{Ok(v)=>v,Err(e)=>self.sync_reason(e)}}
    fn sync_resume_value(&mut self,g:&mut SyncGenerator,r:Resume,v:Value)->Step{
        let stmt=match r{
            Resume::Expr=>return Step::Run(ExecResult::Value(v)),Resume::Return=>return Step::Run(ExecResult::Return(v)),
            Resume::Throw=>return Step::Run(ExecResult::Throw(v)),
            Resume::Condition(then,else_)=>{if self.to_bool(v){g.frames.push(Frame::Exec(*then));}else if let Some(b)=else_{g.frames.push(Frame::Exec(*b));}return Step::Run(normal());},
            Resume::Nested{machine,finish}=>{let step=machine.resume(self,v);return self.sync_expression_step(g,step,*finish);},
            Resume::Let(name)=>Stmt::Let{name,init:Expr::Const(v)},Resume::Var(name)=>Stmt::Var{name,init:Expr::Const(v)},
            Resume::Assign(name)=>Stmt::AssignVar{name,init:Expr::Const(v)},
            Resume::LetPattern(pattern) if suspending_binding(&pattern,true,false)=>return self.sync_pattern_drive(g,PatternMachine::declaration(pattern,v,false,Resume::Expr),Value::Undefined),
            Resume::LetPattern(pattern)=>Stmt::LetDestructure{pattern,init:Expr::Const(v)},
            Resume::VarPattern(pattern) if suspending_binding(&pattern,true,false)=>return self.sync_pattern_drive(g,PatternMachine::declaration(pattern,v,true,Resume::Expr),Value::Undefined),
            Resume::VarPattern(pattern)=>Stmt::VarDestructure{pattern,init:Expr::Const(v)},
            Resume::Chain{target,then}=>match self.assign_to(target,v){
                Ok(r)=>return self.sync_resume_value(g,*then,r),
                Err(e)=>return Step::Run(self.sync_reason(e))
            },
            Resume::ForOfBody(body)=>{g.frames.push(Frame::Exec(*body));return Step::Run(normal());}
        };let r=self.exec_stmt_inner(&stmt);Step::Run(self.sync_completion(r))
    }
    fn sync_destr_expr(&mut self,g:&mut SyncGenerator,e:Expr,finish:Resume)->Step{
        let Expr::Assign{target,op:None,value}=e else{unreachable!()};
        let value=match self.eval_expr(*value){Ok(v)=>v,Err(e)=>return Step::Run(self.sync_reason(e))};
        self.sync_destr_start(g,*target,value,finish)
    }
    fn sync_chain_expr(&mut self,g:&mut SyncGenerator,e:Expr,then:Resume)->Step{
        let Expr::Assign{target,op:None,value}=e else{unreachable!()};
        let target=match self.prepare_assignment_target(*target){Ok(t)=>t,Err(e)=>return Step::Run(self.sync_reason(e))};
        self.sync_destr_expr(g,*value,Resume::Chain{target,then:Box::new(then)})
    }
    fn sync_destr_start(&mut self,g:&mut SyncGenerator,target:Expr,value:Value,finish:Resume)->Step{
        let p=PatternMachine::assignment(target,value,finish);
        self.sync_pattern_drive(g,p,Value::Undefined)
    }
    fn sync_pattern_close(&mut self,p:PatternMachine<Resume>,mut completion:ExecResult)->Step{
        for r in p.active.into_iter().rev().flatten(){
            let Step::Run(c)=self.sync_for_close(&r,completion) else{unreachable!()};
            completion=c;
        }
        Step::Run(completion)
    }
    fn sync_pattern_drive(&mut self,g:&mut SyncGenerator,mut p:PatternMachine<Resume>,mut input:Value)->Step{
        while let Some(task)=p.tasks.pop(){
            let v=std::mem::replace(&mut input,Value::Undefined);
            match self.sync_pattern_step(&mut p,task,v){
                Ok(Some(e)) if no_yield(&e)=>match self.eval_expr(e){
                    Ok(v)=>input=v,
                    Err(e)=>{let c=self.sync_reason(e);return self.sync_pattern_close(p,c);}
                },
                Ok(Some(e))=>{
                    g.frames.push(Frame::Pattern(p));
                    return self.sync_expression_start(g,e,Resume::Expr);
                }
                Ok(None)=>{},
                Err(e)=>{let c=self.sync_reason(e);return self.sync_pattern_close(p,c);}
            }
        }
        self.sync_resume_value(g,p.finish,p.original)
    }
    fn sync_pattern_value<F>(&mut self,p:&mut PatternMachine<F>,source:PatternSource)->Result<Value,String>{
        match source{
            PatternSource::Array{slot,rest,hole}=>{
                let Some(r)=p.active[slot].clone()else{return Ok(if rest{self.make_array(vec![])}else{Value::Undefined});};
                if rest{
                    let mut values=vec![];
                    loop{
                        match self.iterator_step(&r){
                            Ok(Some(v))=>{if values.len()>=ARRAY_ELEM_CAP{return Err("RangeError: iterator too long".into());}values.push(v);}
                            Ok(None)=>{p.active[slot]=None;break;}
                            Err(e)=>{p.active[slot]=None;return Err(e);}
                        }
                    }
                    Ok(self.make_array(values))
                }else{
                    let result=self.iterator_step_result(&r).and_then(|result|match result{
                        Some(v) if !hole=>self.get_prop(v,Value::String("value".into())).map(Some),
                        Some(_)=>Ok(Some(Value::Undefined)),
                        None=>Ok(None),
                    });
                    match result{
                        Ok(Some(v))=>Ok(v),
                        Ok(None)=>{p.active[slot]=None;Ok(Value::Undefined)}
                        Err(e)=>{p.active[slot]=None;Err(e)}
                    }
                }
            }
            PatternSource::Property{object,key}=>self.get_prop(object,key),
            PatternSource::ObjectRest{object,excluded}=>{
                let src=self.box_value(object)?;
                let result=self.make_object_value(vec![]);
                for k in self.property_own_keys(&src)?{
                    if excluded.iter().any(|x|self.same_value(x,&k)){continue;}
                    if self.property_current(&src,&k)?.is_some_and(|d|d.enumerable==Some(true)){
                        let v=self.get_prop(src.clone(),k.clone())?;
                        let desc=super::property_ops::PropertyDesc{value:Some(v),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()};
                        self.property_define_normalized(&result,&k,&desc)?;
                    }
                }
                Ok(result)
            }
        }
    }
    fn sync_pattern_step<F>(&mut self,p:&mut PatternMachine<F>,task:PatternTask,input:Value)->Result<Option<Expr>,String>{
        match task{
            PatternTask::Bind(target,v)=>match target{
                Expr::Array{elements}=>{
                    let record=self.iterator_get(v)?;
                    let slot=p.active.len();p.active.push(Some(record));
                    p.tasks.push(PatternTask::ArrayNext{slot,elements:elements.into_iter()});
                }
                Expr::Object{properties}=>{
                    if matches!(v,Value::Null|Value::Undefined){return Err("TypeError: cannot destructure null or undefined".into());}
                    p.tasks.push(PatternTask::ObjectNext{object:v,properties:properties.into_iter(),excluded:vec![]});
                }
                Expr::Var(n) if p.binding.is_some()=>self.bind_pattern_name(n,v,p.binding.unwrap())?,
                other=>{self.assign_to(other,v)?;}
            },
            PatternTask::ArrayNext{slot,mut elements}=>{
                if let Some(element)=elements.next(){
                    p.tasks.push(PatternTask::ArrayNext{slot,elements});
                    let (element,rest)=match element{Expr::Spread{arg}=>(*arg,true),e=>(e,false)};
                    let hole=!rest&&matches!(&element,Expr::Var(n) if n=="«array-hole»");
                    let source=PatternSource::Array{slot,rest,hole};
                    if hole{self.sync_pattern_value(p,source)?;}
                    else{p.tasks.push(PatternTask::Prepare(element,source));}
                }else if let Some(record)=p.active[slot].take(){self.iterator_close(&record)?;}
            }
            PatternTask::ObjectNext{object,mut properties,excluded}=>{
                match properties.next(){
                    Some(ObjectProperty::KeyValue{key,value:target,..})=>{
                        p.tasks.push(PatternTask::ObjectKey{object,properties,excluded,target});
                        return Ok(Some(key));
                    }
                    Some(ObjectProperty::Spread{arg})=>{
                        p.tasks.push(PatternTask::Prepare(*arg,PatternSource::ObjectRest{object,excluded}));
                    }
                    Some(_)=>return Err("SyntaxError: invalid object assignment pattern".into()),
                    None=>{}
                }
            }
            PatternTask::ObjectKey{object,properties,mut excluded,target}=>{
                let key=self.prop_key_value(&input)?;
                excluded.push(key.clone());
                p.tasks.push(PatternTask::ObjectNext{object:object.clone(),properties,excluded});
                p.tasks.push(PatternTask::Prepare(target,PatternSource::Property{object,key}));
            }
            PatternTask::Prepare(element,source)=>{
                let (target,default)=match element{Expr::Assign{target,op:None,value}=>(*target,Some(*value)),e=>(e,None)};
                match target{
                    t @ (Expr::Array{..}|Expr::Object{..})=>p.tasks.push(PatternTask::Pull{target:t,source,default}),
                    Expr::GetProp{obj,key} if !super::async_direct::free(&obj)||!super::async_direct::free(&key)=>{
                        p.tasks.push(PatternTask::RefBase{key:*key,source,default});return Ok(Some(*obj));
                    }
                    t=>{
                        let target=if p.binding.is_some(){t}else{self.prepare_assignment_target(t)?};
                        p.tasks.push(PatternTask::Pull{target,source,default});
                    }
                }
            }
            PatternTask::RefBase{key,source,default}=>{
                p.tasks.push(PatternTask::RefKey{base:input,source,default});return Ok(Some(key));
            }
            PatternTask::RefKey{base,source,default}=>{
                let target=Expr::GetProp{obj:Box::new(Expr::Const(base)),key:Box::new(Expr::Const(input))};
                p.tasks.push(PatternTask::Pull{target,source,default});
            }
            PatternTask::Pull{target,source,default}=>{
                let value=self.sync_pattern_value(p,source)?;
                if matches!(value,Value::Undefined){
                    if let Some(e)=default{
                        let infer=matches!(&e,Expr::FunctionEx{..}|Expr::Arrow{..}|Expr::Class{..});
                        if let Expr::Var(name)|Expr::EnvRef{name,..}=&target{self.stash_class_name(&e,name);}
                        p.tasks.push(PatternTask::Default{target,infer});
                        return Ok(Some(e));
                    }
                }
                p.tasks.push(PatternTask::Bind(target,value));
            }
            PatternTask::Default{target,infer}=>{
                if infer{
                    if let Expr::Var(name)|Expr::EnvRef{name,..}=&target{
                        self.infer_anonymous_class_name(&input,name);
                        if let Value::Closure{func,..}=&input{
                            if let Some(f)=self.fn_def_mut(*func){if f.name.is_none(){f.name=Some(name.clone());}}
                        }
                    }
                }
                p.tasks.push(PatternTask::Bind(target,input));
            }
        }
        Ok(None)
    }
    pub(super) fn pattern_next<F>(&mut self,p:&mut PatternMachine<F>,mut input:Value)->Result<Option<Expr>,String>{
        while let Some(task)=p.tasks.pop(){
            let v=std::mem::replace(&mut input,Value::Undefined);
            if let Some(e)=self.sync_pattern_step(p,task,v)?{return Ok(Some(e));}
        }
        Ok(None)
    }
    fn sync_delegate(&mut self,g:&mut SyncGenerator,record:IteratorRecord,resume:Resume,method:&str,v:Value)->Step{
        let result=(||{
            let f=if method=="next"{record.next.clone()}else{self.get_prop(record.iter.clone(),Value::String(method.into()))?};
            if matches!(f,Value::Undefined|Value::Null)&&method!="next"{
                if method=="return"{return Ok((true,v));}
                self.iterator_close(&record)?;
                return Err("TypeError: delegated iterator has no throw method".into());
            }
            let r=self.call_scoped(f,vec![v],Some(record.iter.clone()))?;
            if !self.property_is_object(&r){return Err("TypeError: iterator result must be object".into());}
            let done=self.get_prop(r.clone(),Value::String("done".into()))?;
            if !self.to_bool(done){
                // Yield the delegated *value*, not the raw IteratorResult: the
                // outer generator's own result object is built here.
                let val=self.get_prop(r,Value::String("value".into()))?;
                return Ok((false,val));
            }
            let v=self.get_prop(r,Value::String("value".into()))?;
            Ok((true,v))
        })();
        match result{
            Ok((false,r))=>{g.delegate=Some((record,resume));Step::Yield(self.make_iter_result(r,false))},
            Ok((true,v))=>if method=="return"{Step::Run(ExecResult::Return(v))}else{self.sync_resume_value(g,resume,v)},Err(e)=>Step::Run(self.sync_reason(e))
        }
    }
    fn sync_yield(&mut self,g:&mut SyncGenerator,e:Expr,r:Resume)->Step{
        let Expr::Unary{op,arg}=e else{unreachable!()};
        let v=match self.eval_expr(*arg){Ok(v)=>v,Err(e)=>return Step::Run(self.sync_reason(e))};
        if op==UnOp::YieldStar{
            let record=match self.iterator_get(v){Ok(r)=>r,Err(e)=>return Step::Run(self.sync_reason(e))};
            self.sync_delegate(g,record,r,"next",Value::Undefined)
        }else{g.resume=Some(r);Step::Yield(self.make_iter_result(v,false))}
    }
    fn sync_expression_step(&mut self,g:&mut SyncGenerator,step:Result<super::suspend_expr::ExpressionStep,String>,finish:Resume)->Step{
        use super::suspend_expr::ExpressionStep;
        match step{
            Ok(ExpressionStep::Complete(v))=>self.sync_resume_value(g,finish,v),
            Ok(ExpressionStep::Suspend(op,v,machine))=>{
                let resume=Resume::Nested{machine,finish:Box::new(finish)};
                if op==UnOp::YieldStar{
                    match self.iterator_get(v){Ok(record)=>self.sync_delegate(g,record,resume,"next",Value::Undefined),Err(e)=>Step::Run(self.sync_reason(e))}
                }else if op==UnOp::Yield{g.resume=Some(resume);Step::Yield(self.make_iter_result(v,false))}
                else{Step::Run(self.sync_reason("SyntaxError: unexpected await in synchronous generator".into()))}
            }
            Err(e)=>Step::Run(self.sync_reason(e)),
        }
    }
    fn sync_expression_start(&mut self,g:&mut SyncGenerator,e:Expr,finish:Resume)->Step{
        let step=super::suspend_expr::ExpressionMachine::start(self,e);
        self.sync_expression_step(g,step,finish)
    }
    fn sync_scope(&mut self,g:&mut SyncGenerator,env:Env){
        let outer=self.current_env;let inner=self.envs.len();self.envs.push(env);self.current_env=inner;g.frames.push(Frame::Scope(outer,inner));
    }
    fn sync_exec(&mut self,g:&mut SyncGenerator,s:Stmt)->Step{
        match s{
            Stmt::Expr(e) if destr_assign(&e)=>return self.sync_destr_expr(g,e,Resume::Expr),
            Stmt::Return(e) if destr_assign(&e)=>return self.sync_destr_expr(g,e,Resume::Return),
            Stmt::Expr(e) if chain_assign(&e)=>return self.sync_chain_expr(g,e,Resume::Expr),
            Stmt::Return(e) if chain_assign(&e)=>return self.sync_chain_expr(g,e,Resume::Return),
            Stmt::Expr(e) if !no_yield(&e)=>return self.sync_expression_start(g,e,Resume::Expr),
            Stmt::Return(e) if !no_yield(&e)=>return self.sync_expression_start(g,e,Resume::Return),
            Stmt::Throw(e) if !no_yield(&e)=>return self.sync_expression_start(g,e,Resume::Throw),
            Stmt::Let{name,init} if destr_assign(&init)=>return self.sync_destr_expr(g,init,Resume::Let(name)),
            Stmt::Var{name,init} if destr_assign(&init)=>return self.sync_destr_expr(g,init,Resume::Var(name)),
            Stmt::AssignVar{name,init} if destr_assign(&init)=>return self.sync_destr_expr(g,init,Resume::Assign(name)),
            Stmt::Let{name,init} if !no_yield(&init)=>return self.sync_expression_start(g,init,Resume::Let(name)),
            Stmt::Var{name,init} if !no_yield(&init)=>return self.sync_expression_start(g,init,Resume::Var(name)),
            Stmt::AssignVar{name,init} if !no_yield(&init)=>return self.sync_expression_start(g,init,Resume::Assign(name)),
            Stmt::LetDestructure{pattern,init} if !no_yield(&init)||suspending_binding(&pattern,true,false)=>return self.sync_expression_start(g,init,Resume::LetPattern(pattern)),
            Stmt::VarDestructure{pattern,init} if !no_yield(&init)||suspending_binding(&pattern,true,false)=>return self.sync_expression_start(g,init,Resume::VarPattern(pattern)),
            Stmt::If{cond,then,else_} if !no_yield(&cond)=>return self.sync_expression_start(g,cond,Resume::Condition(then,else_)),
            Stmt::Block(v)=>{
                let outer=self.current_env;let inner=self.envs.len();self.envs.push(Env::new(Some(outer)));self.current_env=inner;
                g.frames.push(Frame::DisposeScope(outer,inner));g.frames.push(Frame::Seq(v.into_iter()));
            },
            Stmt::Seq(v)=>g.frames.push(Frame::Seq(v.into_iter())),
            Stmt::If{cond,then,else_}=>match self.eval_expr(cond){Ok(v)=>{if self.to_bool(v){g.frames.push(Frame::Exec(*then));}else if let Some(b)=else_{g.frames.push(Frame::Exec(*b));}},Err(e)=>return Step::Run(self.sync_reason(e))},
            Stmt::TryCatch{try_block,catch_param,catch_block,finally_block}=>{g.frames.push(Frame::Try(Some((catch_param,*catch_block)),finally_block.map(|b|*b)));g.frames.push(Frame::Exec(*try_block));},
            Stmt::TryFinally{try_block,finally_block}=>{g.frames.push(Frame::Try(None,Some(*finally_block)));g.frames.push(Frame::Exec(*try_block));},
            Stmt::While{cond,body}=>g.frames.push(Frame::While(cond,body)),
            Stmt::DoWhile{cond,body}=>{g.frames.push(Frame::While(cond,body.clone()));g.frames.push(Frame::Exec(*body));},
            Stmt::For{label,init,cond,update,body}=>{
                let lexical=matches!(init.as_deref(),Some(Stmt::Seq(ss)) if ss.iter().any(|s|matches!(s,Stmt::LexicalHoist{..})));
                let outer=if lexical{let outer=self.current_env;self.current_env=self.envs.len();self.envs.push(Env::new(Some(outer)));Some(outer)}else{None};
                g.frames.push(Frame::For{label,cond,update,body,outer,first:true});
                if let Some(init)=init{g.frames.push(Frame::Exec(*init));}
            },
            Stmt::ForOf{target,iterable,body,is_await:false} if matches!(&target,ForOfTarget::Assign(e) if destr_pattern_expr(e))=>{
                let r=self.eval_expr(iterable).and_then(|v|self.iterator_get(v));
                match r{Ok(r)=>g.frames.push(Frame::ForOfDestr(r,target,body)),Err(e)=>return Step::Run(self.sync_reason(e))}
            },
            Stmt::ForOf{target,iterable,body,is_await:false}=>{
                let r=self.eval_expr(iterable).and_then(|v|self.iterator_get(v));
                match r{Ok(r)=>g.frames.push(Frame::ForOf(r,target,body)),Err(e)=>return Step::Run(self.sync_reason(e))}
            },
            Stmt::Expr(e@Expr::Unary{op:UnOp::Yield|UnOp::YieldStar,..})=>return self.sync_yield(g,e,Resume::Expr),
            Stmt::Return(e@Expr::Unary{op:UnOp::Yield|UnOp::YieldStar,..})=>return self.sync_yield(g,e,Resume::Return),
            Stmt::Let{name,init:e@Expr::Unary{op:UnOp::Yield|UnOp::YieldStar,..}}=>return self.sync_yield(g,e,Resume::Let(name)),
            Stmt::Var{name,init:e@Expr::Unary{op:UnOp::Yield|UnOp::YieldStar,..}}=>return self.sync_yield(g,e,Resume::Var(name)),
            Stmt::AssignVar{name,init:e@Expr::Unary{op:UnOp::Yield|UnOp::YieldStar,..}}=>return self.sync_yield(g,e,Resume::Assign(name)),
            Stmt::Expr(Expr::Assign{target,op:None,value}) if matches!(target.as_ref(),Expr::Var(_))&&matches!(value.as_ref(),Expr::Unary{op:UnOp::Yield|UnOp::YieldStar,..})=>{
                let Expr::Var(name)=*target else{unreachable!()};
                return self.sync_yield(g,*value,Resume::Assign(name));
            },
            Stmt::LetDestructure{pattern,init:e@Expr::Unary{op:UnOp::Yield|UnOp::YieldStar,..}}=>return self.sync_yield(g,e,Resume::LetPattern(pattern)),
            Stmt::VarDestructure{pattern,init:e@Expr::Unary{op:UnOp::Yield|UnOp::YieldStar,..}}=>return self.sync_yield(g,e,Resume::VarPattern(pattern)),
            other=>{let r=self.exec_stmt_inner(&other);return Step::Run(self.sync_completion(r));}
        }Step::Run(normal())
    }
    fn sync_finally(&mut self,g:&mut SyncGenerator,c:ExecResult,fin:Option<Stmt>)->Step{
        if let Some(s)=fin{g.frames.push(Frame::Finally(c));g.frames.push(Frame::Exec(s));Step::Run(normal())}else{Step::Run(c)}
    }
    fn sync_for_close(&mut self,r:&IteratorRecord,c:ExecResult)->Step{
        if matches!(c,ExecResult::Throw(_)){let saved=self.pending_exception.take();let _=self.iterator_close(r);self.pending_exception=saved;return Step::Run(c);}
        match self.iterator_close(r){Ok(())=>Step::Run(c),Err(e)=>Step::Run(self.sync_reason(e))}
    }
    fn sync_drive(&mut self,g:&mut SyncGenerator,mut step:Step)->Result<Value,String>{
        loop{
            let c=match step{Step::Yield(v)=>return Ok(v),Step::Run(c)=>c};
            let Some(frame)=g.frames.pop()else{
                g.completed=true;
                return match c{ExecResult::Return(v)=>Ok(self.make_iter_result(v,true)),ExecResult::Value(_)=>Ok(self.make_iter_result(Value::Undefined,true)),ExecResult::Throw(v)=>{let e=self.uncaught_err(&v);self.pending_exception=Some(v);Err(e)},_=>Err("SyntaxError: invalid generator completion".into())};
            };
            step=match frame{
                Frame::Exec(s)=>if matches!(c,ExecResult::Value(_)){self.sync_exec(g,s)}else{Step::Run(c)},
                Frame::Seq(mut ss)=>{if matches!(c,ExecResult::Value(_)){if let Some(s)=ss.next(){g.frames.push(Frame::Seq(ss));g.frames.push(Frame::Exec(s));}}Step::Run(c)},
                Frame::Scope(outer,inner)=>{self.current_env=outer;self.release_environment(inner);Step::Run(c)},
                Frame::DisposeScope(outer,inner)=>{
                    self.current_env=outer;
                    let r=self.dispose_env(inner,Ok(c));
                    self.release_environment(inner);
                    Step::Run(match r{Ok(r)=>r,Err(e)=>self.sync_reason(e)})
                },
                Frame::Try(catch,fin)=>match(c,catch){
                    (ExecResult::Throw(v),Some((param,body)))=>{g.frames.push(Frame::AfterCatch(fin));let mut env=Env::new(Some(self.current_env));if let Some(p)=param{env.vars.insert(p,v);}self.sync_scope(g,env);g.frames.push(Frame::Exec(body));Step::Run(normal())},
                    (c,_)=>self.sync_finally(g,c,fin)
                },
                Frame::AfterCatch(fin)=>self.sync_finally(g,c,fin),
                Frame::Finally(prior)=>Step::Run(if matches!(c,ExecResult::Value(_)){prior}else{c}),
                Frame::While(cond,body)=>match c{
                    ExecResult::Value(_)|ExecResult::Continue(None,_)=>match self.eval_expr(cond.clone()){
                        Ok(v) if self.to_bool(v.clone())=>{g.frames.push(Frame::While(cond,body.clone()));g.frames.push(Frame::Exec(*body));Step::Run(normal())},
                        Ok(_)=>Step::Run(normal()),Err(e)=>Step::Run(self.sync_reason(e))
                    },ExecResult::Break(None,_)=>Step::Run(normal()),other=>Step::Run(other)
                },
                Frame::For{label,cond,update,body,outer,first}=>{
                    let mut completion=c;
                    let proceed=matches!(&completion,ExecResult::Value(_))||matches!(&completion,ExecResult::Continue(l,_) if l.is_none()||l==&label);
                    if proceed{
                        let result=(||->Result<bool,String>{
                            if !first{
                                if let Some(outer)=outer{
                                    let old=self.current_env;
                                    if self.envs[old].captured{
                                        let mut env=Env::new(Some(outer));env.vars=self.envs[old].vars.clone();env.lexical=self.envs[old].lexical.clone();env.constants=self.envs[old].constants.clone();
                                        self.current_env=self.envs.len();self.envs.push(env);
                                    }
                                }
                                if let Some(u)=&update{self.eval_expr(u.clone())?;}
                            }
                            if let Some(c)=&cond{let v=self.eval_expr(c.clone())?;Ok(self.to_bool(v))}else{Ok(true)}
                        })();
                        match result{
                            Ok(true)=>{let next=(*body).clone();g.frames.push(Frame::For{label,cond,update,body,outer,first:false});g.frames.push(Frame::Exec(next));step=Step::Run(normal());continue;},
                            Ok(false)=>completion=normal(),Err(e)=>completion=self.sync_reason(e)
                        }
                    }else if matches!(&completion,ExecResult::Break(l,_) if l.is_none()||l==&label){completion=normal();}
                    if let Some(outer)=outer{
                        let inner=std::mem::replace(&mut self.current_env,outer);
                        let r=self.dispose_env(inner,Ok(completion));
                        self.release_environment(inner);
                        Step::Run(match r{Ok(c)=>c,Err(e)=>self.sync_reason(e)})
                    }else{Step::Run(completion)}
                },
                Frame::ForOf(r,target,body)=>match c{
                    ExecResult::Value(_)|ExecResult::Continue(None,_)=>match self.iterator_step(&r){
                        Ok(Some(v))=>{
                            let next=(*body).clone();
                            match &target{
                                ForOfTarget::Let(name)|ForOfTarget::Const(name)=>{
                                    let mut env=Env::new(Some(self.current_env));env.vars.insert(name.clone(),v);env.lexical.insert(name.clone());
                                    if matches!(target,ForOfTarget::Const(_)){env.constants.insert(name.clone());}
                                    g.frames.push(Frame::ForOf(r,target,body));self.sync_scope(g,env);g.frames.push(Frame::Exec(next));Step::Run(normal())
                                },
                                ForOfTarget::Using(name)|ForOfTarget::AwaitUsing(name)=>{
                                    let is_async=matches!(target,ForOfTarget::AwaitUsing(_));
                                    let outer=self.current_env;let inner=self.envs.len();
                                    let mut env=Env::new(Some(outer));env.lexical.insert(name.clone());env.constants.insert(name.clone());
                                    self.envs.push(env);self.current_env=inner;
                                    match self.bind_using(name,v,is_async){
                                        Ok(())=>{g.frames.push(Frame::ForOf(r,target,body));g.frames.push(Frame::DisposeScope(outer,inner));g.frames.push(Frame::Exec(next));Step::Run(normal())},
                                        Err(e)=>{let c=self.sync_reason(e);self.current_env=outer;self.release_environment(inner);self.sync_for_close(&r,c)}
                                    }
                                },
                                ForOfTarget::Assign(e)=>match self.assign_to(e.clone(),v){
                                    Ok(_)=>{g.frames.push(Frame::ForOf(r,target,body));g.frames.push(Frame::Exec(next));Step::Run(normal())},
                                    Err(e)=>{let c=self.sync_reason(e);self.sync_for_close(&r,c)}
                                }
                            }
                        },Ok(None)=>Step::Run(normal()),Err(e)=>Step::Run(self.sync_reason(e))
                    },ExecResult::Break(None,_)=>self.sync_for_close(&r,normal()),other=>self.sync_for_close(&r,other)
                }
                Frame::Pattern(p)=>match c{
                    ExecResult::Value(v)=>self.sync_pattern_drive(g,p,v),
                    other=>self.sync_pattern_close(p,other)
                },
                Frame::ForOfDestr(r,target,body)=>match c{
                    ExecResult::Value(_)|ExecResult::Continue(None,_)=>match self.iterator_step(&r){
                        Ok(Some(v))=>{
                            let ForOfTarget::Assign(pat)=&target else{unreachable!()};
                            g.frames.push(Frame::ForOfDestr(r.clone(),target.clone(),body.clone()));
                            self.sync_destr_start(g,pat.clone(),v,Resume::ForOfBody(body))
                        },
                        Ok(None)=>Step::Run(normal()),Err(e)=>Step::Run(self.sync_reason(e))
                    },ExecResult::Break(None,_)=>self.sync_for_close(&r,normal()),other=>self.sync_for_close(&r,other)
                }
            }
        }
    }
    pub(super) fn sync_generator_request(&mut self,o:ObjectRef,method:&str,v:Value)->Result<Value,String>{
        if self.sync_generators_running.contains(&o.0){return Err("TypeError: generator is already executing".into());}
        let mut g=self.sync_generators.remove(&o.0).ok_or("TypeError: invalid generator receiver")?;
        self.sync_generators_running.insert(o.0);
        let outer=std::mem::replace(&mut self.current_env,g.env);if let Some(h)=g.home{self.home_stack.push(h);}
        let result=(||{
            if g.completed||!g.started&&method!="next"{
                g.completed=true;g.frames.clear();
                return match method{"throw"=>{let e=self.uncaught_err(&v);self.pending_exception=Some(v);Err(e)},"return"=>Ok(self.make_iter_result(v,true)),_=>Ok(self.make_iter_result(Value::Undefined,true))};
            }
            let step=if let Some((r,resume))=g.delegate.take(){self.sync_delegate(&mut g,r,resume,method,v)}
            else if !g.started{g.started=true;Step::Run(normal())}
            else{let resume=g.resume.take();match method{"throw"=>Step::Run(ExecResult::Throw(v)),"return"=>Step::Run(ExecResult::Return(v)),_=>if let Some(r)=resume{self.sync_resume_value(&mut g,r,v)}else{Step::Run(normal())}}};
            self.sync_drive(&mut g,step)
        })();
        g.env=self.current_env;self.current_env=outer;if g.home.is_some(){self.home_stack.pop();}
        self.sync_generators_running.remove(&o.0);self.sync_generators.insert(o.0,g);result
    }
}
