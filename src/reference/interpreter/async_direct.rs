//! Eligibility analysis for the existing Promise-backed continuation executor.
//! A direct Await/Yield statement can suspend without a separate expression
//! stack. Nested suspension stays on the existing path until implemented.
use super::{Stmt,Expr,UnOp,ObjectProperty,DestructurePattern,ForOfTarget,Value};

/// Rewrite an assignment-expression statement `x = await e` into the
/// equivalent `AssignVar` form, which is the shape the Promise-backed
/// continuation executor suspends on (`async_iteration_exec` handles
/// `AssignVar` with an `Await` initializer). Only a plain assignment
/// (`op: None`) to a bare variable is rewritten; every other shape keeps
/// its existing path. Without this, one such statement makes the whole
/// body ineligible (`check` returns `None`) and every `await` in the
/// function falls back to the eager path, which reads a pending promise's
/// value field instead of suspending.
pub(super) fn desugar_assign_await(s:&mut Stmt){
    match s{
        Stmt::Block(ss)|Stmt::Seq(ss)=>ss.iter_mut().for_each(desugar_assign_await),
        Stmt::Expr(e)=>{
            if let Expr::Assign{target,op:None,value}=e{
                if let Expr::Var(n)=target.as_ref(){
                    if matches!(value.as_ref(),Expr::Unary{op:UnOp::Await,..}){
                        let name=n.clone();
                        let init=std::mem::replace(value.as_mut(),Expr::Const(Value::Undefined));
                        *s=Stmt::AssignVar{name,init};
                    }
                }
            }
        }
        Stmt::If{then,else_,..}=>{desugar_assign_await(then);if let Some(e)=else_{desugar_assign_await(e);}}
        Stmt::TryCatch{try_block,catch_block,finally_block,..}=>{desugar_assign_await(try_block);desugar_assign_await(catch_block);if let Some(f)=finally_block{desugar_assign_await(f);}}
        Stmt::TryFinally{try_block,finally_block}=>{desugar_assign_await(try_block);desugar_assign_await(finally_block);}
        Stmt::While{body,..}|Stmt::DoWhile{body,..}|Stmt::For{body,..}|Stmt::ForOf{body,..}|Stmt::ForIn{body,..}|Stmt::With{body,..}=>{desugar_assign_await(body);}
        Stmt::Switch{cases,..}=>{
            for c in cases.iter_mut(){for s in c.body.iter_mut(){desugar_assign_await(s);}}
        }
        _=>{}
    }
}
pub(super) fn free(e:&Expr)->bool{
    match e{
        Expr::Unary{op:UnOp::Await|UnOp::Yield|UnOp::YieldStar,..}=>false,
        Expr::Unary{arg,..}|Expr::Spread{arg}|Expr::Update{arg,..}=>free(arg),
        Expr::Binary{left,right,..}|Expr::GetProp{obj:left,key:right}|Expr::Assign{target:left,value:right,..}=>free(left)&&free(right),
        Expr::SetProp{obj,key,value}=>free(obj)&&free(key)&&free(value),
        Expr::Call{callee,args}|Expr::New{callee,args}=>free(callee)&&args.iter().all(free),
        Expr::NewObject{fields,..}=>fields.iter().all(|(_,v)|free(v)),
        Expr::NewArray{elements,..}|Expr::Array{elements}|Expr::Template{parts:elements}|Expr::SuperCall{args:elements}=>elements.iter().all(free),
        Expr::Ternary{cond,then,else_}=>free(cond)&&free(then)&&free(else_),
        Expr::SuperGet{key}=>free(key),Expr::SuperMethodCall{key,args}=>free(key)&&args.iter().all(free),
        Expr::Object{properties}=>properties.iter().all(|p|match p{ObjectProperty::KeyValue{key,value,..}=>free(key)&&free(value),ObjectProperty::Getter{key,..}|ObjectProperty::Setter{key,..}=>free(key),ObjectProperty::Spread{arg}=>free(arg)}),
        Expr::Class{superclass,members,..}=>superclass.as_deref().is_none_or(free)&&members.iter().all(|m|m.computed_key.as_deref().is_none_or(free)&&m.init.as_deref().is_none_or(free)),
        _=>true
    }
}
fn pattern(p:&DestructurePattern)->bool{
    match p{
        DestructurePattern::Identifier(_)=>true,
        DestructurePattern::Array{elements,rest}=>elements.iter().all(|e|pattern(&e.pattern)&&e.default.as_ref().is_none_or(free))&&rest.as_deref().is_none_or(pattern),
        DestructurePattern::Object{properties,..}=>properties.iter().all(|p|pattern(&p.pattern)&&p.default.as_ref().is_none_or(free)&&p.computed_key.as_ref().is_none_or(free))
    }
}
fn direct(e:&Expr,generator:bool)->Option<bool>{
    match e{
        Expr::Unary{op:UnOp::Await,arg} if free(arg)=>Some(true),
        Expr::Unary{op:UnOp::Yield|UnOp::YieldStar,arg} if generator&&free(arg)=>Some(true),
        _ if free(e)=>Some(false),
        _ if super::suspend_expr::supported(e,generator,true)=>Some(true),
        _=>None
    }
}
fn join(a:Option<bool>,b:Option<bool>)->Option<bool>{Some(a?|b?)}
fn list<'a>(mut ss:impl Iterator<Item=&'a Stmt>,g:bool)->Option<bool>{ss.try_fold(false,|acc,s|Some(acc|check(s,g)?))}
fn check(s:&Stmt,g:bool)->Option<bool>{
    match s{
        Stmt::Block(v)|Stmt::Seq(v)=>list(v.iter(),g),
        Stmt::Expr(Expr::Call{callee,args}) if awaited_call(callee,args)=>Some(true),
        Stmt::Expr(Expr::Assign{target,op:None,value})|Stmt::Return(Expr::Assign{target,op:None,value}) if super::sync_generator::suspending_pattern(target,g,true)=>direct(value,g).map(|_|true),
        Stmt::Expr(e)|Stmt::Return(e)=>direct(e,g),
        Stmt::Let{init,..}|Stmt::Var{init,..}|Stmt::AssignVar{init,..}=>direct(init,g),
        Stmt::LetDestructure{pattern:p,init}|Stmt::VarDestructure{pattern:p,init} if pattern(p)=>direct(init,g),
        Stmt::LetDestructure{pattern:p,init}|Stmt::VarDestructure{pattern:p,init} if super::sync_generator::suspending_binding(p,g,true)=>direct(init,g).map(|_|true),
        Stmt::Using{init,is_async,..}=>direct(init,g).map(|s|s||*is_async),
        Stmt::Throw(e)=>direct(e,g),
        Stmt::If{cond,then,else_}=>join(direct(cond,g),join(check(then,g),else_.as_deref().map_or(Some(false),|s|check(s,g)))),
        Stmt::While{cond,body}|Stmt::DoWhile{cond,body}=>join(direct(cond,g),check(body,g)),
        Stmt::TryCatch{try_block,catch_block,finally_block,..}=>join(join(check(try_block,g),check(catch_block,g)),finally_block.as_deref().map_or(Some(false),|s|check(s,g))),
        Stmt::TryFinally{try_block,finally_block}=>join(check(try_block,g),check(finally_block,g)),
        Stmt::ForOf{is_await:true,iterable,target,body} if free(iterable)&&match target{ForOfTarget::Assign(e)=>free(e)||super::sync_generator::suspending_pattern(e,g,true),_=>true}=>check(body,g).map(|_|true),
        Stmt::For{init,cond,update,body,..}=>join(
            join(init.as_deref().map_or(Some(false),|s|check(s,g)),cond.as_ref().map_or(Some(false),|e|direct(e,g))),
            join(update.as_ref().map_or(Some(false),|e|direct(e,g)),check(body,g))),
        Stmt::ForOf{is_await:false,iterable,target,body} if free(iterable)&&match target{ForOfTarget::Assign(e)=>free(e)||super::sync_generator::suspending_pattern(e,g,true),_=>true}=>check(body,g).map(|s|s||matches!(target,ForOfTarget::AwaitUsing(_))||matches!(target,ForOfTarget::Assign(e) if !free(e))),
        Stmt::ForIn{object,target,body} if free(object)&&match target{ForOfTarget::Assign(e)=>free(e),_=>true}&&check(body,g)==Some(false)=>Some(false),
        Stmt::Switch{disc,cases,prelude} if free(disc)&&list(prelude.iter(),g)==Some(false)&&cases.iter().all(|c|c.test.as_ref().is_none_or(free)&&list(c.body.iter(),g)==Some(false))=>Some(false),
        Stmt::With{obj,body} if free(obj)&&check(body,g)==Some(false)=>Some(false),
        Stmt::UseStrict|Stmt::LexicalHoist{..}|Stmt::VarHoist{..}|Stmt::Break(_)|Stmt::Continue(_)=>Some(false),
        _=>None
    }
}
pub(super) fn awaited_call(callee:&Expr,args:&[Expr])->bool{
    free(callee)&&!matches!(callee,Expr::Var(n) if n=="eval")&&
        args.iter().any(|a|matches!(a,Expr::Unary{op:UnOp::Await,..}))&&
        args.iter().all(|a|match a{Expr::Unary{op:UnOp::Await,arg}=>free(arg),_=>free(a)})
}
pub(super) fn statement_suspends(s:&Stmt,generator:bool)->bool{check(s,generator)==Some(true)}
pub(super) fn async_function(s:&Stmt)->bool{statement_suspends(s,false)}
pub(super) fn async_generator(s:&Stmt)->bool{check(s,true).is_some()}
