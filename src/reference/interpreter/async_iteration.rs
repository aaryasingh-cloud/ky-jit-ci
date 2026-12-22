//! Suspended statement execution for asynchronous iteration. A loop parks
//! its lexical environment and continuation on the actual Promise job queue;
//! no busy-waiting, draining the queue inside Await, or eager unwrapping.
//! The ordinary synchronous statement/iterator paths remain unchanged.
use super::{Interpreter, Stmt, Expr, ExecResult, Env, ForOfTarget, ObjectRef, Value, UnOp, DestructurePattern, well_known_symbol};
use super::iterator_protocols::IteratorRecord;
use super::promises::Capability;
use super::sync_generator::{PatternMachine,suspending_pattern,suspending_binding};
use crate::ir::types::ElemKind;

struct Loop {
    record: IteratorRecord,
    from_sync: bool,
    is_async: bool,
    target: ForOfTarget,
    body: Box<Stmt>,
}
enum Frame {
    Exec(Stmt),
    Seq(std::vec::IntoIter<Stmt>),
    Scope { outer: usize, inner: usize },
    /// A scope that owns `using` resources: disposed (reverse order) when
    /// the frame pops, merging a disposal error with the in-flight
    /// completion.
    DisposeScope { outer: usize, inner: usize },
    Try { catch: Option<(Option<String>, Stmt)>, finally: Option<Stmt> },
    AfterCatch(Option<Stmt>),
    Finally(ExecResult),
    LoopBody(Loop),
    While { cond: Expr, body: Box<Stmt> },
    WhileTest { cond: Expr, body: Box<Stmt> },
    For(ForLoop,ForPhase),
    Pattern(PatternMachine<AwaitStmt>),
}
struct ForLoop {
    label:Option<String>, cond:Option<Expr>, update:Option<Expr>, body:Box<Stmt>, outer:Option<usize>,
}
enum ForPhase { Init, Test, Body, Update }
struct Delegate {
    record:IteratorRecord,
    from_sync:bool,
    resume:Box<AwaitStmt>,
}
enum AwaitStmt {
    Delegate(Box<Delegate>),
    Expr,
    Return,
    Let(String),
    Var(String),
    AssignVar(String),
    LetPattern(DestructurePattern),
    VarPattern(DestructurePattern),
    AssignPattern(Expr,Box<AwaitStmt>),
    ForOfBody(Box<Stmt>),
    Using(String,bool),
    Throw,
    Condition{then:Box<Stmt>,else_:Option<Box<Stmt>>},
    Nested{machine:super::suspend_expr::ExpressionMachine,finish:Box<AwaitStmt>},
    CallArg{func:Value,receiver:Option<Value>,home:Option<ObjectRef>,args:Vec<Value>,rest:std::vec::IntoIter<Expr>},
}
enum Action {
    Next(Loop),
    SyncNext(Loop, bool),
    Close(ExecResult),
    SyncClose(ExecResult, bool),
    Statement(AwaitStmt),
    Dispose(DisposeContinuation),
    Yield(AwaitStmt),
    GeneratorReturn,
    DelegateResult(Delegate,String),
    DelegateValue(Delegate,String,bool),
    DelegateDone(Delegate,String),
    DelegateReturn(Delegate),
    DelegateMissingThrow,
}
struct DisposeContinuation{
    resources:Vec<super::disposable::ResourceRecord>,
    completion:ExecResult,
    needs_await:bool,
    has_awaited:bool,
}
enum Transition {
    Run(ExecResult),
    Suspend(Value, Action),
    Yield(Value, AwaitStmt),
}
pub(super) struct AsyncIterationTask {
    env: usize,
    home: Option<ObjectRef>,
    frames: Vec<Frame>,
    cap: Capability,
    pending: Option<Action>,
    generator: bool,
}
struct GeneratorIdle {
    env: usize,
    home: Option<ObjectRef>,
    frames: Vec<Frame>,
    resume: Option<AwaitStmt>,
}
struct GeneratorRequest {
    method: String,
    value: Value,
    cap: Capability,
}
pub(super) struct AsyncGeneratorQueue {
    idle: Option<GeneratorIdle>,
    busy: bool,
    completed: bool,
    requests: std::collections::VecDeque<GeneratorRequest>,
}
fn normal() -> ExecResult { ExecResult::Value(Value::Undefined) }

/// Only activate the continuation executor for bodies containing an async
/// iteration. Nested function bodies are not part of the caller's control
/// flow. Ordinary functions and synchronous loops retain their fast paths.
pub(super) fn contains_async_iteration(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::ForOf { is_await: true, .. } => true,
        Stmt::Block(ss) | Stmt::Seq(ss) => ss.iter().any(contains_async_iteration),
        Stmt::If { then, else_, .. } => contains_async_iteration(then) ||
            else_.as_deref().is_some_and(contains_async_iteration),
        Stmt::TryCatch { try_block, catch_block, finally_block, .. } =>
            contains_async_iteration(try_block) || contains_async_iteration(catch_block) ||
            finally_block.as_deref().is_some_and(contains_async_iteration),
        Stmt::TryFinally { try_block, finally_block } =>
            contains_async_iteration(try_block) || contains_async_iteration(finally_block),
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } |
        Stmt::For { body, .. } | Stmt::ForOf { body, .. } |
        Stmt::ForIn { body, .. } | Stmt::With { body, .. } => contains_async_iteration(body),
        Stmt::Switch { cases, .. } => cases.iter().any(|a| a.body.iter().any(contains_async_iteration)),
        _ => false,
    }
}

impl Interpreter {
    fn async_iteration_reason(&mut self, error: String) -> Value {
        self.pending_exception.take().unwrap_or_else(|| self.make_error_from_msg(&error))
    }

    fn async_iteration_completion(&mut self, result: Result<ExecResult, String>) -> ExecResult {
        match result {
            Ok(r) => r,
            Err(e) => ExecResult::Throw(self.async_iteration_reason(e)),
        }
    }

    fn async_iteration_ctor() -> Value {
        Value::BuiltinMethod { receiver: Box::new(Value::Null), method: "Promise".into() }
    }

    fn async_iteration_callback(id: ObjectRef, reject: bool) -> Value {
        Value::BuiltinMethod {
            receiver: Box::new(Value::Object(id)),
            method: if reject { "AsyncIterationInternal.reject" } else { "AsyncIterationInternal.resume" }.into(),
        }
    }

    pub(super) fn async_iteration_start(&mut self, body: Stmt, env: usize, home: Option<ObjectRef>) -> Result<Value, String> {
        let cap = self.promise_capability_new(Self::async_iteration_ctor())?;
        let result = cap.promise.clone();
        let shape = self.heap.create_shape("AsyncIterationTask".into(), vec![], vec![], 0, ElemKind::PackedObject);
        let id = self.heap.allocate(shape, 0);
        let state = AsyncIterationTask { env, home, frames: vec![Frame::Exec(body)], cap: cap.clone(), pending: None, generator: false };
        // The caller already installed its function environment and home.
        if let Err(e) = self.async_iteration_drive(id, state, Transition::Run(normal())) {
            let reason = self.async_iteration_reason(e);
            self.call(cap.reject, vec![reason])?;
        }
        Ok(result)
    }

    pub(super) fn async_generator_register(&mut self, id: ObjectRef, body: Stmt, env: usize, home: Option<ObjectRef>) {
        self.async_generator_queues.insert(id.0, AsyncGeneratorQueue {
            idle: Some(GeneratorIdle { env, home, frames: vec![Frame::Exec(body)], resume: None }),
            busy: false, completed: false, requests: Default::default(),
        });
    }

    pub(super) fn async_generator_request(&mut self, id: ObjectRef, method: &str, value: Value) -> Result<Value, String> {
        let cap = self.promise_capability_new(Self::async_iteration_ctor())?;
        let result = cap.promise.clone();
        self.async_generator_queues.get_mut(&id.0).unwrap().requests.push_back(GeneratorRequest {
            method: method.into(), value, cap
        });
        self.async_generator_pump(id)?;
        Ok(result)
    }

    fn async_generator_pump(&mut self, id: ObjectRef) -> Result<(), String> {
        loop {
            let q = self.async_generator_queues.get_mut(&id.0).unwrap();
            if q.busy { return Ok(()); }
            let Some(request) = q.requests.pop_front() else { return Ok(()); };
            let completed = q.completed;
            if completed && request.method != "return" {
                if request.method == "throw" { self.call(request.cap.reject, vec![request.value])?; }
                else { let result = self.make_iter_result(Value::Undefined, true); self.call(request.cap.resolve, vec![result])?; }
                continue;
            }
            q.busy = true;
            let idle = q.idle.take().unwrap_or(GeneratorIdle {
                env: self.current_env, home: None, frames: vec![], resume: None,
            });
            let starting = idle.resume.is_none();
            let mut task = AsyncIterationTask {
                env: idle.env, home: idle.home, frames: idle.frames,
                cap: request.cap, pending: None, generator: true,
            };
            let saved_env = std::mem::replace(&mut self.current_env, task.env);
            let home = task.home;
            if let Some(h) = home { self.home_stack.push(h); }
            let cap = task.cap.clone();
            let result = (|| {
                let mut resume=idle.resume;
                let transition = if matches!(resume,Some(AwaitStmt::Delegate(_))){
                    let Some(AwaitStmt::Delegate(d))=resume.take()else{unreachable!()};
                    self.async_delegate_request(*d,&request.method,request.value)?
                }else{match request.method.as_str() {
                    "throw" => {
                        if starting { task.frames.clear(); }
                        Transition::Run(ExecResult::Throw(request.value))
                    }
                    "return" => {
                        if starting { task.frames.clear(); }
                        Transition::Suspend(request.value, Action::GeneratorReturn)
                    }
                    _ => match resume {
                        Some(kind) => self.async_iteration_action(&mut task, Action::Statement(kind), false, request.value)?,
                        None => Transition::Run(normal()),
                    }
                }};
                self.async_iteration_drive(id, task, transition)
            })();
            self.current_env = saved_env;
            if home.is_some() { self.home_stack.pop(); }
            if let Err(e) = result {
                let reason = self.async_iteration_reason(e);
                self.call(cap.reject, vec![reason])?;
                let q = self.async_generator_queues.get_mut(&id.0).unwrap();
                q.completed = true; q.busy = false;
                continue;
            }
            return Ok(());
        }
    }

    pub(super) fn async_iteration_resume(&mut self, id: ObjectRef, rejected: bool, value: Value) -> Result<Value, String> {
        let Some(mut task) = self.async_iteration_tasks.remove(&id.0) else {
            return Ok(Value::Undefined);
        };
        let Some(action) = task.pending.take() else {
            return Err("invalid async iteration continuation".into());
        };
        let saved_env = std::mem::replace(&mut self.current_env, task.env);
        let installed_home = task.home.is_some();
        if let Some(home) = task.home { self.home_stack.push(home); }
        let cap = task.cap.clone();
        let generator = task.generator;
        let result = (|| {
            let transition = self.async_iteration_action(&mut task, action, rejected, value)?;
            self.async_iteration_drive(id, task, transition)
        })();
        self.current_env = saved_env;
        if installed_home { self.home_stack.pop(); }
        // Error recovery settles the same function promise.
        if let Err(e) = result {
            let reason = self.async_iteration_reason(e);
            self.call(cap.reject, vec![reason])?;
            if generator {
                let q = self.async_generator_queues.get_mut(&id.0).unwrap();
                q.completed = true; q.busy = false;
                self.async_generator_pump(id)?;
            }
        }
        Ok(Value::Undefined)
    }

    fn async_iteration_reject(&mut self, reason: Value) -> Result<Value, String> {
        let cap = self.promise_capability_new(Self::async_iteration_ctor())?;
        self.call(cap.reject, vec![reason])?;
        Ok(cap.promise)
    }

    fn async_iteration_record(&mut self, iterable: Expr, target: ForOfTarget, body: Box<Stmt>) -> Result<Loop, String> {
        let input = self.eval_expr(iterable)?;
        let mut method = self.get_prop(input.clone(), Value::Symbol(well_known_symbol("asyncIterator").unwrap_or(0)))?;
        let from_sync = matches!(method, Value::Null | Value::Undefined);
        if from_sync {
            method = self.get_prop(input.clone(), Value::Symbol(well_known_symbol("iterator").unwrap_or(0)))?;
        }
        if !self.is_callable(&method) { return Err("TypeError: value is not async iterable".into()); }
        let iterator = self.call_scoped(method, vec![], Some(input))?;
        let record = self.iterator_direct(iterator)?;
        Ok(Loop { record, from_sync, is_async:true, target, body })
    }

    fn async_iteration_result_parts(&mut self, result: Value) -> Result<(bool, Value), String> {
        if !self.property_is_object(&result) { return Err("TypeError: iterator result must be an object".into()); }
        let done = self.get_prop(result.clone(), Value::String("done".into()))?;
        let done = self.to_bool(done);
        // Async-from-Sync continuation reads the value even when done is true.
        let value = self.get_prop(result, Value::String("value".into()))?;
        Ok((done, value))
    }

    fn async_iteration_next(&mut self, task:&mut AsyncIterationTask, loop_: Loop) -> Result<Transition, String> {
        let next = self.call_scoped(loop_.record.next.clone(), vec![], Some(loop_.record.iter.clone()));
        if !loop_.is_async {
            return match next {
                Ok(v)=>self.async_iteration_action(task,Action::Next(loop_),false,v),
                Err(e)=>Ok(Transition::Run(ExecResult::Throw(self.async_iteration_reason(e)))),
            };
        }
        if loop_.from_sync {
            match next.and_then(|r| self.async_iteration_result_parts(r)) {
                Ok((done, value)) => Ok(Transition::Suspend(value, Action::SyncNext(loop_, done))),
                Err(e) => {
                    let reason = self.async_iteration_reason(e);
                    let rejected = self.async_iteration_reject(reason)?;
                    Ok(Transition::Suspend(rejected, Action::Next(loop_)))
                }
            }
        } else {
            Ok(match next {
                Ok(result) => Transition::Suspend(result, Action::Next(loop_)),
                Err(e) => Transition::Run(ExecResult::Throw(self.async_iteration_reason(e))),
            })
        }
    }

    fn async_iteration_close(&mut self, loop_: Loop, completion: ExecResult) -> Result<Transition, String> {
        if !loop_.is_async {
            let saved=self.pending_exception.take();
            let r=self.iterator_close(&loop_.record);
            if matches!(completion,ExecResult::Throw(_)){self.pending_exception=saved;return Ok(Transition::Run(completion));}
            return Ok(Transition::Run(match r{Ok(())=>completion,Err(e)=>ExecResult::Throw(self.async_iteration_reason(e))}));
        }
        let result = (|| {
            let method = self.get_prop(loop_.record.iter.clone(), Value::String("return".into()))?;
            if matches!(method, Value::Undefined | Value::Null) { return Ok(None); }
            if !self.is_callable(&method) { return Err("TypeError: iterator return is not callable".into()); }
            self.call_scoped(method, vec![], Some(loop_.record.iter.clone())).map(Some)
        })();
        if loop_.from_sync {
            match result {
                Ok(None) => {
                    let r = self.make_iter_result(Value::Undefined, true);
                    let promise = self.promise_from_completion(Ok(r));
                    Ok(Transition::Suspend(promise, Action::Close(completion)))
                }
                Ok(Some(r)) => match self.async_iteration_result_parts(r) {
                    Ok((done, value)) => Ok(Transition::Suspend(value, Action::SyncClose(completion, done))),
                    Err(e) => {
                        let reason = self.async_iteration_reason(e);
                        let p = self.async_iteration_reject(reason)?;
                        Ok(Transition::Suspend(p, Action::Close(completion)))
                    }
                },
                Err(e) => {
                    let reason = self.async_iteration_reason(e);
                    let p = self.async_iteration_reject(reason)?;
                    Ok(Transition::Suspend(p, Action::Close(completion)))
                }
            }
        } else {
            Ok(match result {
                Ok(None) => Transition::Run(completion),
                Ok(Some(r)) => Transition::Suspend(r, Action::Close(completion)),
                Err(e) => {
                    let reason = self.async_iteration_reason(e);
                    Transition::Run(if matches!(completion, ExecResult::Throw(_)) { completion } else { ExecResult::Throw(reason) })
                }
            })
        }
    }

    fn async_iteration_action(&mut self, task: &mut AsyncIterationTask, action: Action, rejected: bool, value: Value) -> Result<Transition, String> {
        match action {
            Action::SyncNext(loop_, done) => {
                let promise = if rejected {
                    // A rejected yielded value closes a still-open sync
                    // iterator. Any close error is suppressed by the original
                    // rejection completion, including its object identity.
                    if !done {
                        let saved = self.pending_exception.take();
                        let _ = self.iterator_close(&loop_.record);
                        self.pending_exception = saved;
                    }
                    self.async_iteration_reject(value)?
                } else {
                    let result = self.make_iter_result(value, done);
                    self.promise_from_completion(Ok(result))
                };
                Ok(Transition::Suspend(promise, Action::Next(loop_)))
            }
            Action::Next(loop_) => {
                if rejected { return Ok(Transition::Run(ExecResult::Throw(value))); }
                let parts = (|| {
                    if !self.property_is_object(&value) { return Err("TypeError: iterator result must be an object".into()); }
                    let done = self.get_prop(value.clone(), Value::String("done".into()))?;
                    if self.to_bool(done) { return Ok(None); }
                    self.get_prop(value, Value::String("value".into())).map(Some)
                })();
                let item = match parts {
                    Ok(Some(item)) => item,
                    Ok(None) => return Ok(Transition::Run(normal())),
                    Err(e) => return Ok(Transition::Run(ExecResult::Throw(self.async_iteration_reason(e)))),
                };
                // Save the loop before running its body, so the continuation
                // can close the exact captured iterator on abrupt exit.
                let body = (*loop_.body).clone();
                match &loop_.target {
                    ForOfTarget::Let(name) | ForOfTarget::Const(name) => {
                        let outer = self.current_env;
                        let inner = self.envs.len();
                        let mut env = Env::new(Some(outer));
                        env.vars.insert(name.clone(), item);
                        env.lexical.insert(name.clone());
                        if matches!(&loop_.target, ForOfTarget::Const(_)) { env.constants.insert(name.clone()); }
                        self.envs.push(env);
                        self.current_env = inner;
                        task.frames.push(Frame::LoopBody(loop_));
                        task.frames.push(Frame::Scope { outer, inner });
                    }
                    ForOfTarget::Using(name) | ForOfTarget::AwaitUsing(name) => {
                        // `for (await using x of …)` / `for await (using x of …)`:
                        // a fresh binding per iteration, disposed at the end
                        // of each iteration.
                        let is_async = matches!(&loop_.target, ForOfTarget::AwaitUsing(_));
                        let outer = self.current_env;
                        let inner = self.envs.len();
                        let mut env = Env::new(Some(outer));
                        env.lexical.insert(name.clone());
                        env.constants.insert(name.clone());
                        self.envs.push(env);
                        self.current_env = inner;
                        match self.bind_using(name, item, is_async) {
                            Ok(()) => {
                                task.frames.push(Frame::LoopBody(loop_));
                                task.frames.push(Frame::DisposeScope { outer, inner });
                            }
                            Err(e) => {
                                let reason = self.async_iteration_reason(e);
                                self.current_env = outer;
                                self.release_environment(inner);
                                return self.async_iteration_close(loop_, ExecResult::Throw(reason));
                            }
                        }
                    }
                    ForOfTarget::Assign(target) if suspending_pattern(target,task.generator,true)=>{
                        let target=target.clone();task.frames.push(Frame::LoopBody(loop_));
                        return self.async_pattern_drive(task,PatternMachine::assignment(target,item,AwaitStmt::ForOfBody(Box::new(body))),Value::Undefined);
                    }
                    ForOfTarget::Assign(target) => {
                        if let Err(e) = self.assign_to(target.clone(), item) {
                            let reason = self.async_iteration_reason(e);
                            return self.async_iteration_close(loop_, ExecResult::Throw(reason));
                        }
                        task.frames.push(Frame::LoopBody(loop_));
                    }
                }
                task.frames.push(Frame::Exec(body));
                Ok(Transition::Run(normal()))
            }
            Action::SyncClose(completion, done) => {
                let promise = if rejected { self.async_iteration_reject(value)? } else {
                    let result = self.make_iter_result(value, done);
                    self.promise_from_completion(Ok(result))
                };
                Ok(Transition::Suspend(promise, Action::Close(completion)))
            }
            Action::Close(completion) => {
                let result = if matches!(completion, ExecResult::Throw(_)) { completion }
                else if rejected { ExecResult::Throw(value) }
                else if !self.property_is_object(&value) {
                    ExecResult::Throw(self.make_type_error("iterator return must return an object"))
                } else { completion };
                Ok(Transition::Run(result))
            }
            Action::Yield(kind) => Ok(if rejected { Transition::Run(ExecResult::Throw(value)) }
                else { Transition::Yield(value, kind) }),
            Action::GeneratorReturn => Ok(Transition::Run(if rejected { ExecResult::Throw(value) }
                else { ExecResult::Return(value) })),
            Action::DelegateResult(d,method)=>{
                if rejected{return Ok(Transition::Run(ExecResult::Throw(value)));}
                self.async_delegate_result(task,d,method,value)
            },
            Action::DelegateValue(d,method,done)=>{
                // AsyncFromSyncIteratorContinuation closes on rejected
                // values from next/throw, unless the iterator is already done.
                // A rejection from return must not close a second time.
                if rejected{
                    if !done&&method!="return"{
                        let saved=self.pending_exception.take();
                        let _=self.iterator_close(&d.record);
                        self.pending_exception=saved;
                    }
                    return Ok(Transition::Run(ExecResult::Throw(value)));
                }
                if done{
                    if method=="return"{return Ok(Transition::Run(ExecResult::Return(value)));}
                    return self.async_iteration_action(task,Action::Statement(*d.resume),false,value);
                }
                Ok(Transition::Yield(value,AwaitStmt::Delegate(Box::new(d))))
            },
            Action::DelegateDone(d,method)=>{
                // The done result's value was awaited; it becomes the yield*
                // expression's value (or the return completion's value).
                if rejected{return Ok(Transition::Run(ExecResult::Throw(value)));}
                if method=="return"{return Ok(Transition::Run(ExecResult::Return(value)));}
                self.async_iteration_action(task,Action::Statement(*d.resume),false,value)
            },
            Action::DelegateReturn(d)=>{
                // A received return value is awaited before it is forwarded
                // to the inner iterator's `return`.
                if rejected{return Ok(Transition::Run(ExecResult::Throw(value)));}
                self.async_delegate_return(d,value)
            },
            Action::DelegateMissingThrow=>{
                // AsyncIteratorClose with a throw completion: the original
                // TypeError wins over any close error or non-object result.
                let _=self.pending_exception.take();
                Ok(Transition::Run(ExecResult::Throw(self.make_type_error("delegated iterator has no throw method"))))
            },
            Action::Dispose(mut state)=>{
                if rejected{self.async_dispose_error(&mut state,value);}
                Ok(self.async_dispose_next(state))
            }
            Action::Statement(kind) => {
                if rejected { return Ok(Transition::Run(ExecResult::Throw(value))); }
                let stmt = match kind {
                    AwaitStmt::Nested{machine,finish}=>{
                        let result=machine.resume(self,value);
                        return self.async_expression_step(task,result,*finish);
                    },
                    AwaitStmt::Throw=>return Ok(Transition::Run(ExecResult::Throw(value))),
                    AwaitStmt::Condition{then,else_}=>{
                        if self.to_bool(value){task.frames.push(Frame::Exec(*then));}
                        else if let Some(b)=else_{task.frames.push(Frame::Exec(*b));}
                        return Ok(Transition::Run(normal()));
                    },
                    AwaitStmt::Expr => return Ok(Transition::Run(ExecResult::Value(value))),
                    AwaitStmt::Return => return Ok(if task.generator{Transition::Suspend(value,Action::GeneratorReturn)}else{Transition::Run(ExecResult::Return(value))}),
                    AwaitStmt::Delegate(_)=>return Err("TypeError: invalid delegate continuation".into()),
                    AwaitStmt::Let(name) => Stmt::Let { name, init: Expr::Const(value) },
                    AwaitStmt::Var(name) => Stmt::Var { name, init: Expr::Const(value) },
                    AwaitStmt::AssignVar(name) => Stmt::AssignVar { name, init: Expr::Const(value) },
                    AwaitStmt::LetPattern(pattern) if suspending_binding(&pattern,task.generator,true)=>return self.async_pattern_drive(task,PatternMachine::declaration(pattern,value,false,AwaitStmt::Expr),Value::Undefined),
                    AwaitStmt::VarPattern(pattern) if suspending_binding(&pattern,task.generator,true)=>return self.async_pattern_drive(task,PatternMachine::declaration(pattern,value,true,AwaitStmt::Expr),Value::Undefined),
                    AwaitStmt::AssignPattern(target,finish)=>return self.async_pattern_drive(task,PatternMachine::assignment(target,value,*finish),Value::Undefined),
                    AwaitStmt::ForOfBody(body)=>{task.frames.push(Frame::Exec(*body));return Ok(Transition::Run(normal()));},
                    AwaitStmt::LetPattern(pattern)=>Stmt::LetDestructure{pattern,init:Expr::Const(value)},
                    AwaitStmt::VarPattern(pattern)=>Stmt::VarDestructure{pattern,init:Expr::Const(value)},
                    AwaitStmt::Using(name,is_async)=>Stmt::Using{name,init:Expr::Const(value),is_async},
                    AwaitStmt::CallArg{func,receiver,home,mut args,rest}=>{
                        args.push(value);
                        return Ok(self.async_iteration_call_args(func,receiver,home,args,rest));
                    }
                };
                let result = self.exec_stmt_inner(&stmt);
                Ok(Transition::Run(self.async_iteration_completion(result)))
            }
        }
    }

    // Evaluate callee/receiver and earlier arguments before suspending;
    // resume later arguments in order, with the original call reference.
    fn async_iteration_call_args(&mut self,func:Value,receiver:Option<Value>,home:Option<ObjectRef>,mut args:Vec<Value>,mut rest:std::vec::IntoIter<Expr>)->Transition{
        while let Some(arg)=rest.next(){
            match arg {
                Expr::Unary{op:UnOp::Await,arg}=>return self.async_iteration_await_stmt(*arg,AwaitStmt::CallArg{func,receiver,home,args,rest}),
                Expr::Spread{arg}=>match self.eval_expr(*arg).and_then(|v|self.iterable_to_list(v)){
                    Ok(v)=>args.extend(v),Err(e)=>return Transition::Run(ExecResult::Throw(self.async_iteration_reason(e))),
                },
                other=>match self.eval_expr(other){
                    Ok(v)=>args.push(v),Err(e)=>return Transition::Run(ExecResult::Throw(self.async_iteration_reason(e))),
                }
            }
        }
        let r=self.call_scoped_home(func,args,receiver,home);
        Transition::Run(match r{Ok(v)=>ExecResult::Value(v),Err(e)=>ExecResult::Throw(self.async_iteration_reason(e))})
    }

    fn async_iteration_await_stmt(&mut self, arg: Expr, kind: AwaitStmt) -> Transition {
        match self.eval_expr(arg) {
            Ok(value) => Transition::Suspend(value, Action::Statement(kind)),
            Err(e) => Transition::Run(ExecResult::Throw(self.async_iteration_reason(e))),
        }
    }

    fn async_delegate_start(&mut self,arg:Expr,kind:AwaitStmt)->Result<Transition,String>{
        let result=(||{
            let input=self.eval_expr(arg)?;
            let mut method=self.get_prop(input.clone(),Value::Symbol(well_known_symbol("asyncIterator").unwrap_or(0)))?;
            let from_sync=matches!(method,Value::Null|Value::Undefined);
            if from_sync{method=self.get_prop(input.clone(),Value::Symbol(well_known_symbol("iterator").unwrap_or(0)))?;}
            if !self.is_callable(&method){return Err("TypeError: delegated value is not iterable".into());}
            let iter=self.call_scoped(method,vec![],Some(input))?;
            let record=self.iterator_direct(iter)?;
            Ok::<_,String>(Delegate{record,from_sync,resume:Box::new(kind)})
        })();
        match result{Ok(d)=>self.async_delegate_request(d,"next",Value::Undefined),Err(e)=>Ok(Transition::Run(ExecResult::Throw(self.async_iteration_reason(e))))}
    }
    /// Forward a generator request (next/throw/return) received while parked
    /// at a delegated yield to the inner iterator.
    fn async_delegate_request(&mut self,d:Delegate,method:&str,value:Value)->Result<Transition,String>{
        if method=="return"{
            // The received return value is awaited before forwarding.
            return Ok(Transition::Suspend(value,Action::DelegateReturn(d)));
        }
        let f=if method=="next"{
            if !self.is_callable(&d.record.next){return Ok(Transition::Run(ExecResult::Throw(self.make_type_error("iterator next is not callable"))));}
            d.record.next.clone()
        }else{
            match self.get_prop(d.record.iter.clone(),Value::String(method.into())){
                Err(e)=>return Ok(Transition::Run(ExecResult::Throw(self.async_iteration_reason(e)))),
                Ok(f) if matches!(f,Value::Null|Value::Undefined)=>{
                    if d.from_sync{
                        // The sync wrapper closes with a NORMAL completion:
                        // a poisoned return getter/call or non-object result
                        // wins over the subsequently manufactured TypeError.
                        let reason=match self.iterator_close(&d.record){
                            Ok(())=>self.make_type_error("delegated iterator has no throw method"),
                            Err(e)=>self.async_iteration_reason(e),
                        };
                        return Ok(Transition::Run(ExecResult::Throw(reason)));
                    }
                    // No inner `throw`: AsyncIteratorClose(iterator, Throw(TypeError)).
                    // The close result is still awaited, but the original
                    // TypeError wins over any close error.
                    let saved=self.pending_exception.take();
                    let close=self.get_prop(d.record.iter.clone(),Value::String("return".into())).ok()
                        .filter(|r|self.is_callable(r))
                        .and_then(|r|self.call_scoped(r,vec![],Some(d.record.iter.clone())).ok());
                    self.pending_exception=saved;
                    return Ok(match close{
                        Some(r)=>Transition::Suspend(r,Action::DelegateMissingThrow),
                        None=>Transition::Run(ExecResult::Throw(self.make_type_error("delegated iterator has no throw method"))),
                    });
                }
                Ok(f) if !self.is_callable(&f)=>return Ok(Transition::Run(ExecResult::Throw(self.make_type_error("iterator throw is not callable")))),
                Ok(f)=>f,
            }
        };
        let result=self.call_scoped(f,vec![value],Some(d.record.iter.clone()));
        self.delegate_call_result(d,result,method)
    }
    /// Inner `return` forwarding once the received value has been awaited.
    fn async_delegate_return(&mut self,d:Delegate,v:Value)->Result<Transition,String>{
        match self.get_prop(d.record.iter.clone(),Value::String("return".into())){
            Err(e)=>Ok(Transition::Run(ExecResult::Throw(self.async_iteration_reason(e)))),
            Ok(f) if matches!(f,Value::Undefined|Value::Null)=>Ok(Transition::Run(ExecResult::Return(v))),
            Ok(f) if !self.is_callable(&f)=>Ok(Transition::Run(ExecResult::Throw(self.make_type_error("iterator return is not callable")))),
            Ok(f)=>{
                let result=self.call_scoped(f,vec![v],Some(d.record.iter.clone()));
                self.delegate_call_result(d,result,"return")
            }
        }
    }
    /// Route the raw inner-call result: async iterators await the call
    /// result; sync (async-from-sync) iterators await the result's value
    /// through the continuation.
    fn delegate_call_result(&mut self,d:Delegate,result:Result<Value,String>,method:&str)->Result<Transition,String>{
        if d.from_sync{
            match result.and_then(|r|self.async_iteration_result_parts(r)){
                Ok((done,value))=>Ok(Transition::Suspend(value,Action::DelegateValue(d,method.into(),done))),
                Err(e)=>Ok(Transition::Run(ExecResult::Throw(self.async_iteration_reason(e)))),
            }
        }else{
            Ok(match result{
                Ok(r)=>Transition::Suspend(r,Action::DelegateResult(d,method.into())),
                Err(e)=>Transition::Run(ExecResult::Throw(self.async_iteration_reason(e))),
            })
        }
    }
    fn async_delegate_result(&mut self,task:&mut AsyncIterationTask,d:Delegate,method:String,r:Value)->Result<Transition,String>{
        let _=task;
        let result=(||{
            if !self.property_is_object(&r){return Err("TypeError: iterator result must be an object".into());}
            let done=self.get_prop(r.clone(),Value::String("done".into()))?;let done=self.to_bool(done);
            let value=self.get_prop(r,Value::String("value".into()))?;
            Ok((done,value))
        })();
        match result{
            Err(e)=>Ok(Transition::Run(ExecResult::Throw(self.async_iteration_reason(e)))),
            Ok((true,value))=>Ok(if method=="return"{
                // return-completion with the inner done value: await it, then
                // complete the generator with a return completion.
                Transition::Suspend(value,Action::GeneratorReturn)
            }else{
                // The done value is awaited before it becomes the yield* value.
                Transition::Suspend(value,Action::DelegateDone(d,method))
            }),
            // A not-done value is yielded to the caller without awaiting.
            Ok((false,value))=>Ok(Transition::Yield(value,AwaitStmt::Delegate(Box::new(d)))),
        }
    }
    fn async_generator_yield(&mut self, arg: Expr, kind: AwaitStmt) -> Transition {
        match self.eval_expr(arg) {
            Ok(value) => Transition::Suspend(value, Action::Yield(kind)),
            Err(e) => Transition::Run(ExecResult::Throw(self.async_iteration_reason(e))),
        }
    }

    fn async_pattern_close(&mut self,p:PatternMachine<AwaitStmt>,mut completion:ExecResult)->Transition{
        for r in p.active.into_iter().rev().flatten(){
            if matches!(completion,ExecResult::Throw(_)){
                let saved=self.pending_exception.take();let _=self.iterator_close(&r);self.pending_exception=saved;
            }else if let Err(e)=self.iterator_close(&r){completion=ExecResult::Throw(self.async_iteration_reason(e));}
        }
        Transition::Run(completion)
    }
    fn async_pattern_drive(&mut self,task:&mut AsyncIterationTask,mut p:PatternMachine<AwaitStmt>,mut input:Value)->Result<Transition,String>{
        loop{match self.pattern_next(&mut p,input){
            Ok(Some(e)) if super::async_direct::free(&e)=>match self.eval_expr(e){
                Ok(v)=>input=v,Err(e)=>{let c=ExecResult::Throw(self.async_iteration_reason(e));return Ok(self.async_pattern_close(p,c));}
            },
            Ok(Some(e))=>{task.frames.push(Frame::Pattern(p));return self.async_expression_start(task,e,AwaitStmt::Expr);},
            Ok(None)=>return self.async_iteration_action(task,Action::Statement(p.finish),false,p.original),
            Err(e)=>{let c=ExecResult::Throw(self.async_iteration_reason(e));return Ok(self.async_pattern_close(p,c));}
        }}
    }
    fn async_expression_step(&mut self,task:&mut AsyncIterationTask,result:Result<super::suspend_expr::ExpressionStep,String>,finish:AwaitStmt)->Result<Transition,String>{
        use super::suspend_expr::ExpressionStep;
        match result{
            Ok(ExpressionStep::Complete(v))=>self.async_iteration_action(task,Action::Statement(finish),false,v),
            Ok(ExpressionStep::Suspend(op,v,machine))=>{
                let next=AwaitStmt::Nested{machine,finish:Box::new(finish)};
                match op{
                    UnOp::Await=>Ok(Transition::Suspend(v,Action::Statement(next))),
                    UnOp::Yield if task.generator=>Ok(Transition::Suspend(v,Action::Yield(next))),
                    UnOp::YieldStar if task.generator=>self.async_delegate_start(Expr::Const(v),next),
                    _=>Err("SyntaxError: invalid async expression suspension".into()),
                }
            },
            Err(e)=>Ok(Transition::Run(ExecResult::Throw(self.async_iteration_reason(e)))),
        }
    }
    fn async_expression_start(&mut self,task:&mut AsyncIterationTask,e:Expr,finish:AwaitStmt)->Result<Transition,String>{
        let result=super::suspend_expr::ExpressionMachine::start(self,e);
        self.async_expression_step(task,result,finish)
    }
    fn async_dispose_error(&mut self,state:&mut DisposeContinuation,error:Value){
        state.completion=match std::mem::replace(&mut state.completion,normal()){
            ExecResult::Throw(prior)=>match self.suppressed_error(error.clone(),prior,None){
                Ok(v)=>ExecResult::Throw(v),Err(_)=>ExecResult::Throw(error)
            },
            _=>ExecResult::Throw(error)
        };
    }
    fn async_dispose_next(&mut self,mut state:DisposeContinuation)->Transition{
        while let Some(r)=state.resources.pop(){
            if !r.await_step&&state.needs_await&&!state.has_awaited{
                state.needs_await=false;
                state.resources.push(r);
                return Transition::Suspend(Value::Undefined,Action::Dispose(state));
            }
            if matches!(r.method,Value::Undefined){
                if r.await_step{state.needs_await=true;}
                continue;
            }
            let result=self.call_scoped(r.method,r.args,Some(r.receiver));
            match result{
                Ok(v) if r.await_step=>{
                    state.has_awaited=true;
                    return Transition::Suspend(if r.await_result{v}else{Value::Undefined},Action::Dispose(state));
                }
                Ok(_)=>{},
                Err(e)=>{
                    let reason=self.async_iteration_reason(e);self.async_dispose_error(&mut state,reason);
                    // A sync method used as async fallback returns a rejected
                    // wrapper promise on throw, so it still crosses Await.
                    if r.await_step&&!r.await_result{
                        state.has_awaited=true;
                        return Transition::Suspend(Value::Undefined,Action::Dispose(state));
                    }
                }
            }
        }
        if state.needs_await&&!state.has_awaited{
            state.has_awaited=true;
            return Transition::Suspend(Value::Undefined,Action::Dispose(state));
        }
        Transition::Run(state.completion)
    }
    fn async_dispose_scope(&mut self,outer:usize,inner:usize,completion:ExecResult)->Transition{
        self.current_env=outer;
        let resources=std::mem::take(&mut self.envs[inner].dispose);
        self.release_environment(inner);
        self.async_dispose_next(DisposeContinuation{resources,completion,needs_await:false,has_awaited:false})
    }
    fn async_for_finish(&mut self,f:ForLoop,completion:ExecResult)->Transition{
        let Some(outer)=f.outer else{return Transition::Run(completion);};
        self.async_dispose_scope(outer,self.current_env,completion)
    }
    fn async_for_test(&mut self,task:&mut AsyncIterationTask,f:ForLoop)->Result<Transition,String>{
        let cond=f.cond.clone();
        task.frames.push(Frame::For(f,ForPhase::Test));
        match cond{Some(e)=>self.async_expression_start(task,e,AwaitStmt::Expr),None=>Ok(Transition::Run(ExecResult::Value(Value::Bool(true))))}
    }
    fn async_for_step(&mut self,task:&mut AsyncIterationTask,f:ForLoop,phase:ForPhase,completion:ExecResult)->Result<Transition,String>{
        match phase{
            ForPhase::Init|ForPhase::Update=>{
                if matches!(completion,ExecResult::Value(_)){self.async_for_test(task,f)}
                else{Ok(self.async_for_finish(f,completion))}
            }
            ForPhase::Test=>match completion{
                ExecResult::Value(v) if self.to_bool(v.clone())=>{
                    let body=(*f.body).clone();
                    task.frames.push(Frame::For(f,ForPhase::Body));task.frames.push(Frame::Exec(body));Ok(Transition::Run(normal()))
                }
                ExecResult::Value(_)=>Ok(self.async_for_finish(f,normal())),
                other=>Ok(self.async_for_finish(f,other)),
            },
            ForPhase::Body=>{
                if matches!(&completion,ExecResult::Break(l,_) if l.is_none()||l==&f.label){return Ok(self.async_for_finish(f,normal()));}
                if !(matches!(&completion,ExecResult::Value(_))||matches!(&completion,ExecResult::Continue(l,_) if l.is_none()||l==&f.label)){
                    return Ok(self.async_for_finish(f,completion));
                }
                if let Some(outer)=f.outer{
                    let old=self.current_env;
                    // Await captures the environment; closures from the old
                    // iteration must retain their own let/const bindings.
                    // Resource records are transferred, never duplicated.
                    if self.envs[old].captured{
                        let mut env=Env::new(Some(outer));
                        env.vars=self.envs[old].vars.clone();env.lexical=self.envs[old].lexical.clone();
                        env.constants=self.envs[old].constants.clone();env.const_string_units=self.envs[old].const_string_units.clone();
                        env.dispose=std::mem::take(&mut self.envs[old].dispose);
                        self.current_env=self.envs.len();self.envs.push(env);
                    }
                }
                if let Some(update)=f.update.clone(){
                    task.frames.push(Frame::For(f,ForPhase::Update));
                    self.async_expression_start(task,update,AwaitStmt::Expr)
                }else{self.async_for_test(task,f)}
            }
        }
    }
    fn async_iteration_exec(&mut self, task: &mut AsyncIterationTask, stmt: Stmt) -> Result<Transition, String> {
        let generator=task.generator;
        let nested=|e:&Expr|!super::async_direct::free(e)&&super::suspend_expr::supported(e,generator,true);
        match stmt {
            Stmt::Expr(Expr::Assign{target,op:None,value}) if suspending_pattern(&target,generator,true)=>return self.async_expression_start(task,*value,AwaitStmt::AssignPattern(*target,Box::new(AwaitStmt::Expr))),
            Stmt::Return(Expr::Assign{target,op:None,value}) if suspending_pattern(&target,generator,true)=>return self.async_expression_start(task,*value,AwaitStmt::AssignPattern(*target,Box::new(AwaitStmt::Return))),
            Stmt::Expr(e) if nested(&e)=>return self.async_expression_start(task,e,AwaitStmt::Expr),
            Stmt::Return(e) if nested(&e)=>return self.async_expression_start(task,e,AwaitStmt::Return),
            Stmt::Let{name,init} if nested(&init)=>return self.async_expression_start(task,init,AwaitStmt::Let(name)),
            Stmt::Var{name,init} if nested(&init)=>return self.async_expression_start(task,init,AwaitStmt::Var(name)),
            Stmt::AssignVar{name,init} if nested(&init)=>return self.async_expression_start(task,init,AwaitStmt::AssignVar(name)),
            Stmt::LetDestructure{pattern,init} if nested(&init)||suspending_binding(&pattern,generator,true)=>return self.async_expression_start(task,init,AwaitStmt::LetPattern(pattern)),
            Stmt::VarDestructure{pattern,init} if nested(&init)||suspending_binding(&pattern,generator,true)=>return self.async_expression_start(task,init,AwaitStmt::VarPattern(pattern)),
            Stmt::Using{name,init,is_async} if nested(&init)=>return self.async_expression_start(task,init,AwaitStmt::Using(name,is_async)),
            Stmt::Throw(e) if nested(&e)=>return self.async_expression_start(task,e,AwaitStmt::Throw),
            Stmt::If{cond,then,else_} if nested(&cond)=>return self.async_expression_start(task,cond,AwaitStmt::Condition{then,else_}),
            Stmt::Block(stmts) => {
                let outer = self.current_env;
                let inner = self.envs.len();
                self.envs.push(Env::new(Some(outer)));
                self.current_env = inner;
                task.frames.push(Frame::DisposeScope { outer, inner });
                task.frames.push(Frame::Seq(stmts.into_iter()));
            }
            Stmt::Seq(stmts) => task.frames.push(Frame::Seq(stmts.into_iter())),
            Stmt::If { cond, then, else_ } => {
                match self.eval_expr(cond) {
                    Ok(v) => {
                        if self.to_bool(v) { task.frames.push(Frame::Exec(*then)); }
                        else if let Some(b) = else_ { task.frames.push(Frame::Exec(*b)); }
                    }
                    Err(e) => return Ok(Transition::Run(ExecResult::Throw(self.async_iteration_reason(e)))),
                }
            }
            Stmt::TryCatch { try_block, catch_param, catch_block, finally_block } => {
                task.frames.push(Frame::Try { catch: Some((catch_param, *catch_block)), finally: finally_block.map(|s| *s) });
                task.frames.push(Frame::Exec(*try_block));
            }
            Stmt::TryFinally { try_block, finally_block } => {
                task.frames.push(Frame::Try { catch: None, finally: Some(*finally_block) });
                task.frames.push(Frame::Exec(*try_block));
            }
            Stmt::While { cond, body } => task.frames.push(Frame::While { cond, body }),
            Stmt::DoWhile { cond, body } => {
                task.frames.push(Frame::While { cond, body: body.clone() });
                task.frames.push(Frame::Exec(*body));
            }
            Stmt::For{label,init,cond,update,body}=>{
                let lexical=matches!(init.as_deref(),Some(Stmt::Seq(ss)) if ss.iter().any(|s|matches!(s,Stmt::LexicalHoist{..})));
                let outer=if lexical{let outer=self.current_env;self.current_env=self.push_block_environment(outer);Some(outer)}else{None};
                task.frames.push(Frame::For(ForLoop{label,cond,update,body,outer},ForPhase::Init));
                if let Some(init)=init{task.frames.push(Frame::Exec(*init));}
            }
            Stmt::ForOf { is_await: true, iterable, target, body } => {
                return match self.async_iteration_record(iterable, target, body) {
                    Ok(loop_) => self.async_iteration_next(task,loop_),
                    Err(e) => Ok(Transition::Run(ExecResult::Throw(self.async_iteration_reason(e)))),
                };
            }
            Stmt::ForOf { is_await:false, iterable,target,body } if super::async_direct::statement_suspends(&body,task.generator)||matches!(&target,ForOfTarget::AwaitUsing(_))||matches!(&target,ForOfTarget::Assign(e) if suspending_pattern(e,task.generator,true)) => {
                // Synchronous iteration with a suspending body must not
                // await the iterator result or yielded value itself.
                let r=self.eval_for_head(&target,&body,&iterable).and_then(|v|self.iterator_get(v));
                return match r{
                    Ok(record)=>self.async_iteration_next(task,Loop{record,from_sync:false,is_async:false,target,body}),
                    Err(e)=>Ok(Transition::Run(ExecResult::Throw(self.async_iteration_reason(e)))),
                };
            }
            Stmt::Expr(Expr::Call{callee,args}) if super::async_direct::awaited_call(&callee,&args)=>{
                let reference=(||->Result<(Value,Option<Value>,Option<ObjectRef>),String>{
                    if let Expr::GetProp{obj,key}=*callee{
                        let recv=self.eval_expr(*obj)?;let k=self.eval_expr(*key)?;
                        let f=self.get_prop(recv.clone(),k)?;
                        Ok((f,Some(recv),self.prop_home))
                    }else{Ok((self.eval_expr(*callee)?,None,None))}
                })();
                return Ok(match reference{
                    Ok((f,r,h))=>self.async_iteration_call_args(f,r,h,Vec::new(),args.into_iter()),
                    Err(e)=>Transition::Run(ExecResult::Throw(self.async_iteration_reason(e))),
                });
            }
            Stmt::Expr(Expr::Unary { op: UnOp::YieldStar, arg }) if task.generator=>return self.async_delegate_start(*arg,AwaitStmt::Expr),
            Stmt::Let{name,init:Expr::Unary{op:UnOp::YieldStar,arg}} if task.generator=>return self.async_delegate_start(*arg,AwaitStmt::Let(name)),
            Stmt::Var{name,init:Expr::Unary{op:UnOp::YieldStar,arg}} if task.generator=>return self.async_delegate_start(*arg,AwaitStmt::Var(name)),
            Stmt::AssignVar{name,init:Expr::Unary{op:UnOp::YieldStar,arg}} if task.generator=>return self.async_delegate_start(*arg,AwaitStmt::AssignVar(name)),
            Stmt::Return(Expr::Unary{op:UnOp::YieldStar,arg}) if task.generator=>return self.async_delegate_start(*arg,AwaitStmt::Return),
            Stmt::Expr(Expr::Unary { op: UnOp::Yield, arg }) if task.generator =>
                return Ok(self.async_generator_yield(*arg, AwaitStmt::Expr)),
            Stmt::Let { name, init: Expr::Unary { op: UnOp::Yield, arg } } if task.generator =>
                return Ok(self.async_generator_yield(*arg, AwaitStmt::Let(name))),
            Stmt::Var { name, init: Expr::Unary { op: UnOp::Yield, arg } } if task.generator =>
                return Ok(self.async_generator_yield(*arg, AwaitStmt::Var(name))),
            Stmt::AssignVar { name, init: Expr::Unary { op: UnOp::Yield, arg } } if task.generator =>
                return Ok(self.async_generator_yield(*arg, AwaitStmt::AssignVar(name))),
            Stmt::Return(Expr::Unary { op: UnOp::Yield, arg }) if task.generator =>
                return Ok(self.async_generator_yield(*arg, AwaitStmt::Return)),
            Stmt::Expr(Expr::Unary { op: UnOp::Await, arg }) =>
                return Ok(self.async_iteration_await_stmt(*arg, AwaitStmt::Expr)),
            Stmt::Return(Expr::Unary { op: UnOp::Await, arg }) =>
                return Ok(self.async_iteration_await_stmt(*arg, AwaitStmt::Return)),
            Stmt::Let { name, init: Expr::Unary { op: UnOp::Await, arg } } =>
                return Ok(self.async_iteration_await_stmt(*arg, AwaitStmt::Let(name))),
            Stmt::Var { name, init: Expr::Unary { op: UnOp::Await, arg } } =>
                return Ok(self.async_iteration_await_stmt(*arg, AwaitStmt::Var(name))),
            Stmt::AssignVar { name, init: Expr::Unary { op: UnOp::Await, arg } } =>
                return Ok(self.async_iteration_await_stmt(*arg, AwaitStmt::AssignVar(name))),
            Stmt::Return(expr) if task.generator => return Ok(self.async_iteration_await_stmt(expr, AwaitStmt::Return)),
            other => {
                let result = self.exec_stmt_inner(&other);
                return Ok(Transition::Run(self.async_iteration_completion(result)));
            }
        }
        Ok(Transition::Run(normal()))
    }

    fn async_iteration_finally(&mut self, task: &mut AsyncIterationTask, completion: ExecResult, finally: Option<Stmt>) -> Transition {
        if let Some(fin) = finally {
            task.frames.push(Frame::Finally(completion));
            task.frames.push(Frame::Exec(fin));
            Transition::Run(normal())
        } else {
            Transition::Run(completion)
        }
    }

    fn async_iteration_drive(&mut self, id: ObjectRef, mut task: AsyncIterationTask, mut transition: Transition) -> Result<(), String> {
        loop {
            transition = match transition {
                Transition::Yield(value, resume) => {
                    let result = self.make_iter_result(value, false);
                    self.call(task.cap.resolve, vec![result])?;
                    self.capture_environment(self.current_env);
                    let q = self.async_generator_queues.get_mut(&id.0).unwrap();
                    q.busy = false;
                    q.idle = Some(GeneratorIdle { env: self.current_env, home: task.home, frames: task.frames, resume: Some(resume) });
                    self.async_generator_pump(id)?;
                    return Ok(());
                }
                Transition::Suspend(value, action) => {
                    let result = self.promise_await_intrinsic(value, Self::async_iteration_callback(id, false), Self::async_iteration_callback(id, true));
                    match result {
                        Ok(()) => {
                            task.env = self.current_env;
                            self.capture_environment(task.env);
                            task.pending = Some(action);
                            self.async_iteration_tasks.insert(id.0, task);
                            return Ok(());
                        }
                        Err(e) => {
                            let reason = self.async_iteration_reason(e);
                            self.async_iteration_action(&mut task, action, true, reason)?
                        }
                    }
                }
                Transition::Run(completion) => {
                    let Some(frame) = task.frames.pop() else {
                        if task.generator {
                            match completion {
                                ExecResult::Throw(v) => { self.call(task.cap.reject, vec![v])?; }
                                ExecResult::Return(v) => { let r = self.make_iter_result(v, true); self.call(task.cap.resolve, vec![r])?; }
                                ExecResult::Value(_) => { let r = self.make_iter_result(Value::Undefined, true); self.call(task.cap.resolve, vec![r])?; }
                                _ => { let e = self.make_type_error("invalid async generator completion"); self.call(task.cap.reject, vec![e])?; }
                            }
                            let q = self.async_generator_queues.get_mut(&id.0).unwrap();
                            q.completed = true; q.busy = false;
                            self.async_generator_pump(id)?;
                            return Ok(());
                        }
                        let (function, value) = match completion {
                            ExecResult::Value(_) => (task.cap.resolve, Value::Undefined),
                            ExecResult::Return(v) => (task.cap.resolve, v),
                            ExecResult::Throw(v) => (task.cap.reject, v),
                            _ => (task.cap.reject, self.make_type_error("invalid async control completion")),
                        };
                        self.call(function, vec![value])?;
                        return Ok(());
                    };
                    match frame {
                        Frame::Exec(stmt) => {
                            if matches!(completion, ExecResult::Value(_)) {
                                self.async_iteration_exec(&mut task, stmt)?
                            } else { Transition::Run(completion) }
                        }
                        Frame::Seq(mut ss) => {
                            if matches!(completion, ExecResult::Value(_)) {
                                if let Some(stmt) = ss.next() {
                                    task.frames.push(Frame::Seq(ss));
                                    task.frames.push(Frame::Exec(stmt));
                                    Transition::Run(normal())
                                } else { Transition::Run(completion) }
                            } else { Transition::Run(completion) }
                        }
                        Frame::Scope { outer, inner } => {
                            self.current_env = outer;
                            self.release_environment(inner);
                            Transition::Run(completion)
                        }
                        Frame::DisposeScope { outer, inner } => self.async_dispose_scope(outer,inner,completion),
                        Frame::Try { catch, finally } => {
                            match (completion, catch) {
                                (ExecResult::Throw(v), Some((param, block))) => {
                                    let outer = self.current_env;
                                    let inner = self.envs.len();
                                    let mut env = Env::new(Some(outer));
                                    if let Some(param) = param { env.vars.insert(param, v); }
                                    self.envs.push(env);
                                    self.current_env = inner;
                                    task.frames.push(Frame::AfterCatch(finally));
                                    task.frames.push(Frame::Scope { outer, inner });
                                    task.frames.push(Frame::Exec(block));
                                    Transition::Run(normal())
                                }
                                (completion, _) => self.async_iteration_finally(&mut task, completion, finally),
                            }
                        }
                        Frame::AfterCatch(fin) => self.async_iteration_finally(&mut task, completion, fin),
                        Frame::Finally(prior) => Transition::Run(if matches!(completion, ExecResult::Value(_)) { prior } else { completion }),
                        Frame::LoopBody(loop_) => match completion {
                            ExecResult::Value(_) | ExecResult::Continue(None,_) => self.async_iteration_next(&mut task,loop_)?,
                            ExecResult::Break(None,_) => self.async_iteration_close(loop_, normal())?,
                            other => self.async_iteration_close(loop_, other)?,
                        },
                        Frame::Pattern(p)=>match completion{
                            ExecResult::Value(v)=>self.async_pattern_drive(&mut task,p,v)?,
                            other=>self.async_pattern_close(p,other),
                        },
                        Frame::For(f,phase)=>self.async_for_step(&mut task,f,phase,completion)?,
                        Frame::While { cond, body } => match completion {
                            ExecResult::Value(_) | ExecResult::Continue(None,_) => {
                                let expr=cond.clone();
                                task.frames.push(Frame::WhileTest{cond,body});
                                self.async_expression_start(&mut task,expr,AwaitStmt::Expr)?
                            }
                            ExecResult::Break(None,_) => Transition::Run(normal()),
                            other => Transition::Run(other),
                        },
                        Frame::WhileTest{cond,body}=>match completion{
                            ExecResult::Value(v) if self.to_bool(v.clone())=>{
                                task.frames.push(Frame::While{cond,body:body.clone()});
                                task.frames.push(Frame::Exec(*body));Transition::Run(normal())
                            }
                            ExecResult::Value(_)=>Transition::Run(normal()),
                            other=>Transition::Run(other),
                        },
                    }
                }
            };
        }
    }
}
