//! Function-body call semantics for the reference interpreter.
use super::{ExecResult, Interpreter, Stmt, Value};

impl Interpreter {
    /// Run a function body for a call: an explicit `return v` yields `v`;
    /// falling off the end yields `undefined` (ES — a function without a
    /// `return` statement returns undefined, NOT the last statement's
    /// completion value). Concise arrow bodies are lowered to
    /// `Stmt::Return(expr)`, so they are unaffected.
    pub(crate) fn exec_fn_body(&mut self, body: &Stmt) -> Result<Value, String> {
        match self.exec_stmt_inner(body)? {
            ExecResult::Return(v) => Ok(v),
            ExecResult::Value(_) => Ok(Value::Undefined),
            ExecResult::Throw(v) => {
                let msg = self.uncaught_err(&v);
                self.pending_exception = Some(v);
                Err(msg)
            }
            ExecResult::Break(..) => Err("break outside loop".into()),
            ExecResult::Continue(..) => Err("continue outside loop".into()),
        }
    }
}
