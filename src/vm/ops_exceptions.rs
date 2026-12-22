// JX-VM Exception Operations — Phase 2 (spec/bytecode-semantics.md §1.8)
//
// Throw/catch run on the frame's static handler table (vm/bytecode.rs
// `Handler`): `Throw` unwinds to the innermost handler whose protected range
// contains the throwing PC; the handler block starts with `Catch`, which
// binds the pending exception. try/finally lowers to the standard pattern —
// the finally body is duplicated on the normal path, and the exceptional path
// is a handler that runs the finally body and rethrows the pending value
// (see `finally_handler` below). `iterator_close` implements for-of abrupt
// completion: call the iterator's `return` method if present.

use crate::reference::interpreter::Value;
use crate::vm::bytecode::{BytecodeModule, Handler, Pc};
use crate::vm::interpreter::Interpreter;
use crate::vm::opcodes::Reg;

/// Build one handler-table entry (protected range [start, end) → handler
/// block starting with `Catch` binding to `catch_reg`).
pub fn handler(start: Pc, end: Pc, handler: Pc, catch_reg: Reg) -> Handler {
    Handler { start, end, handler, catch_reg }
}

/// The exceptional-path handler for a try/finally whose finally body lives in
/// the block at `finally_pc`: the handler runs the finally body and then
/// rethrows, so the protected range should cover the try body and the
/// handler's own range must NOT cover the finally block (avoid re-entry).
pub fn finally_handler(try_start: Pc, try_end: Pc, finally_pc: Pc, catch_reg: Reg) -> Handler {
    Handler { start: try_start, end: try_end, handler: finally_pc, catch_reg }
}

impl Interpreter {
    /// IteratorClose GetMethod uses ordinary [[Get]], including accessors
    /// and Proxy traps. Keep the receiver rooted on the caller while guest
    /// code runs, and retain the original throw completion if close fails.
    pub fn vm_iterator_close(
        &mut self,
        module: &BytecodeModule,
        iter: Value,
        throwing: bool,
    ) -> Result<bool, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::PropOutcome;
        let caller = self.frames.len().checked_sub(1).ok_or("missing iterator close caller")?;
        let key = Value::String("return".into());
        let outcome = if self.vm_is_proxy(&iter) {
            self.vm_proxy_opcode(module, "Reflect.get", vec![iter.clone(), key], false)
        } else {
            match self.vm_get_prop_or_accessor(iter.clone(), key) {
                Ok(PropOutcome::Value(v)) => Ok(BuiltinOutcome::Direct(v)),
                Ok(PropOutcome::Getter(f, recv)) => self.call_function_value(module, f, recv, Vec::new()),
                Err(e) => Err(e),
            }
        };
        match outcome {
            Ok(BuiltinOutcome::Direct(ret)) => self.vm_iterator_close_value(module, iter, ret, throwing),
            Ok(BuiltinOutcome::Pushed) => {
                self.frames[caller].pending_iter_proto = Some(crate::vm::interpreter::PendingIterProto::ReturnGetter { iter, throwing });
                Ok(true)
            }
            Ok(BuiltinOutcome::Raise(v)) => {
                if throwing { Ok(false) } else { self.unwind(module, v)?; Ok(true) }
            }
            Err(e) if throwing && crate::vm::helpers::js_exception(&e).is_some() => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Dispatch the resolved return method through the same guest-call
    /// protocol as other callbacks (including bound and Proxy callables).
    pub(crate) fn vm_iterator_close_value(
        &mut self,
        module: &BytecodeModule,
        iter: Value,
        ret: Value,
        throwing: bool,
    ) -> Result<bool, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        if matches!(ret, Value::Undefined | Value::Null) { return Ok(false); }
        if !self.reflect_callable(&ret) {
            return if throwing { Ok(false) } else { Err("TypeError: iterator's `return` method is not callable".into()) };
        }
        let caller = self.frames.len().checked_sub(1).ok_or("missing iterator close caller")?;
        match self.call_function_value(module, ret, iter, Vec::new()) {
            Ok(BuiltinOutcome::Direct(r)) => { self.check_close_result(r, throwing)?; Ok(false) }
            Ok(BuiltinOutcome::Pushed) => {
                self.frames[caller].pending_iter_proto = Some(crate::vm::interpreter::PendingIterProto::CloseMethod { throwing });
                Ok(true)
            }
            Ok(BuiltinOutcome::Raise(v)) => {
                if throwing { Ok(false) } else { self.unwind(module, v)?; Ok(true) }
            }
            Err(e) if throwing && crate::vm::helpers::js_exception(&e).is_some() => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Spec IteratorClose: the close method's result must be an Object.
    /// A non-Object result is a TypeError — discarded when the original
    /// completion was a throw (test262 for-of/iterator-close-non-object.js).
    /// The message embeds ToString(result), matching node exactly
    /// ("Iterator result null is not an object").
    pub(crate) fn check_close_result(&mut self, r: Value, throwing: bool) -> Result<(), String> {
        if throwing || (matches!(r, Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. })
            && crate::vm::helpers::bigint_digits(&self.heap, &r).is_none()) {
            return Ok(());
        }
        Err(format!(
            "TypeError: Iterator result {} is not an object",
            self.render_val(&r)
        ))
    }
}
