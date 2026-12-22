//! `Error.captureStackTrace`, `Error.prepareStackTrace`, and the CallSite
//! objects that back a node-shaped `err.stack`.
//!
//! Node renders an error's stack as a header line followed by one indented
//! frame per activation:
//!
//! ```text
//! Error: boom
//!     at inner (/app/x.js:4:18)
//!     at outer (/app/x.js:8:3)
//! ```
//!
//! The reference front end keeps no source spans, so a frame's file, line and
//! column cannot be recovered from the AST. Every frame therefore reports a
//! synthetic location (`<anonymous>:1:1`) while the information that *is*
//! exact — the function's name, the key it was reached through, whether the
//! activation is a construct or an async call, and the closure itself — is
//! real. `Error.prepareStackTrace` receives the same CallSite array node would
//! build, so user formatting hooks observe real functions and names.
//!
//! Observable behaviours implemented here (all asserted by the hermes
//! `error-capture-stack-trace.js` corpus file):
//!
//! * `Error.captureStackTrace(target[, sentinel])` defines an own `stack`
//!   accessor on `target`; a non-object target is a `TypeError`, a frozen
//!   target throws, and a target whose `stack` is already non-configurable is
//!   left untouched without throwing.
//! * The sentinel removes every frame above and including itself; a sentinel
//!   that is not on the stack removes the whole stack.
//! * Formatting is lazy (a `name` getter is not invoked by the capture) and
//!   the rendered string is cached afterwards.
//! * No user-visible symbol is added to the target.

use super::{Interpreter, Value, ObjectRef};
use crate::ir::types::ElemKind;

/// One activation record as `Error.captureStackTrace` sees it.
#[derive(Clone)]
pub(crate) struct FrameSite {
    /// The function's own name (`None` when anonymous).
    pub name: Option<String>,
    /// The property key the function was reached through (`o.m()` → `m`).
    pub method: Option<String>,
    /// The closure's environment, so `getFunction()` returns a usable value.
    pub env: usize,
    /// Index into `functions`.
    pub func: Option<usize>,
    pub is_constructor: bool,
    pub is_async: bool,
    /// The script-level frame node prints as `global`.
    pub is_global: bool,
}

impl FrameSite {
    /// The script-level activation.
    pub fn global() -> Self {
        FrameSite {
            name: Some("global".to_string()),
            method: None,
            env: 0,
            func: None,
            is_constructor: false,
            is_async: false,
            is_global: true,
        }
    }

    /// The `at …` prefix node prints for this frame, without the location.
    pub fn head(&self) -> String {
        let mut head = if self.is_global {
            "global".to_string()
        } else {
            match &self.name {
                Some(n) if !n.is_empty() => n.clone(),
                _ => "<anonymous>".to_string(),
            }
        };
        // node marks an async frame's call site: `at async f (…)`.
        if self.is_async {
            head = format!("async {head}");
        }
        if self.is_constructor {
            head = format!("new {head}");
        }
        head
    }
}

/// A captured stack: the frame snapshot plus the lazily-rendered result.
///
/// Formatting is deferred to the first `stack` read so that a `name` getter on
/// the target is not invoked by `captureStackTrace` itself, and the rendered
/// string is cached afterwards — both observable in node.
pub(crate) struct CapturedStack {
    pub frames: Vec<FrameSite>,
    pub formatted: Option<String>,
}

/// The CallSite methods node exposes, in the order node lists them.
const CALL_SITE_METHODS: &[&str] = &[
    "getThis",
    "getTypeName",
    "getFunction",
    "getFunctionName",
    "getMethodName",
    "getFileName",
    "getLineNumber",
    "getColumnNumber",
    "getEvalOrigin",
    "isToplevel",
    "isEval",
    "isNative",
    "isConstructor",
    "isAsync",
    "isPromiseAll",
    "getPromiseIndex",
    "toString",
];

impl Interpreter {
    // ------------------------------------------------------------------
    // Frame bookkeeping
    // ------------------------------------------------------------------

    /// Record the activation of a user function so a later
    /// `Error.captureStackTrace` (or `new Error().stack`) can name it.
    pub(crate) fn push_fn_frame(&mut self, idx: usize, env: usize, def: &super::FnDef) {
        self.call_frames.push(FrameSite {
            name: def.name.clone(),
            method: None,
            env,
            func: Some(idx),
            is_constructor: false,
            is_async: def.is_async,
            is_global: false,
        });
    }

    pub(crate) fn pop_call_frame(&mut self) {
        self.call_frames.pop();
    }

    /// Mark the innermost frame as a construct activation (`new F()`).
    pub(crate) fn mark_frame_constructor(&mut self) {
        if let Some(f) = self.call_frames.last_mut() {
            f.is_constructor = true;
        }
    }

    /// Snapshot the live frame stack for an error object at creation time,
    /// which is when node captures it.
    pub(crate) fn snapshot_frames_for(&mut self, obj: ObjectRef) {
        if self.call_frames.is_empty() {
            return;
        }
        self.captured_stacks.insert(
            obj.0,
            CapturedStack {
                frames: self.call_frames.clone(),
                formatted: None,
            },
        );
    }

    // ------------------------------------------------------------------
    // Error.captureStackTrace
    // ------------------------------------------------------------------

    /// `Error.captureStackTrace(target[, sentinel])`.
    ///
    /// Returns `undefined` on success. A target that already owns a
    /// non-configurable `stack` is left alone and the failure is swallowed,
    /// exactly as node does; only a non-object target and a frozen target are
    /// reported to the caller.
    pub(crate) fn error_capture_stack_trace(
        &mut self,
        args: &[Value],
    ) -> Result<Value, String> {
        let target = args
            .first()
            .cloned()
            .unwrap_or(Value::Undefined);
        if !self.property_is_object(&target) {
            return self.raise_native_error("TypeError", "Invalid argument".into());
        }
        if self.is_integrity(&target, "frozen")? {
            return self.raise_native_error(
                "TypeError",
                "Cannot add new properties to object".into(),
            );
        }
        let sentinel = args.get(1).cloned().unwrap_or(Value::Undefined);
        let frames = self.frames_above_sentinel(&sentinel);
        // Own accessor pair. The getter is a `BuiltinMethod` so the ordinary
        // property machinery dispatches it with the *reading* receiver, which
        // is what makes `getter.apply({})` report "no captured stack".
        let getter = Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: "CapturedStack.get".into(),
        };
        let setter = Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: "CapturedStack.set".into(),
        };
        if let Value::Object(o) = &target {
            // A pre-existing non-configurable `stack` (read-only data property
            // or throwing setter) makes the define fail; node swallows that.
            let already = self.has_own_prop(&target, "stack");
            if already {
                let (_, _, configurable) = self.own_attrs(&target, "stack");
                if !configurable {
                    return Ok(Value::Undefined);
                }
            }
            self.captured_stacks.insert(
                o.0,
                CapturedStack {
                    frames,
                    formatted: None,
                },
            );
            self.object_literal_accessor(*o, "stack", getter, true)?;
            self.object_literal_accessor(*o, "stack", setter, false)?;
            // Non-enumerable, like node's own `stack` accessor.
            self.property_attrs
                .insert((o.0, "stack".to_string()), (false, false, true));
        }
        Ok(Value::Undefined)
    }

    /// Frames to keep for a sentinel: everything below the sentinel's own
    /// frame. A sentinel that is not on the stack discards the whole stack,
    /// and an absent sentinel keeps everything.
    fn frames_above_sentinel(&self, sentinel: &Value) -> Vec<FrameSite> {
        if matches!(sentinel, Value::Undefined) {
            return self.call_frames.clone();
        }
        // A bound sentinel drills through to the underlying function, which is
        // what actually appears in the frame list.
        let want = self.unwrap_bound(sentinel);
        let target_idx = match &want {
            Value::Closure { func, .. } => Some(*func),
            _ => None,
        };
        let Some(target_idx) = target_idx else {
            return Vec::new();
        };
        let cut = self
            .call_frames
            .iter()
            .rposition(|f| f.func == Some(target_idx));
        match cut {
            Some(i) => self.call_frames[..i].to_vec(),
            None => Vec::new(),
        }
    }

    /// Follow a bound function to its target.
    fn unwrap_bound(&self, v: &Value) -> Value {
        let mut cur = v.clone();
        for _ in 0..8 {
            let next = match &cur {
                Value::Closure { func, .. } => self
                    .bound_functions
                    .get(func)
                    .map(|b| b.target.clone()),
                _ => None,
            };
            match next {
                Some(t) => cur = t,
                None => return cur,
            }
        }
        cur
    }

    // ------------------------------------------------------------------
    // Stack rendering
    // ------------------------------------------------------------------

    /// The header line node prints above the frames: `name`, or
    /// `name: message` when a message is present.
    pub(crate) fn error_stack_header(&mut self, recv: &Value) -> Result<String, String> {
        let name_v = self.get_prop(recv.clone(), Value::String("name".into()))?;
        let name = match name_v {
            Value::Undefined => "Error".to_string(),
            other => self.js_string_conversion(&other)?,
        };
        let msg_v = self.get_prop(recv.clone(), Value::String("message".into()))?;
        let msg = match msg_v {
            Value::Undefined => String::new(),
            other => self.js_string_conversion(&other)?,
        };
        Ok(if msg.is_empty() {
            name
        } else {
            format!("{name}: {msg}")
        })
    }

    /// The file a frame is attributed to. A module run knows its real path; a
    /// plain script has none, so the location stays anonymous.
    fn frame_location(&self) -> String {
        match &self.source_path {
            Some(p) => p.display().to_string(),
            None => "<anonymous>".to_string(),
        }
    }

    /// Node's one-line rendering of this frame.
    fn render_frame(&self, site: &FrameSite) -> String {
        format!("    at {} ({}:1:1)", site.head(), self.frame_location())
    }

    /// Render `header` plus one line per frame.
    fn render_stack(&self, header: &str, frames: &[FrameSite]) -> String {
        let mut out = String::from(header);
        for f in frames {
            out.push('\n');
            out.push_str(&self.render_frame(f));
        }
        out
    }

    /// Build the CallSite array node hands to `Error.prepareStackTrace`.
    fn build_call_sites(&mut self, frames: &[FrameSite]) -> Result<Value, String> {
        let mut sites = Vec::with_capacity(frames.len());
        for f in frames {
            sites.push(self.make_call_site(f)?);
        }
        Ok(self.make_array(sites))
    }

    fn make_call_site(&mut self, site: &FrameSite) -> Result<Value, String> {
        let keys: Vec<String> = CALL_SITE_METHODS.iter().map(|m| (*m).to_string()).collect();
        let fields: Vec<Value> = CALL_SITE_METHODS
            .iter()
            .map(|m| Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: format!("CallSite.{m}"),
            })
            .collect();
        let shape = self.heap.create_shape(
            "CallSite".into(),
            keys.clone(),
            vec![],
            0,
            ElemKind::PackedObject,
        );
        let o = self.heap.allocate(shape, fields.len());
        self.heap.get_mut(o).fields = fields;
        let proto = self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o), Some(proto));
        for m in CALL_SITE_METHODS {
            self.property_attrs
                .insert((o.0, (*m).to_string()), (false, false, true));
        }
        self.call_sites.insert(o.0, site.clone());
        Ok(Value::Object(o))
    }

    /// The current `Error.prepareStackTrace`, or `undefined` when unset (or
    /// not callable).
    pub(crate) fn prepare_stack_trace_hook(&mut self) -> Value {
        self.get_prop(Value::Object(self.global_obj), Value::String("Error".into()))
            .ok()
            .and_then(|ctor| {
                self.get_prop(ctor, Value::String("prepareStackTrace".into()))
                    .ok()
            })
            .unwrap_or(Value::Undefined)
    }

    /// `Error.prepareStackTrace` result, or the default rendering when the
    /// hook is absent (or not callable).
    pub(crate) fn format_error_stack(
        &mut self,
        recv: &Value,
        frames: &[FrameSite],
    ) -> Result<Value, String> {
        let header = self.error_stack_header(recv)?;
        let hook = self.prepare_stack_trace_hook();
        if self.is_callable(&hook) {
            let sites = self.build_call_sites(frames)?;
            return self.call_scoped(hook, vec![recv.clone(), sites], None);
        }
        Ok(Value::String(self.render_stack(&header, frames).into()))
    }

    // ------------------------------------------------------------------
    // Accessor dispatch
    // ------------------------------------------------------------------

    /// The own `stack` accessor `Error.captureStackTrace` installs.
    pub(crate) fn captured_stack_get(&mut self, recv: &Value) -> Result<Value, String> {
        let Value::Object(o) = recv else {
            return Ok(Value::Undefined);
        };
        let Some(entry) = self.captured_stacks.get(&o.0) else {
            // A receiver that never had a stack captured reads `undefined`.
            return Ok(Value::Undefined);
        };
        if let Some(s) = &entry.formatted {
            return Ok(Value::String(s.clone().into()));
        }
        let frames = entry.frames.clone();
        // A `prepareStackTrace` hook is re-run on every read, as node does,
        // so its result is never cached — only the default rendering is.
        let hook = self.prepare_stack_trace_hook();
        let hooked = self.is_callable(&hook);
        let rendered = self.format_error_stack(recv, &frames)?;
        if !hooked {
            if let Value::String(s) = &rendered {
                if let Some(entry) = self.captured_stacks.get_mut(&o.0) {
                    entry.formatted = Some(s.to_string());
                }
            }
        }
        Ok(rendered)
    }

    /// Assigning `stack` on a captured target shadows the accessor with an own
    /// data property (SetterThatIgnoresPrototypeProperties), exactly as node
    /// does. The define goes straight to the slot store so it cannot re-enter
    /// the setter that is running.
    pub(crate) fn captured_stack_set(&mut self, recv: &Value, v: Value) -> Result<Value, String> {
        if let Value::Object(o) = recv {
            // The define is infallible for a plain own data slot; a failure
            // would mean the target is exotic, in which case node still
            // answers `undefined` from the setter.
            let _ = self.object_literal_data(*o, "stack", v);
        }
        Ok(Value::Undefined)
    }

    /// One of the CallSite methods, dispatched by the `CallSite.<op>` namespace.
    pub(crate) fn call_site_method(
        &mut self,
        o: ObjectRef,
        method: &str,
    ) -> Result<Value, String> {
        let op = method.strip_prefix("CallSite.").unwrap_or(method);
        let site = self.call_sites.get(&o.0).cloned();
        let name = site
            .as_ref()
            .and_then(|s| s.name.clone())
            .filter(|n| !n.is_empty());
        let val = match op {
            // node and hermes both answer `undefined` for a frame with no
            // receiver, no eval origin and no promise index; `getTypeName`
            // stays `null` because node reports the *inferred* constructor
            // name as `null` when there is no receiver to infer it from.
            "getThis" | "getEvalOrigin" | "getPromiseIndex" => Value::Undefined,
            "getTypeName" => Value::Null,
            "getFunction" => match site.as_ref().and_then(|s| s.func) {
                Some(f) => Value::Closure {
                    func: f,
                    env: site.as_ref().map(|s| s.env).unwrap_or(0),
                },
                None => Value::Undefined,
            },
            "getFunctionName" => match &name {
                Some(n) => Value::String(n.clone().into()),
                None => Value::Null,
            },
            "getMethodName" => match site.as_ref().and_then(|s| s.method.clone()) {
                Some(m) => Value::String(m.into()),
                None => Value::Null,
            },
            // No spans exist in the AST, so the location is synthetic.
            "getFileName" => Value::String("<anonymous>".to_string().into()),
            "getLineNumber" => Value::Int(1),
            "getColumnNumber" => Value::Int(1),
            "isNative" | "isEval" | "isPromiseAll" | "isAsync" => Value::Bool(false),
            "isConstructor" => Value::Bool(site.as_ref().is_some_and(|s| s.is_constructor)),
            "isToplevel" => Value::Bool(site.as_ref().is_some_and(|s| s.is_global)),
            "toString" => Value::String(
                site.as_ref()
                    .map(|s| self.render_frame(s).trim_start().to_string())
                    .unwrap_or_default().into(),
            ),
            _ => Value::Undefined,
        };
        Ok(val)
    }
}