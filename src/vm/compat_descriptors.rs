//! Ordinary, callback-free bridge for Object.defineProperties and
//! Object.create's descriptor argument. Reuses the VM's canonical heap
//! descriptors and property-definition machinery; no reference-tier execution.
use crate::reference::interpreter::Value;
use crate::runtime::object::PropertyDesc;
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_classes::PropOutcome;

// Fail-closed signals from this bridge. They are **not** guest errors: the
// caller (`ops_async`'s `Object.defineProperties` / `Object.create` arms)
// retries through `vm_define_properties_resumable`, which performs the same
// operation with the resumable Reflect continuation. `vm_define_many_can_resume`
// recognises exactly the constants below.
//
// Every one of them is prefixed with a JS error kind on purpose: an `Err`
// with no kind prefix is a *hard* error in this engine (`js_exception` returns
// `None`, no handler runs, the driver exits 1), so a guest-level failure would
// kill the process and `try/catch` would never see it. With the prefix, even a
// future reachability change can only surface a catchable `TypeError`.
pub(crate) const DEFINE_MANY_PROXY_DESCRIPTOR: &str =
    "TypeError: Object.defineProperties descriptor proxy requires a continuation";
pub(crate) const DEFINE_MANY_DESCRIPTOR_GETTER: &str =
    "TypeError: Object.defineProperties descriptor getter requires a continuation";
pub(crate) const DEFINE_MANY_PROXY: &str =
    "TypeError: Object.defineProperties proxy requires a continuation";
pub(crate) const DEFINE_MANY_SYMBOL_KEY: &str =
    "TypeError: Object.defineProperties symbol key requires a continuation";
pub(crate) const DEFINE_MANY_PROPERTIES_GETTER: &str =
    "TypeError: Object.defineProperties properties getter requires a continuation";
pub(crate) const DEFINE_MANY_ARRAY_LENGTH: &str =
    "TypeError: Object.defineProperties array length conversion requires a continuation";
pub(crate) const DEFINE_MANY_EXOTIC_OPERATION: &str =
    "TypeError: Object.defineProperties target requires a continuation";

impl Interpreter {
    /// ToPropertyDescriptor for ordinary objects without guest callbacks.
    /// Accessors/proxies in the *descriptor chain* are deliberately refused;
    /// the call dispatcher must handle those with a resumable continuation.
    fn vm_read_plain_property_descriptor(&mut self, source: Value) -> Result<PropertyDesc, String> {
        if !self.reflect_object(&source) {
            return Err("TypeError: Property description must be an object".into());
        }
        let mut out = PropertyDesc::default();
        for field in ["enumerable", "configurable", "value", "writable", "get", "set"] {
            let key = Value::String(field.into());
            let present = self.vm_has_prop_until_proxy(source.clone(), &key)?;
            match present {
                Ok(false) => continue,
                Ok(true) => {},
                Err(_) => return Err(DEFINE_MANY_PROXY_DESCRIPTOR.into()),
            }
            let value = match self.vm_get_until_proxy(source.clone(), &key, source.clone())? {
                Ok(PropOutcome::Value(v)) => v,
                Ok(PropOutcome::Getter(..)) | Err(_) => {
                    return Err(DEFINE_MANY_DESCRIPTOR_GETTER.into());
                }
            };
            match field {
                "enumerable" => out.enumerable = Some(crate::vm::helpers::to_boolean_heap(&self.heap, &value)),
                "configurable" => out.configurable = Some(crate::vm::helpers::to_boolean_heap(&self.heap, &value)),
                "value" => out.value = Some(value),
                "writable" => out.writable = Some(crate::vm::helpers::to_boolean_heap(&self.heap, &value)),
                "get" => {
                    if !matches!(value, Value::Undefined) && !self.reflect_callable(&value) {
                        return Err("TypeError: Getter must be callable".into());
                    }
                    out.get = Some(value);
                }
                "set" => {
                    if !matches!(value, Value::Undefined) && !self.reflect_callable(&value) {
                        return Err("TypeError: Setter must be callable".into());
                    }
                    out.set = Some(value);
                }
                _ => unreachable!(),
            }
        }
        if out.accessor() && out.data() {
            return Err("TypeError: invalid property descriptor: accessor and value/writable".into());
        }
        Ok(out)
    }

    /// ECMAScript ObjectDefineProperties ordinary path:
    /// collect/validate EVERY descriptor BEFORE the first target mutation.
    /// This preserves the spec's two-phase ordering for bad later descriptors.
    pub(crate) fn vm_define_properties_ordinary(&mut self, target: Value, props: Value) -> Result<Value, String> {
        let Value::Object(target_o) = &target else {
            // ES 20.1.2.3.1 step 1. The dispatcher already rejects a
            // non-object target with this exact wording; keep it node-identical
            // here so this defensive arm can never surface internal text.
            return Err("TypeError: Object.defineProperties called on non-object".into());
        };
        let Value::Object(source_o) = &props else {
            return Err("TypeError: properties argument is not an object".into());
        };
        if self.vm_is_proxy(&props) || self.vm_is_proxy(&target) {
            return Err(DEFINE_MANY_PROXY.into());
        }
        // This bridge handles the string-keyed ordinary subset. Never silently
        // skip own symbol properties: let the full Reflect continuation handle them.
        let source_shape_id = self.heap.get(*source_o).shape_id;
        let has_symbols = self.heap.get_shape(source_shape_id).is_some_and(|shape|
            shape.field_names.iter().any(|n| n.starts_with("@@symbol:") || n.starts_with("@@sym:")));
        if has_symbols {
            return Err(DEFINE_MANY_SYMBOL_KEY.into());
        }
        let names = self.own_enumerable_names(*source_o)?;
        let mut definitions = Vec::with_capacity(names.len());
        for name in names {
            let key = crate::vm::helpers::key_storage_value(&name);
            let descriptor = match self.vm_get_until_proxy(props.clone(), &key, props.clone())? {
                Ok(PropOutcome::Value(v)) => v,
                Ok(PropOutcome::Getter(..)) | Err(_) => {
                    return Err(DEFINE_MANY_PROPERTIES_GETTER.into());
                }
            };
            let normalized = self.vm_read_plain_property_descriptor(descriptor)?;
            definitions.push((name, normalized));
        }
        // ArraySetLength performs observable object ToNumber. This is the
        // pre-mutation gate: call the VM Reflect continuation before ANY
        // descriptor is committed; never replay earlier writes/getters.
        if crate::vm::helpers::is_array(&self.heap, *target_o) &&
            definitions.iter().any(|(key, desc)|key=="length" &&
                desc.value.as_ref().is_some_and(|v|self.reflect_object(v))) {
            return Err(DEFINE_MANY_ARRAY_LENGTH.into());
        }
        // The retry through `vm_define_properties_resumable` re-reads the
        // source, so it may only be requested while NOTHING has been committed
        // to the target yet: a replay of an already-applied descriptor would
        // run the source's getters a second time. `applied` enforces that.
        let mut applied = 0usize;
        for (key, descriptor) in definitions {
            match self.vm_apply_normalized_descriptor(*target_o, &key, &descriptor)? {
                Some(true) => applied += 1,
                Some(false) => {
                    // Ordinary [[DefineOwnProperty]] refused. node separates
                    // "property exists but is not configurable" from "object is
                    // not extensible"; the target's own-property test tells
                    // them apart.
                    let key_v = crate::vm::helpers::key_storage_value(&key);
                    let own = self.vm_has_own_prop(
                        Value::Object(*target_o), key_v)?;
                    let shown = crate::vm::helpers::render(&crate::vm::helpers::key_storage_value(&key));
                    return Err(if own {
                        format!("TypeError: Cannot redefine property: {shown}")
                    } else {
                        format!("TypeError: Cannot define property {shown}, object is not extensible")
                    });
                }
                None if applied == 0 => return Err(DEFINE_MANY_EXOTIC_OPERATION.into()),
                None => {
                    let shown = crate::vm::helpers::render(&crate::vm::helpers::key_storage_value(&key));
                    return Err(format!(
                        "TypeError: Cannot define property {shown} on this target"));
                }
            }
        }
        Ok(target)
    }
}
