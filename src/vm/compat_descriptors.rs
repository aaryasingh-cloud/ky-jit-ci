//! Ordinary, callback-free bridge for Object.defineProperties and
//! Object.create's descriptor argument. Reuses the VM's canonical heap
//! descriptors and property-definition machinery; no reference-tier execution.
use crate::reference::interpreter::Value;
use crate::runtime::object::PropertyDesc;
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_classes::PropOutcome;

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
                Err(_) => return Err("VM continuation required for descriptor proxy".into()),
            }
            let value = match self.vm_get_until_proxy(source.clone(), &key, source.clone())? {
                Ok(PropOutcome::Value(v)) => v,
                Ok(PropOutcome::Getter(..)) | Err(_) => {
                    return Err("VM continuation required for descriptor getter".into());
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
            return Err("VM continuation required for exotic defineProperties target".into());
        };
        let Value::Object(source_o) = &props else {
            return Err("TypeError: properties argument is not an object".into());
        };
        if self.vm_is_proxy(&props) || self.vm_is_proxy(&target) {
            return Err("VM continuation required for defineProperties proxy".into());
        }
        // This bridge handles the string-keyed ordinary subset. Never silently
        // skip own symbol properties: let the full Reflect continuation handle them.
        let source_shape_id = self.heap.get(*source_o).shape_id;
        let has_symbols = self.heap.get_shape(source_shape_id).is_some_and(|shape|
            shape.field_names.iter().any(|n| n.starts_with("@@symbol:") || n.starts_with("@@sym:")));
        if has_symbols {
            return Err("VM continuation required for symbol-keyed defineProperties".into());
        }
        let names = self.own_enumerable_names(*source_o)?;
        let mut definitions = Vec::with_capacity(names.len());
        for name in names {
            let key = Value::String(name.clone().into());
            let descriptor = match self.vm_get_until_proxy(props.clone(), &key, props.clone())? {
                Ok(PropOutcome::Value(v)) => v,
                Ok(PropOutcome::Getter(..)) | Err(_) => {
                    return Err("VM continuation required for properties getter".into());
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
            return Err("VM continuation required for array length ToNumber".into());
        }
        for (key, descriptor) in definitions {
            match self.vm_apply_normalized_descriptor(*target_o, &key, &descriptor)? {
                Some(true) => {},
                Some(false) => return Err("TypeError: Cannot define property".into()),
                None => return Err("VM continuation required for exotic defineProperties operation".into()),
            }
        }
        Ok(target)
    }
}
