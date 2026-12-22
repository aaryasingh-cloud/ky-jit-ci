//! `Error.prototype.toString` (ES 20.5.3.4).
//!
//! The interpreter models every error prototype method as a `BuiltinMethod`
//! whose method string is `"Error.toString"`; the generic namespace rewriter
//! in `call_method` turns that into `call_method(receiver, "Error", ["toString"])`.
//! The receiver therefore arrives as the match binding, *not* as `args[1]` —
//! reading `args[1]` (as an earlier revision did) yields `undefined` for every
//! real call, which is why `new Error('x').toString()` used to print
//! `"undefined"`.
//!
//! The algorithm is the spec's, not `to_display`: `name`/`message` are read
//! with an ordinary `Get` (so an own property, a prototype override, or a
//! getter is observed), `undefined` maps to the defaults `"Error"`/`""`, and
//! anything else goes through `ToString`.
use super::{Interpreter, Value};

impl Interpreter {
    /// Error and AggregateError create only own, non-enumerable properties
    /// required by the arguments. Name/message defaults are inherited.
    pub(super) fn construct_native_error(&mut self,name:&str,args:&[Value])->Result<Value,String>{
        let aggregate=name=="AggregateError";
        let message_index=usize::from(aggregate);
        let mut keys=Vec::new();let mut fields=Vec::new();
        if let Some(message)=args.get(message_index).filter(|v|!matches!(v,Value::Undefined)){
            keys.push("message".to_string());fields.push(Value::String(self.js_string_conversion(message)?.into()));
        }
        if let Some(options)=args.get(message_index+1){
            if self.property_is_object(options)&&matches!(self.binop(super::BinOp::In,Value::String("cause".into()),options.clone())?,Value::Bool(true)){
                keys.push("cause".into());fields.push(self.get_prop(options.clone(),Value::String("cause".into()))?);
            }
        }
        if aggregate{
            let input=args.first().cloned().unwrap_or(Value::Undefined);
            let r=self.iterator_get(input)?;
            let mut items=Vec::new();
            while let Some(v)=self.iterator_step(&r)?{
                if items.len()>=super::ARRAY_ELEM_CAP{return Err("RangeError: AggregateError iterable too long".into());}
                items.push(v);
            }
            keys.push("errors".into());fields.push(self.make_array(items));
        }
        let shape=self.heap.create_shape(name.into(),keys.clone(),vec![],0,crate::ir::types::ElemKind::PackedObject);
        let o=self.heap.allocate(shape,fields.len());self.heap.get_mut(o).fields=fields;
        let proto=self.builtin_proto_for(name);crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(proto));
        for k in keys{self.property_attrs.insert((o.0,k),(true,false,true));}
        // Node captures the activation stack when the error is *created*, not
        // when `stack` is first read, so a later mutation of the surrounding
        // frames does not change the report.
        self.snapshot_frames_for(o);
        Ok(Value::Object(o))
    }

    /// `Error.prototype.toString` with the receiver already resolved.
    ///
    /// A non-object receiver is a TypeError, exactly as node reports it
    /// (`Method Error.prototype.toString called on incompatible receiver …`).
    pub(crate) fn error_prototype_to_string(&mut self, recv: &Value) -> Result<Value, String> {
        if !matches!(
            recv,
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }
        ) {
            let shown = match recv {
                Value::Symbol(id) => self.symbol_to_string(*id),
                Value::String(s) => s.to_string(),
                other => self.to_display(other).unwrap_or_default(),
            };
            return Err(format!(
                "TypeError: Method Error.prototype.toString called on incompatible receiver {shown}"
            ));
        }
        // 3-4. name: Get(O, "name"); undefined → "Error", else ToString.
        let name_v = self.get_prop(recv.clone(), Value::String("name".into()))?;
        let name = match name_v {
            Value::Undefined => "Error".to_string(),
            other => self.js_string_conversion(&other)?,
        };
        // 5-6. message: Get(O, "message"); undefined → "", else ToString.
        let msg_v = self.get_prop(recv.clone(), Value::String("message".into()))?;
        let msg = match msg_v {
            Value::Undefined => String::new(),
            other => self.js_string_conversion(&other)?,
        };
        // 7-9.
        let out=crate::runtime::error::format_error(name,msg);
        Ok(Value::String(out.into()))
    }
}