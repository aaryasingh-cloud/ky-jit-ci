//! %TypedArray% abstract constructor, prototype accessor getters, and the
//! live TypedArray iterator for the reference interpreter.
//!
//! test262's `testTypedArray.js` harness starts with
//! `var TypedArray = Object.getPrototypeOf(Int8Array)`, so every concrete
//! TypedArray constructor's prototype must be the abstract %TypedArray%
//! object (a real heap object owning `from`/`of`/`prototype`/`name`/`length`
//! and the `@@species` getter). %TypedArray%.prototype in turn owns the
//! shared TypedArray.prototype methods and the @@toStringTag accessor.
use super::{symbol_key, well_known_symbol, Interpreter, ObjectRef, Value};
use crate::ir::types::ElemKind;

impl Interpreter {
    /// The cached abstract %TypedArray% constructor object. Its prototype is
    /// Function.prototype; its `prototype` field is %TypedArray%.prototype.
    pub(super) fn typed_array_abstract(&mut self) -> ObjectRef {
        const KEY: &str = "«TypedArray»";
        if let Some(p) = self.builtin_protos.get(KEY) {
            return *p;
        }
        // The shared prototype owns actual slots, never receiver-bound
        // synthetic methods. This makes overrides and deletion observable.
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        let mut keys=vec!["constructor".into(),format!("«get»{tag}")];
        let mut vals=vec![Value::Undefined,Self::view_native("TA.get [Symbol.toStringTag]")];
        for k in ["buffer","byteOffset","byteLength","length"]{
            keys.push(format!("«get»{k}"));vals.push(Self::view_native(&format!("TA.get {k}")));
        }
        for k in ["set","subarray","slice","copyWithin","fill","indexOf","lastIndexOf","includes","join","reverse","sort","forEach","map","filter","reduce","reduceRight","find","findIndex","findLast","findLastIndex","some","every","keys","values","entries","at","toLocaleString","with","toReversed","toSorted"]{
            keys.push(k.into());vals.push(Self::view_native(&format!("TA.{k}")));
        }
        keys.push("toString".into());vals.push(Self::view_native("ArrayProto.toString"));
        keys.push(symbol_key(well_known_symbol("iterator").unwrap_or(0)));vals.push(Self::view_native("TA.values"));
        let tproto=self.view_proto_slots("TypedArrayPrototype",keys,vals);
        let oproto=self.object_prototype();crate::vm::helpers::set_proto_link(self.heap.get_mut(tproto),Some(oproto));
        self.builtin_protos.insert("TypedArrayPrototype".into(),tproto);

        let species = symbol_key(well_known_symbol("species").unwrap_or(0));
        // @@species is an ACCESSOR: the getter lives in the `«get»` slot so
        // `get_prop` invokes it (returning `this`) and
        // `Object.getOwnPropertyDescriptor(%TypedArray%, Symbol.species)`
        // answers { get, set: undefined, enumerable: false, configurable: true }.
        let species_slot = format!("«get»{species}");
        let shape = self.heap.create_shape(
            "TypedArray".into(),
            vec![
                "name".into(),
                "length".into(),
                "prototype".into(),
                "from".into(),
                "of".into(),
                species_slot,
            ],
            vec![],
            0,
            ElemKind::PackedObject,
        );
        let obj = self.heap.allocate(shape, 6);
        {
            let o = self.heap.get_mut(obj);
            o.fields[0] = Value::String("TypedArray".into());
            o.fields[1] = Value::Number(0.0);
            o.fields[2] = Value::Object(tproto);
            o.fields[3] = Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: "TypedArray.from".to_string(),
            };
            o.fields[4] = Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: "TypedArray.of".to_string(),
            };
            o.fields[5] = Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: "TypedArray.get [Symbol.species]".to_string(),
            };
        }
        // Accessor attributes: { writable: -, enumerable: false, configurable: true }.
        self.property_attrs
            .insert((obj.0, species.clone()), (false, false, true));
        let fp = self.function_proto_storage();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(obj), Some(fp));
        self.builtin_protos.insert(KEY.to_string(), obj);
        self.heap.get_mut(tproto).fields[0]=Value::Object(obj);
        for k in ["name","length"]{self.property_attrs.insert((obj.0,k.into()),(false,false,true));}
        self.property_attrs.insert((obj.0,"prototype".into()),(false,false,false));
        for k in ["from","of"]{self.property_attrs.insert((obj.0,k.into()),(true,false,true));}

        obj
    }

    /// The prototype object of a concrete TypedArray constructor
    /// (`Uint8Array.prototype` & co.) — cached per constructor name.
    fn view_native(m:&str)->Value{Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m.into()}}
    fn view_proto_slots(&mut self,name:&str,keys:Vec<String>,values:Vec<Value>)->ObjectRef{
        let shape=self.heap.create_shape(name.into(),keys.clone(),vec![],0,ElemKind::PackedObject);
        let p=self.heap.allocate(shape,values.len());self.heap.get_mut(p).fields=values;
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        for k in keys{
            let getter=k.starts_with("«get»");let key=k.strip_prefix("«get»").unwrap_or(&k);
            self.property_attrs.insert((p.0,key.into()),(!getter&&key!=tag&&key!="BYTES_PER_ELEMENT",false,key!="BYTES_PER_ELEMENT"));
        }
        p
    }
    pub(super) fn ta_concrete_proto(&mut self,name:&str)->ObjectRef{
        if let Some(p)=self.builtin_protos.get(name){return *p;}
        let mut keys=vec!["constructor".into(),"BYTES_PER_ELEMENT".into()];
        let mut vals=vec![Self::view_native(name),Value::Number(crate::runtime::buffer::ElemType::from_ctor(name).unwrap().bpe()as f64)];
        if name=="Uint8Array"{
            for k in ["toBase64","toHex","setFromBase64","setFromHex"]{keys.push(k.into());vals.push(Self::view_native(&format!("Uint8Proto.{k}")));}
        }
        let p=self.view_proto_slots(&format!("{name}Prototype"),keys,vals);
        self.builtin_protos.insert(name.into(),p);
        let a=self.typed_array_abstract();
        let Value::Object(parent)=self.heap.get(a).fields[2]else{unreachable!()};
        crate::vm::helpers::set_proto_link(self.heap.get_mut(p),Some(parent));p
    }
    pub(super) fn buffer_prototype(&mut self,name:&str)->ObjectRef{
        if let Some(p)=self.builtin_protos.get(name){return *p;}
        let mut keys=vec!["constructor".into(),symbol_key(well_known_symbol("toStringTag").unwrap_or(0))];
        let mut vals=vec![Self::view_native(name),Value::String(name.into())];
        let (ns,getters,methods):(&str,&[&str],&[&str])=match name{
            "ArrayBuffer"=>("AB",&["byteLength","maxByteLength","resizable","detached","immutable"],&["slice","resize","transfer","transferToFixedLength","transferToImmutable","sliceToImmutable"]),
            "SharedArrayBuffer"=>("SAB",&["byteLength","maxByteLength","growable"],&["slice","grow"]),
            _=>("DV",&["buffer","byteOffset","byteLength"],&["getInt8","getUint8","getInt16","getUint16","getInt32","getUint32","getFloat16","getFloat32","getFloat64","getBigInt64","getBigUint64","setInt8","setUint8","setInt16","setUint16","setInt32","setUint32","setFloat16","setFloat32","setFloat64","setBigInt64","setBigUint64"])
        };
        for k in getters{keys.push(format!("«get»{k}"));vals.push(Self::view_native(&format!("{ns}.get {k}")));}
        for k in methods{keys.push(k.to_string());vals.push(Self::view_native(&format!("{ns}.{k}")));}
        let p=self.view_proto_slots(&format!("{name}Prototype"),keys,vals);self.builtin_protos.insert(name.into(),p);
        let parent=self.object_prototype();crate::vm::helpers::set_proto_link(self.heap.get_mut(p),Some(parent));p
    }

    /// Accessor getter for ArrayBuffer.prototype properties
    /// (`byteLength`, `detached`, `resizable`, `maxByteLength`).
    pub(super) fn ab_getter(&mut self, receiver: Value, k: &str, shared:bool) -> Result<Value, String> {
        let Value::Object(o) = &receiver else {
            return Err(format!("TypeError: ArrayBuffer.prototype.{k} getter called on non-object"));
        };
        if self.buffers.get(o.0).is_none() || (self.shape_name(*o).as_deref()==Some("SharedArrayBuffer"))!=shared {
            return Err(format!(
                "TypeError: ArrayBuffer.prototype.{k} getter called on incompatible receiver"
            ));
        }
        let o = *o;
        Ok(match k {
            "byteLength" => Value::Number(self.buffer_byte_len(o)),
            "detached" => Value::Bool(self.buffer_is_detached(o)),
            "immutable" => Value::Bool(self.buffer_is_immutable(o)),
            "growable" => Value::Bool(self.buffer_is_resizable(o)),
            "resizable" => Value::Bool(self.buffer_is_resizable(o)),
            "maxByteLength" => Value::Number(self.buffer_max_byte_len(o) as f64),
            _ => return Err(format!("TypeError: unknown ArrayBuffer getter {k}")),
        })
    }

    /// Accessor getter for DataView.prototype properties
    /// (`buffer`, `byteOffset`, `byteLength`).
    pub(super) fn dv_getter(&mut self, receiver: Value, k: &str) -> Result<Value, String> {
        let Value::Object(o) = &receiver else {
            return Err(format!("TypeError: DataView.prototype.{k} getter called on non-object"));
        };
        if self.shape_name(*o).as_deref() != Some("DataView") {
            return Err(format!(
                "TypeError: DataView.prototype.{k} getter called on incompatible receiver"
            ));
        }
        // The pinned specification uses zero for out-of-bounds
        // byteLength/byteOffset; the internal buffer identity is retained.
        Ok(self.dv_view_prop(*o, k))
    }

    /// Accessor getter for TypedArray.prototype properties
    /// (`length`, `buffer`, `byteOffset`, `byteLength`, `@@toStringTag`).
    pub(super) fn ta_getter(&mut self, receiver: Value, k: &str) -> Result<Value, String> {
        if k == "[Symbol.toStringTag]" {
            // %TypedArray%.prototype[@@toStringTag] getter: the constructor
            // name for a TypedArray receiver, undefined otherwise.
            return Ok(match &receiver {
                Value::Object(o)
                    if super::is_typed_array_name(&self.shape_name(*o).unwrap_or_default()) =>
                {
                    Value::String(self.shape_name(*o).unwrap_or_default().into())
                }
                _ => Value::Undefined,
            });
        }
        let Value::Object(o) = &receiver else {
            return Err(format!("TypeError: TypedArray.prototype.{k} getter called on non-object"));
        };
        if !super::is_typed_array_name(&self.shape_name(*o).unwrap_or_default()) {
            return Err(format!(
                "TypeError: TypedArray.prototype.{k} getter called on incompatible receiver"
            ));
        }
        let o = *o;
        Ok(match k {
            "length" => Value::Number(self.ta_length(o) as f64),
            _ => self.ta_view_prop(o, k),
        })
    }

    /// A live iterator over a TypedArray (`keys`/`values`/`entries` and
    /// @@iterator). Reads elements through the buffer backing store at each
    /// `next()` so resizes during iteration are observed.
    pub(super) fn make_ta_iterator(&mut self, ta: ObjectRef, kind: &str) -> Value {
        let shape = self.heap.create_shape(
            "TAIterator".into(),
            vec!["«ta»".into(), "«pos»".into(), "«kind»".into(), "«done»".into()],
            vec![],
            0,
            ElemKind::PackedObject,
        );
        let obj = self.heap.allocate(shape, 4);
        {
            let o = self.heap.get_mut(obj);
            o.fields[0] = Value::Object(ta);
            o.fields[1] = Value::Number(0.0);
            o.fields[2] = Value::String(kind.to_string().into());
            o.fields[3] = Value::Bool(false);
        }
        let p=self.iterator_kind_proto("TAIterator");crate::vm::helpers::set_proto_link(self.heap.get_mut(obj),Some(p));
        Value::Object(obj)
    }

    /// One `next()` step of a TAIterator: `{value, done}`.
    pub(super) fn ta_iterator_next(&mut self, o: ObjectRef) -> Result<Value, String> {
        let (ta, pos, kind, completed) = {
            let obj = self.heap.get(o);
            let ta = match obj.fields.first() {
                Some(Value::Object(t)) => *t,
                _ => return Err("TypeError: next called on non-iterator".into()),
            };
            let pos = match obj.fields.get(1) {
                Some(Value::Number(p)) => *p as usize,
                _ => 0,
            };
            let kind = match obj.fields.get(2) {
                Some(Value::String(k)) => k.clone(),
                _ => "values".to_string().into(),
            };
            let completed = matches!(obj.fields.get(3), Some(Value::Bool(true)));
            (ta, pos, kind, completed)
        };
        if completed {
            // A once-exhausted TypedArray iterator never resumes if a
            // resizable buffer grows after the first done:true result.
            return Ok(self.make_descriptor(vec![
                ("value", Value::Undefined),
                ("done", Value::Bool(true)),
            ]));
        }
        if let Some((buffer,_,_))=self.view_info(ta) {
            if self.buffers.is_detached(buffer.0) || self.view_is_oob(ta) {
                return Err("TypeError: out-of-bounds TypedArray iterator".into());
            }
        }
        let len = self.ta_length(ta);
        if pos >= len {
            if let Some(f) = self.heap.get_mut(o).fields.get_mut(3) {
                *f = Value::Bool(true);
            }
            return Ok(self.make_descriptor(vec![
                ("value", Value::Undefined),
                ("done", Value::Bool(true)),
            ]));
        }
        if let Some(f) = self.heap.get_mut(o).fields.get_mut(1) {
            *f = Value::Number((pos + 1) as f64);
        }
        let elem = self.ta_elem_get(ta, pos)?;
        let value = match kind.as_str() {
            "keys" => Value::Number(pos as f64),
            "entries" => {
                let pair = self.make_array(vec![Value::Number(pos as f64), elem]);
                pair
            }
            _ => elem,
        };
        Ok(self.make_descriptor(vec![
            ("value", value),
            ("done", Value::Bool(false)),
        ]))
    }

    /// IEEE 754 binary16 → binary32 conversion (DataView getFloat16).
    pub(super) fn f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits >> 15) & 1) as u32;
        let exp = ((bits >> 10) & 0x1f) as u32;
        let frac = (bits & 0x3ff) as u32;
        let out = if exp == 0 {
            // subnormal or zero: value = frac * 2^-24
            let v = frac as f32 * (2f32).powi(-24);
            if sign == 1 {
                -v
            } else {
                v
            }
        } else if exp == 0x1f {
            if frac == 0 {
                if sign == 1 {
                    f32::NEG_INFINITY
                } else {
                    f32::INFINITY
                }
            } else {
                f32::NAN
            }
        } else {
            let e = (exp as i32) - 15 + 127;
            let v = f32::from_bits((sign << 31) | ((e as u32) << 23) | (frac << 13));
            v
        };
        out
    }

    /// IEEE 754 binary32 → binary16 conversion (DataView setFloat16),
    /// round-to-nearest-even.
    pub(super) fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x007f_ffff;
        if exp == 0xff {
            // Inf/NaN
            return sign | 0x7c00 | if frac != 0 { 0x200 | (frac >> 13) as u16 } else { 0 };
        }
        let e = exp - 127 + 15;
        if e >= 0x1f {
            // overflow → infinity
            return sign | 0x7c00;
        }
        if e <= 0 {
            // subnormal or zero
            if e < -10 {
                return sign; // too small → signed zero
            }
            let f = (frac | 0x0080_0000) as u64;
            let shift = (14 - e) as u32;
            let mut half = (f >> shift) as u32;
            // round to nearest even
            let rem = f & ((1u64 << shift) - 1);
            let halfway = 1u64 << (shift - 1);
            if rem > halfway || (rem == halfway && (half & 1) == 1) {
                half += 1;
            }
            return sign | half as u16;
        }
        let mut half = ((e as u32) << 10) | (frac >> 13);
        let rem = frac & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
            half += 1;
        }
        sign | half as u16
    }
}
