//! ECMA-402 Intl.ListFormat using ICU4X CLDR pattern data.
use crate::vm::interpreter::Interpreter;
use crate::runtime::value::{ObjectRef,Value};
use crate::vm::intl_support::symbol_key;
use crate::runtime::symbol::well_known_symbol;
use crate::ir::types::ElemKind;

const SLOTS:&[&str]=&["locale","type","style"];
const METHODS:&[&str]=&["format","formatToParts","resolvedOptions"];

impl Interpreter {
    pub(super) fn intl_list_proto(&mut self)->ObjectRef{
        if let Some(o)=self.builtin_protos.get("Intl.ListFormat"){return *o;}
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        let mut keys=METHODS.iter().map(|s|s.to_string()).collect::<Vec<_>>();
        keys.push("constructor".into());keys.push(tag.clone());
        let shape=self.heap.create_shape("Intl.ListFormatPrototype".into(),keys,vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,METHODS.len()+2);
        for (i,m) in METHODS.iter().enumerate(){
            self.heap.get_mut(o).fields[i]=Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:format!("Intl.ListFormat.{m}"),
            };
            self.property_attrs.insert((o.0,(*m).into()),(true,false,true));
        }
        self.heap.get_mut(o).fields[METHODS.len()]=Value::BuiltinMethod{
            receiver:Box::new(Value::Null),method:"Intl.ListFormat".into()};
        self.property_attrs.insert((o.0,"constructor".into()),(true,false,true));
        self.heap.get_mut(o).fields[METHODS.len()+1]=Value::String("Intl.ListFormat".into());
        self.property_attrs.insert((o.0,tag),(false,false,true));
        let parent=self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(parent));
        self.builtin_protos.insert("Intl.ListFormat".into(),o);
        o
    }
    fn list_receiver(&self,value:&Value)->Result<ObjectRef,String>{
        if let Value::Object(o)=value{
            if self.intl_shape_name(*o).as_deref()==Some("Intl.ListFormat"){return Ok(*o)}
        }
        Err("TypeError: ListFormat method called on incompatible receiver".into())
    }
    fn list_prop(&self,o:ObjectRef,key:&str)->String{
        let target=format!("«lf»{key}");
        if let Some(shape)=self.heap.get_shape(self.heap.get(o).shape_id){
            if let Some(i)=shape.field_names.iter().position(|n|n==&target){
                if let Some(Value::String(s))=self.heap.get(o).fields.get(i){return s.to_string();}
            }
        }
        String::new()
    }
    pub(super) fn intl_list_construct(&mut self,args:&[Value])->Result<Value,String>{
        let locale=self.numberformat_locales(args.first().unwrap_or(&Value::Undefined))?;
        let opts=args.get(1).cloned().unwrap_or(Value::Undefined);
        if !matches!(opts,Value::Undefined)&&!self.intl_is_object(&opts){return Err("TypeError: ListFormat options must be an object".into());}
        let _matcher=self.numberformat_string(&opts,"localeMatcher",&["lookup","best fit"],"best fit")?;
        let typ=self.numberformat_string(&opts,"type",&["conjunction","disjunction","unit"],"conjunction")?;
        let style=self.numberformat_string(&opts,"style",&["long","short","narrow"],"long")?;
        // Validate ICU data eagerly (not after invoking format).
        crate::runtime::intl::list_format(&locale,&typ,&style,&[])?;
        let shape=self.heap.create_shape("Intl.ListFormat".into(),
            SLOTS.iter().map(|n|format!("«lf»{n}")).collect(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,3);
        self.heap.get_mut(o).fields=vec![
            Value::String(locale.into()),Value::String(typ.into()),Value::String(style.into()),
        ];
        let proto=self.intl_list_proto();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(proto));
        Ok(Value::Object(o))
    }
    fn intl_list_elements(&mut self,src:Option<&Value>)->Result<Vec<Value>,String>{
        let Some(src)=src else{return Ok(vec![])};
        if matches!(src,Value::Undefined){return Ok(vec![]);}
        let iter=self.intl_iterator_get(src.clone())?;
        let mut texts=vec![];
        while let Some(v)=self.intl_iterator_step(&iter)?{
            if !matches!(v,Value::String(_)|Value::Utf16String(_)){
                return Err(self.intl_iterator_close_error(&iter,"TypeError: ListFormat iterable value is not a String".into()));
            }
            if texts.len()>=crate::vm::intl_support::ARRAY_ELEM_CAP{return Err(self.intl_iterator_close_error(&iter,"RangeError: list size limit".into()));}
            texts.push(v);
        }
        Ok(texts)
    }
    pub(super) fn intl_list_method(&mut self,method:&str,receiver:Value,args:&[Value])
        ->Result<Value,String>
    {
        match method{
            "Intl.ListFormat"=>Err("TypeError: Intl.ListFormat constructor requires new".into()),
            "Intl.ListFormat.supportedLocalesOf"=>self.intl_supported_locale_list(args),
            "Intl.ListFormat.resolvedOptions"=>{
                let o=self.list_receiver(&receiver)?;
                let fields=SLOTS.iter().map(|k|((*k).into(),Value::String(self.list_prop(o,k).into()))).collect();
                Ok(self.intl_make_object(fields))
            },
            "Intl.ListFormat.format"|"Intl.ListFormat.formatToParts"=>{
                let o=self.list_receiver(&receiver)?;
                let elements=self.intl_list_elements(args.first())?;
                // ICU selects conditional separators from actual element text.
                // Preserve ill-formed UTF-16 values independently of its UTF-8
                // view, and use its part boundaries instead of searching text.
                let views:Vec<String>=elements.iter().map(|v|match v{
                    Value::String(s)=>s.to_string(),Value::Utf16String(u)=>String::from_utf16_lossy(u),_=>unreachable!()
                }).collect();
                let pieces=crate::runtime::intl::list_format_parts(
                    &self.list_prop(o,"locale"),&self.list_prop(o,"type"),
                    &self.list_prop(o,"style"),&views)?;
                let mut values=elements.into_iter();
                let mut out=Vec::with_capacity(pieces.len());
                let mut units=Vec::new();
                for (kind,text) in pieces{
                    let value=if kind=="element"{values.next().ok_or("RangeError: missing ICU element")?}else{Value::String(text.into())};
                    if method=="Intl.ListFormat.format"{
                        match value{Value::String(s)=>units.extend(s.encode_utf16()),Value::Utf16String(u)=>units.extend(u.iter().copied()),_=>unreachable!()}
                    }else{
                        out.push(self.intl_make_object(vec![("type".into(),Value::String(kind.into())),("value".into(),value)]));
                    }
                }
                if values.next().is_some(){return Err("RangeError: missing ICU element boundary".into());}
                if method=="Intl.ListFormat.format"{return Ok(Value::from_utf16_units(units));}
                Ok(self.make_array_value(out))
            },
            _=>Err(format!("TypeError: invalid Intl.ListFormat method {method}")),
        }
    }
}
