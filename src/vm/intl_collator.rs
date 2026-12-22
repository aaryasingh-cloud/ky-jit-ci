//! Intl.Collator bindings to the ICU4X UCA/tailored collation engine.
//! A bound compare function holds the actual Intl.Collator internal-slot
//! receiver; arbitrary .call() must not change its locale or options.
use crate::vm::interpreter::Interpreter;
use crate::runtime::value::{ObjectRef,Value};
use crate::vm::intl_support::symbol_key;
use crate::runtime::symbol::well_known_symbol;
use crate::ir::types::ElemKind;

const FIELDS:&[&str]=&[
    "locale","usage","sensitivity","ignorePunctuation","collation","numeric","caseFirst"
];

impl Interpreter {
    pub(super) fn intl_collator_proto(&mut self)->ObjectRef{
        if let Some(p)=self.builtin_protos.get("Intl.Collator"){return *p;}
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        let shape=self.heap.create_shape("Intl.CollatorPrototype".into(),
            vec!["«get»compare".into(),"resolvedOptions".into(),"constructor".into(),tag.clone()],
            vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,4);
        self.heap.get_mut(o).fields=vec![
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Intl.Collator.get compare".into()},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Intl.Collator.resolvedOptions".into()},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Intl.Collator".into()},
            Value::String("Intl.Collator".into()),
        ];
        for (n,w) in [("compare",false),("resolvedOptions",true),("constructor",true)]{
            self.property_attrs.insert((o.0,n.to_string()),(w,false,true));
        }
        self.property_attrs.insert((o.0,tag),(false,false,true));
        let p=self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));
        self.builtin_protos.insert("Intl.Collator".into(),o);
        o
    }
    fn collator_this(&self,recv:&Value)->Result<ObjectRef,String>{
        if let Value::Object(o)=recv{
            if self.intl_shape_name(*o).as_deref()==Some("Intl.Collator"){return Ok(*o)}
        }
        Err("TypeError: Intl.Collator incompatible receiver".into())
    }
    fn collator_prop(&self,o:ObjectRef,key:&str)->Value{
        let k=format!("«coll»{key}");
        let shape=self.heap.get_shape(self.heap.get(o).shape_id);
        let Some(shape)=shape else{return Value::Undefined};
        let Some(idx)=shape.field_names.iter().position(|n|n==&k) else {return Value::Undefined};
        self.heap.get(o).fields.get(idx).cloned().unwrap_or(Value::Undefined)
    }
    fn collator_string(&self,o:ObjectRef,key:&str)->String{
        match self.collator_prop(o,key) {Value::String(s)=>s.to_string(),_=>String::new()}
    }
    pub(super) fn intl_collator_construct(&mut self,args:&[Value])->Result<Value,String>{
        let locale=self.numberformat_locales(args.first().unwrap_or(&Value::Undefined))?;
        let opts=args.get(1).cloned().unwrap_or(Value::Undefined);
        if matches!(opts,Value::Null){return Err("TypeError: Intl.Collator options cannot be null".into())}
        let opts=if matches!(opts,Value::Undefined){opts}else{self.intl_to_object(opts)?};
        let usage=self.numberformat_string(&opts,"usage",&["sort","search"],"sort")?;
        let _matcher=self.numberformat_string(&opts,"localeMatcher",&["lookup","best fit"],"best fit")?;
        let collation=match self.numberformat_option(&opts,"collation")?{
            Some(v)=>Some(self.intl_to_string(&v)?),None=>None
        };
        if collation.as_ref().is_some_and(|v|!v.split('-').all(|part|
            (3..=8).contains(&part.len())&&part.bytes().all(|c|c.is_ascii_alphanumeric()))){
            return Err("RangeError: invalid Collator collation identifier".into());
        }
        let numeric_option=self.numberformat_option(&opts,"numeric")?.map(|v|self.intl_truthy(v));
        let case_option=self.numberformat_string(&opts,"caseFirst",&["upper","lower","false"],"")?;
        let base=crate::runtime::intl::base_name(&locale)?;
        let supported=crate::runtime::intl::locale_collations(&base)?;
        let ext_co=crate::runtime::intl::extension(&locale,"co")?.filter(|v|supported.contains(v));
        let ext_kn=crate::runtime::intl::extension(&locale,"kn")?.filter(|v|matches!(v.as_str(),"true"|"false"));
        let ext_kf=crate::runtime::intl::extension(&locale,"kf")?.filter(|v|matches!(v.as_str(),"upper"|"lower"|"false"));
        let c=if usage=="search"{"default".into()}else{
            collation.filter(|v|supported.contains(v)).or(ext_co.clone()).unwrap_or("default".into())
        };
        let mut resolved_mods=vec![];
        let mut format_mods=vec![];
        if c!="default"{
            format_mods.push(("co".into(),c.clone()));
            if ext_co.as_ref()==Some(&c){resolved_mods.push(("co".into(),c.clone()));}
        }else if usage=="search"{format_mods.push(("co".into(),"search".into()));}
        let format_locale=crate::runtime::intl::with_unicode_options(&base,&format_mods)?;
        let (default_case,default_ignore)=crate::runtime::intl::collation_defaults(&format_locale)?;
        let numeric=numeric_option.unwrap_or(ext_kn.as_deref()==Some("true"));
        let case_first=if case_option.is_empty(){ext_kf.clone().unwrap_or_else(||default_case.into())}else{case_option};
        if ext_kn.as_ref().is_some_and(|v|(v=="true")==numeric){
            resolved_mods.push(("kn".into(),if numeric{"true".into()}else{"false".into()}));
        }
        if ext_kf.as_ref()==Some(&case_first){resolved_mods.push(("kf".into(),case_first.clone()));}
        let resolved_locale=crate::runtime::intl::with_unicode_options(&base,&resolved_mods)?;
        let sensitivity=self.numberformat_string(&opts,"sensitivity",
            &["base","accent","case","variant"],"variant")?;
        let ignore_punctuation=self.numberformat_option(&opts,"ignorePunctuation")?
            .map(|v|self.intl_truthy(v)).unwrap_or(default_ignore);
        let values=vec![
            Value::String(resolved_locale.into()),Value::String(usage.into()),Value::String(sensitivity.into()),
            Value::Bool(ignore_punctuation),Value::String(c.into()),Value::Bool(numeric),Value::String(case_first.into()),
            Value::String(format_locale.into()),
        ];
        let fields=FIELDS.iter().copied().chain(std::iter::once("formatLocale")).map(|s|format!("«coll»{s}")).collect();
        let shape=self.heap.create_shape("Intl.Collator".into(),fields,vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,values.len());
        self.heap.get_mut(o).fields=values;
        let p=self.intl_collator_proto();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));
        Ok(Value::Object(o))
    }
    pub(super) fn intl_collator_method(&mut self,method:&str,recv:Value,args:&[Value])
        ->Result<Value,String>
    {
        match method {
            "Intl.Collator"=>self.intl_collator_construct(args),
            "Intl.Collator.supportedLocalesOf"=>self.intl_supported_locale_list(args),
            "Intl.Collator.get compare"=>{
                let o=self.collator_this(&recv)?;
                Ok(Value::BuiltinMethod{
                    receiver:Box::new(Value::Object(o)),method:"Intl.Collator.boundCompare".into()
                })
            },
            "Intl.Collator.boundCompare"=>{
                let o=self.collator_this(&recv)?;
                let mut units:Vec<Vec<u16>>=Vec::with_capacity(2);
                let mut ill_formed=false;
                for n in 0..2{
                    let arg=args.get(n).cloned().unwrap_or(Value::Undefined);
                    if matches!(arg,Value::Symbol(_)){
                        return Err("TypeError: Cannot convert a Symbol to a string".into())
                    }
                    // Keep the code units: an unpaired surrogate cannot be
                    // carried by a Rust `String`, and substituting U+FFFD
                    // would silently change the compared value.
                    let u=self.intl_to_string_value(&arg)?.string_units().unwrap_or_default();
                    ill_formed|=String::from_utf16(&u).is_err();
                    units.push(u);
                }
                let result=if ill_formed{
                    // ICU4X has no representation for an unpaired surrogate;
                    // fall back to the code-unit order instead of a lossy
                    // substitution (the result stays deterministic).
                    units[0].cmp(&units[1])
                }else{
                    let strs:[String;2]=std::array::from_fn(|i|String::from_utf16(&units[i]).unwrap_or_default());
                    crate::runtime::intl::collate(
                        &self.collator_string(o,"formatLocale"),&strs[0],&strs[1],
                        &self.collator_string(o,"sensitivity"),
                        matches!(self.collator_prop(o,"ignorePunctuation"),Value::Bool(true)),
                        matches!(self.collator_prop(o,"numeric"),Value::Bool(true)),
                        &self.collator_string(o,"caseFirst"),
                    )?
                };
                Ok(Value::Number(match result{
                    std::cmp::Ordering::Less=>-1.0,
                    std::cmp::Ordering::Equal=>0.0,
                    std::cmp::Ordering::Greater=>1.0,
                }))
            },
            "Intl.Collator.resolvedOptions"=>{
                let o=self.collator_this(&recv)?;
                let fields=FIELDS.iter().map(|n|((*n).into(),self.collator_prop(o,n))).collect();
                Ok(self.intl_make_object(fields))
            },
            _=>Err(format!("TypeError: unsupported Intl.Collator operation {method}")),
        }
    }
}
