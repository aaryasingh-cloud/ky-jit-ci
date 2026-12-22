//! ECMA-402 `Intl.RelativeTimeFormat`: observable option coercions/validation
//! and instance internal slots stay here; the localized relative-time strings
//! themselves come from ICU4X compiled CLDR data (`icu_experimental::relativetime`,
//! 2.x-native so it shares this crate's `icu_*` 2.4 types).
//!
//! Cross-checked against node v22 (full ICU): `format(1,"years")` accepts plural
//! units, non-finite values throw RangeError, `formatToParts` annotates every
//! numeric part with `unit`, `resolvedOptions()` reports
//! `{locale, style, numeric, numberingSystem}` with the *resolved* numbering
//! system (`latn` for `en`), and the constructor's `length` is 0.
use crate::vm::interpreter::Interpreter;
use crate::runtime::value::{ObjectRef,Value};
use crate::vm::intl_support::symbol_key;
use crate::runtime::symbol::well_known_symbol;
use crate::ir::types::ElemKind;

const SLOTS:&[&str]=&["locale","style","numeric","numberingSystem","formatLocale"];
const METHODS:&[&str]=&["format","formatToParts","resolvedOptions"];
/// Singular unit names accepted by `format`/`formatToParts` (plurals are
/// normalized to these).
const UNITS:&[&str]=&["year","quarter","month","week","day","hour","minute","second"];

impl Interpreter {
    pub(super) fn intl_relatime_proto(&mut self)->ObjectRef{
        if let Some(p)=self.builtin_protos.get("Intl.RelativeTimeFormat"){return *p;}
        let mut keys=Vec::new();
        keys.extend(METHODS.iter().map(|s|s.to_string()));
        keys.push("constructor".into());
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        keys.push(tag.clone());
        let shape=self.heap.create_shape("Intl.RelativeTimeFormatPrototype".into(),keys,vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,METHODS.len()+2);
        for (i,m) in METHODS.iter().enumerate(){
            self.heap.get_mut(o).fields[i]=Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:format!("Intl.RelativeTimeFormat.{m}"),
            };
            self.property_attrs.insert((o.0,(*m).into()),(true,false,true));
        }
        self.heap.get_mut(o).fields[METHODS.len()]=Value::BuiltinMethod{
            receiver:Box::new(Value::Null),method:"Intl.RelativeTimeFormat".into()};
        self.property_attrs.insert((o.0,"constructor".into()),(true,false,true));
        self.heap.get_mut(o).fields[METHODS.len()+1]=Value::String("Intl.RelativeTimeFormat".into());
        self.property_attrs.insert((o.0,tag),(false,false,true));
        let parent=self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(parent));
        self.builtin_protos.insert("Intl.RelativeTimeFormat".into(),o);
        o
    }
    fn rtf_slot(&self,o:ObjectRef,key:&str)->Value {
        if let Some(name)=self.intl_shape_name(o) {
            if name=="Intl.RelativeTimeFormat" {
                if let Some(shape)=self.heap.get_shape(self.heap.get(o).shape_id) {
                    let hidden=format!("«rtf»{key}");
                    if let Some(index)=shape.field_names.iter().position(|n|n==&hidden){
                        return self.heap.get(o).fields.get(index).cloned().unwrap_or(Value::Undefined);
                    }
                }
            }
        }
        Value::Undefined
    }
    fn rtf_this(&self,recv:&Value)->Result<ObjectRef,String>{
        if let Value::Object(o)=recv{
            if self.intl_shape_name(*o).as_deref()==Some("Intl.RelativeTimeFormat"){return Ok(*o)}
        }
        Err("TypeError: Intl.RelativeTimeFormat method requires a RelativeTimeFormat receiver".into())
    }
    fn rtf_get_str(&self,o:ObjectRef,key:&str)->String {
        if let Value::String(s)=self.rtf_slot(o,key){s.to_string()}else{String::new()}
    }
    /// GetOption with a real ToString (ToPrimitive on objects), RTF messages.
    fn rtf_option_string(&mut self,opts:&Value,key:&str,allowed:&[&str],default:&str)
        ->Result<String,String>
    {
        if matches!(opts,Value::Undefined){return Ok(default.into())}
        let got=self.intl_get_prop(opts.clone(),Value::String(key.into()))?;
        if matches!(got,Value::Undefined){return Ok(default.into())}
        let s=self.intl_to_string(&got)?;
        if !allowed.is_empty() && !allowed.contains(&s.as_str()){
            return Err(format!("RangeError: invalid Intl.RelativeTimeFormat {key} option"));
        }
        Ok(s)
    }
    /// IsValidNumberingSystem: one or more 3–8 alphanumeric segments joined by
    /// single hyphens (test262 options-numberingSystem-{valid,invalid}).
    fn rtf_valid_ns(ns:&str)->bool{
        !ns.is_empty() && ns.split('-').all(|seg|{
            (3..=8).contains(&seg.len()) && seg.bytes().all(|c|c.is_ascii_alphanumeric())
        })
    }
    pub(super) fn intl_relatime_construct(&mut self,args:&[Value])->Result<Value,String>{
        let locale=self.numberformat_locales(args.first().unwrap_or(&Value::Undefined))?;
        let opts=args.get(1).cloned().unwrap_or(Value::Undefined);
        // GetOptionsObject: undefined → empty options; null → TypeError;
        // anything else (primitives and Symbols included) is ToObject'd.
        if matches!(opts,Value::Null){
            return Err("TypeError: Intl.RelativeTimeFormat options cannot be null".into());
        }
        let opts=if matches!(opts,Value::Undefined){opts}else{self.intl_to_object(opts)?};
        // ECMA-402 GetOption order is observable through property getters.
        let _locale_matcher=self.rtf_option_string(&opts,"localeMatcher",&["lookup","best fit"],"best fit")?;
        let ns=match self.numberformat_option(&opts,"numberingSystem")?{
            Some(v)=>{
                let ns=self.intl_to_string(&v)?;
                if !Self::rtf_valid_ns(&ns){return Err("RangeError: invalid Intl.RelativeTimeFormat numberingSystem option".into());}
                Some(ns)
            }
            None=>None,
        };
        let (locale,numbering_system,format_locale)=crate::runtime::intl::resolve_numbering_system(&locale,ns.as_deref())?;
        let style=self.rtf_option_string(&opts,"style",&["long","short","narrow"],"long")?;
        let numeric=self.rtf_option_string(&opts,"numeric",&["always","auto"],"always")?;
        let values=vec![
            Value::String(locale.into()),
            Value::String(style.into()),
            Value::String(numeric.into()),
            Value::String(numbering_system.into()),
            Value::String(format_locale.into()),
        ];
        let shape=self.heap.create_shape("Intl.RelativeTimeFormat".into(),
            SLOTS.iter().map(|s|format!("«rtf»{s}")).collect(),vec![],0,ElemKind::PackedObject);
        let obj=self.heap.allocate(shape,values.len());
        self.heap.get_mut(obj).fields=values;
        let proto=self.intl_relatime_proto();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(obj),Some(proto));
        Ok(Value::Object(obj))
    }
    /// Normalize a unit string to its singular form; RangeError otherwise.
    fn rtf_unit(&self,unit:&str)->Result<&'static str,String>{
        for u in UNITS {
            if unit==*u {return Ok(u);}
            if unit.len()==u.len()+1 && unit.starts_with(*u) && unit.ends_with('s') {return Ok(u);}
        }
        Err(format!("RangeError: invalid RelativeTimeFormat unit {unit}"))
    }
    fn rtf_formatter(
        &self, locale:&str, style:&str, numeric:&str, unit:&str,
    )->Result<icu_experimental::relativetime::RelativeTimeFormatter,String>{
        use icu_experimental::relativetime::{
            RelativeTimeFormatter, RelativeTimeFormatterOptions, options::Numeric,
        };
        let loc=crate::runtime::intl::parse(locale)?;
        let prefs=icu_experimental::relativetime::RelativeTimeFormatterPreferences::from(&loc);
        let options=RelativeTimeFormatterOptions::default()
            .with_numeric(if numeric=="auto"{Numeric::Auto}else{Numeric::Always});
        let r=match (style,unit) {
            ("long","year")=>RelativeTimeFormatter::try_new_long_year(prefs,options),
            ("long","quarter")=>RelativeTimeFormatter::try_new_long_quarter(prefs,options),
            ("long","month")=>RelativeTimeFormatter::try_new_long_month(prefs,options),
            ("long","week")=>RelativeTimeFormatter::try_new_long_week(prefs,options),
            ("long","day")=>RelativeTimeFormatter::try_new_long_day(prefs,options),
            ("long","hour")=>RelativeTimeFormatter::try_new_long_hour(prefs,options),
            ("long","minute")=>RelativeTimeFormatter::try_new_long_minute(prefs,options),
            ("long","second")=>RelativeTimeFormatter::try_new_long_second(prefs,options),
            ("short","year")=>RelativeTimeFormatter::try_new_short_year(prefs,options),
            ("short","quarter")=>RelativeTimeFormatter::try_new_short_quarter(prefs,options),
            ("short","month")=>RelativeTimeFormatter::try_new_short_month(prefs,options),
            ("short","week")=>RelativeTimeFormatter::try_new_short_week(prefs,options),
            ("short","day")=>RelativeTimeFormatter::try_new_short_day(prefs,options),
            ("short","hour")=>RelativeTimeFormatter::try_new_short_hour(prefs,options),
            ("short","minute")=>RelativeTimeFormatter::try_new_short_minute(prefs,options),
            ("short","second")=>RelativeTimeFormatter::try_new_short_second(prefs,options),
            ("narrow","year")=>RelativeTimeFormatter::try_new_narrow_year(prefs,options),
            ("narrow","quarter")=>RelativeTimeFormatter::try_new_narrow_quarter(prefs,options),
            ("narrow","month")=>RelativeTimeFormatter::try_new_narrow_month(prefs,options),
            ("narrow","week")=>RelativeTimeFormatter::try_new_narrow_week(prefs,options),
            ("narrow","day")=>RelativeTimeFormatter::try_new_narrow_day(prefs,options),
            ("narrow","hour")=>RelativeTimeFormatter::try_new_narrow_hour(prefs,options),
            ("narrow","minute")=>RelativeTimeFormatter::try_new_narrow_minute(prefs,options),
            ("narrow","second")=>RelativeTimeFormatter::try_new_narrow_second(prefs,options),
            _=>return Err(format!("RangeError: invalid RelativeTimeFormat style/unit {style}/{unit}")),
        };
        r.map_err(|e|format!("RangeError: RelativeTimeFormat data error: {e}"))
    }
    /// ToNumber the value, ToString the unit, then format. Returns the parts
    /// (type, value, unit?) so `format` and `formatToParts` share one path.
    fn rtf_parts(&mut self,o:ObjectRef,args:&[Value])
        ->Result<Vec<(String,String,Option<String>)>,String>
    {
        use writeable::Writeable;
        let value=args.first().cloned().unwrap_or(Value::Undefined);
        let n=self.intl_to_number(&value)?;
        let unit_v=args.get(1).cloned().unwrap_or(Value::Undefined);
        if matches!(unit_v,Value::Symbol(_)){
            return Err("TypeError: cannot convert Symbol to string".into());
        }
        let unit_str=self.intl_to_string(&unit_v)?;
        if !n.is_finite(){
            return Err("RangeError: Value need to be finite number for Intl.RelativeTimeFormat.prototype.format()".into());
        }
        let unit=self.rtf_unit(&unit_str)?;
        let locale=self.rtf_get_str(o,"formatLocale");
        let style=self.rtf_get_str(o,"style");
        let numeric=self.rtf_get_str(o,"numeric");
        // Shortest round-trip decimal text of the f64 (Rust Display never uses
        // exponent notation), parsed into a fixed_decimal::Decimal.
        let text=format!("{n}");
        let dec=fixed_decimal::Decimal::try_from_str(&text)
            .map_err(|e|format!("RangeError: invalid RelativeTimeFormat value: {e}"))?;
        let fmt=self.rtf_formatter(&locale,&style,&numeric,unit)?;
        let formatted=fmt.format(dec);
        // Keep the active semantic part while writing nested spans.
        // Group separators sit inside the integer part; discarding the
        // enclosing integer span loses the digits on either side.
        struct Sink{kind:String,rows:Vec<(String,String)>}
        impl core::fmt::Write for Sink{
            fn write_str(&mut self,s:&str)->core::fmt::Result{
                if s.is_empty(){return Ok(());}
                if let Some((k,v))=self.rows.last_mut(){if *k==self.kind{v.push_str(s);return Ok(());}}
                self.rows.push((self.kind.clone(),s.into()));Ok(())
            }
        }
        impl writeable::PartsWrite for Sink{
            type SubPartsWrite=Sink;
            fn with_part(&mut self,p:writeable::Part,mut f:impl FnMut(&mut Sink)->core::fmt::Result)->core::fmt::Result{
                let old=self.kind.clone();
                if p.category=="decimal"{self.kind=p.value.into();}
                else if p.category=="relativetime"&&p.value=="literal"{self.kind="literal".into();}
                let result=f(self);self.kind=old;result
            }
        }
        let mut sink=Sink{kind:"literal".into(),rows:vec![]};
        formatted.write_to_parts(&mut sink).map_err(|e|format!("RangeError: RelativeTimeFormat write error: {e}"))?;
        // Negative zero uses the same relative literal as positive zero
        // when one exists. Otherwise the past-directed numeric fallback
        // must retain its sign.
        if n==0.0&&n.is_sign_negative()&&numeric=="auto"{
            let mut zero=Sink{kind:"literal".into(),rows:vec![]};
            fmt.format(fixed_decimal::Decimal::from(0)).write_to_parts(&mut zero)
                .map_err(|e|format!("RangeError: RelativeTimeFormat write error: {e}"))?;
            if zero.rows.iter().all(|(k,_)|k=="literal"){sink=zero;}
        }
        let loc=crate::runtime::intl::parse(&locale)?;
        let digit_map=crate::runtime::intl::supplemental_digit_map(&loc);
        Ok(sink.rows.into_iter().map(|(kind,mut value)|{
            if matches!(kind.as_str(),"integer"|"fraction"){
                if let Some(map)=&digit_map{value=crate::runtime::intl::remap_digits(&value,map);}
            }
            let u=if kind=="literal"{None}else{Some(unit.to_owned())};
            (kind,value,u)
        }).collect())
    }
    pub(super) fn intl_relatime_method(&mut self,method:&str,receiver:Value,args:&[Value])
        ->Result<Value,String>
    {
        match method {
            "Intl.RelativeTimeFormat"=>Err("TypeError: Intl.RelativeTimeFormat requires new".into()),
            "Intl.RelativeTimeFormat.supportedLocalesOf"=>self.intl_supported_locale_list(args),
            "Intl.RelativeTimeFormat.format"=>{
                let o=self.rtf_this(&receiver)?;
                let parts=self.rtf_parts(o,args)?;
                let mut s=String::new();
                for (_,text,_) in &parts {s.push_str(text);}
                Ok(Value::String(s.into()))
            },
            "Intl.RelativeTimeFormat.formatToParts"=>{
                let o=self.rtf_this(&receiver)?;
                let parts=self.rtf_parts(o,args)?;
                let arr=parts.into_iter().map(|(ty,value,unit)|{
                    let mut fields=vec![
                        ("type".into(),Value::String(ty.into())),
                        ("value".into(),Value::String(value.into())),
                    ];
                    if let Some(u)=unit{fields.push(("unit".into(),Value::String(u.into())));}
                    self.intl_make_object(fields)
                }).collect();
                Ok(self.make_array_value(arr))
            },
            "Intl.RelativeTimeFormat.resolvedOptions"=>{
                let o=self.rtf_this(&receiver)?;
                let fields=SLOTS.iter().filter(|k|**k!="formatLocale").map(|k|((*k).into(),self.rtf_slot(o,k))).collect();
                Ok(self.intl_make_object(fields))
            },
            _=>Err(format!("TypeError: unknown RelativeTimeFormat method: {method}")),
        }
    }
}
