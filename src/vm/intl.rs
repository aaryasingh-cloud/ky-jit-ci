//! ECMA-402 Intl.Locale JS bindings. Locale grammar/canonicalization comes
//! from ICU4X; ToString, option Get ordering and internal slot checks stay here.
//! The implementation is deliberately isolated from optimized numeric paths.
use crate::vm::interpreter::Interpreter;
use crate::runtime::value::{ObjectRef,Value};
use crate::vm::intl_support::symbol_key;
use crate::runtime::symbol::well_known_symbol;
use crate::ir::types::ElemKind;

const LOCALE_FIELDS:&[&str]=&[
    "baseName","calendar","caseFirst","collation","firstDayOfWeek",
    "hourCycle","language","numeric","numberingSystem","region","script",
    "variants",
];
const LOCALE_METHODS:&[&str]=&[
    "maximize","minimize","toString","getCalendars","getCollations",
    "getHourCycles","getNumberingSystems","getTimeZones","getWeekInfo","getTextInfo",
];
impl Interpreter {
    pub(super) fn intl_locale_proto(&mut self)->ObjectRef {
        const CACHE:&str="Intl.Locale";
        if let Some(p)=self.builtin_protos.get(CACHE){return *p;}
        let mut keys=Vec::new();
        for name in LOCALE_FIELDS {keys.push(format!("«get»{name}"));}
        for name in LOCALE_METHODS {keys.push(name.to_string());}
        keys.push("constructor".into());
        let tag_key=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        keys.push(tag_key.clone());
        let shape=self.heap.create_shape("Intl.LocalePrototype".into(),keys,vec![],0,ElemKind::PackedObject);
        let proto=self.heap.allocate(shape,LOCALE_FIELDS.len()+LOCALE_METHODS.len()+2);
        for (i,name) in LOCALE_FIELDS.iter().enumerate(){
            self.heap.get_mut(proto).fields[i]=Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:format!("Intl.Locale.get {name}"),
            };
            self.property_attrs.insert((proto.0,(*name).to_owned()),(false,false,true));
        }
        for (i,name) in LOCALE_METHODS.iter().enumerate(){
            self.heap.get_mut(proto).fields[LOCALE_FIELDS.len()+i]=Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:format!("Intl.Locale.{name}"),
            };
            self.property_attrs.insert((proto.0,(*name).to_owned()),(true,false,true));
        }
        self.heap.get_mut(proto).fields[LOCALE_FIELDS.len()+LOCALE_METHODS.len()]
            =Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Intl.Locale".into()};
        self.property_attrs.insert((proto.0,"constructor".into()),(true,false,true));
        self.heap.get_mut(proto).fields[LOCALE_FIELDS.len()+LOCALE_METHODS.len()+1]
            =Value::String("Intl.Locale".into());
        self.property_attrs.insert((proto.0,tag_key),(false,false,true));
        let parent=self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(proto),Some(parent));
        self.builtin_protos.insert(CACHE.into(),proto);
        proto
    }
    fn intl_locale_wrap(&mut self,tag:String)->Value{
        let shape=self.heap.create_shape("Intl.Locale".into(),vec!["«localeTag»".into()],vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,1);
        self.heap.get_mut(o).fields[0]=Value::String(tag.into());
        let proto=self.intl_locale_proto();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(proto));
        Value::Object(o)
    }
    pub(super) fn intl_locale_get_tag(&self,recv:&Value)->Result<String,String>{
        let Value::Object(o)=recv else {
            return Err("TypeError: Intl.Locale method called on incompatible receiver".into());
        };
        if self.intl_shape_name(*o).as_deref()!=Some("Intl.Locale"){
            return Err("TypeError: Intl.Locale method called on incompatible receiver".into());
        }
        match self.heap.get(*o).fields.first(){
            Some(Value::String(tag))=>Ok(tag.to_string()),
            _=>Err("TypeError: invalid Intl.Locale internal tag".into()),
        }
    }
    fn intl_tag_arg(&mut self,arg:&Value)->Result<String,String>{
        if let Value::Object(o)=arg {
            if self.intl_shape_name(*o).as_deref()==Some("Intl.Locale"){
                return self.intl_locale_get_tag(arg);
            }
        }
        if !matches!(arg,Value::String(_)|Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}) || self.intl_bigint_digits(arg).is_some() {
            return Err("TypeError: Intl.Locale tag must be string or object".into());
        }
        self.intl_to_string(arg)
    }
    /// ECMA-402 CanonicalizeLocaleList: observable length, HasProperty and
    /// indexed Get, preserving order and removing canonical duplicates.
    pub(super) fn intl_locale_list(&mut self,value:&Value)->Result<Vec<String>,String>{
        if matches!(value,Value::Undefined){return Ok(vec![]);}
        if matches!(value,Value::String(_))||matches!(value,Value::Object(o) if self.intl_shape_name(*o).as_deref()==Some("Intl.Locale")){
            let tag=self.intl_tag_arg(value)?;return Ok(vec![crate::runtime::intl::canonical(&tag)?]);
        }
        let object=self.intl_to_object(value.clone())?;
        let length=self.intl_array_length(&object)?;
        let mut out=Vec::new();let mut seen=std::collections::HashSet::new();
        for i in 0..length{
            if i>crate::vm::intl_support::ARRAY_ELEM_CAP{return Err("RangeError: locale list too large".into());}
            let key=Value::String(i.to_string().into());
            if !matches!(Value::Bool(self.vm_has_prop(object.clone(),key.clone())?),Value::Bool(true)){continue;}
            let item=self.intl_get_prop(object.clone(),key)?;
            let tag=self.intl_tag_arg(&item)?;
            let canonical=crate::runtime::intl::canonical(&tag)?;
            if seen.insert(canonical.clone()){out.push(canonical);}
        }
        Ok(out)
    }
    pub(super) fn intl_supported_locale_list(&mut self,args:&[Value])->Result<Value,String>{
        let list=self.intl_locale_list(args.first().unwrap_or(&Value::Undefined))?;
        if let Some(opts)=args.get(1).filter(|v|!matches!(v,Value::Undefined)){
            let opts=self.intl_to_object(opts.clone())?;
            let matcher=self.intl_get_prop(opts,Value::String("localeMatcher".into()))?;
            if !matches!(matcher,Value::Undefined){
                let s=self.intl_to_string(&matcher)?;
                if !matches!(s.as_str(),"lookup"|"best fit"){return Err("RangeError: invalid localeMatcher".into());}
            }
        }
        Ok(self.make_array_value(list.into_iter().filter(|s|crate::runtime::intl::supported_locale(s)).map(|s| Value::String(s.into())).collect()))
    }
    pub(super) fn intl_construct(&mut self,kind:&str,args:&[Value])->Result<Value,String>{
        if kind=="DateTimeFormat"{return self.intl_datetime_construct(args);}
        if kind=="DisplayNames"{return self.intl_display_construct(args);}
        if kind=="DurationFormat"{return self.intl_duration_construct(args);}
        if kind=="NumberFormat" {
            return self.intl_number_construct(args);
        }
        if kind=="PluralRules" {
            return self.intl_plural_construct(args);
        }
        if kind=="Collator" {
            return self.intl_collator_construct(args);
        }
        if kind=="ListFormat" {
            return self.intl_list_construct(args);
        }
        if kind=="Segmenter" {
            return self.intl_segmenter_construct(args);
        }
        if kind=="RelativeTimeFormat" {
            return self.intl_relatime_construct(args);
        }
        if kind!="Locale" {
            return Err(format!("TypeError: Intl.{kind} constructor not implemented"));
        }
        let value=args.first().ok_or("TypeError: Intl.Locale requires a language tag")?;
        let tag=self.intl_tag_arg(value)?;
        let mut locale=crate::runtime::intl::parse(&tag)?;
        let mut long=crate::runtime::intl::long_language(&tag).map(str::to_owned);
        let opts=args.get(1).cloned().unwrap_or(Value::Undefined);
        if matches!(opts,Value::Null){
            return Err("TypeError: Intl.Locale options cannot be null".into());
        }
        let get_option=|this:&mut Self,name:&str| -> Result<Option<String>,String> {
            if matches!(opts,Value::Undefined){return Ok(None)}
            let v=this.intl_get_prop(opts.clone(),Value::String(name.into()))?;
            if matches!(v,Value::Undefined) {return Ok(None);}
            if matches!(v,Value::Symbol(_)){
                return Err("TypeError: Cannot convert Symbol option to string".into());
            }
            Ok(Some(this.intl_to_string(&v)?))
        };
        if let Some(lang)=get_option(self,"language")? {
            if !(2..=8).contains(&lang.len())
                || !lang.bytes().all(|x|x.is_ascii_alphabetic())
                || lang.eq_ignore_ascii_case("root")
                || lang.len()==4 && lang.eq_ignore_ascii_case("undefined")
            {return Err("RangeError: invalid Intl.Locale language".into());}
            long=crate::runtime::intl::long_language(&lang).map(str::to_owned);
            locale.id.language=if long.is_some(){"qaa".parse().unwrap()}else{lang.parse().map_err(|_|"RangeError: invalid language option")?};
        }
        if let Some(script)=get_option(self,"script")? {
            if script.len()!=4 || !script.bytes().all(|x|x.is_ascii_alphabetic()){
                return Err("RangeError: invalid Intl.Locale script".into());
            }
            locale.id.script=Some(script.parse().map_err(|_|"RangeError: invalid script option")?);
        }
        if let Some(region)=get_option(self,"region")? {
            if !((region.len()==2 && region.bytes().all(|x|x.is_ascii_alphabetic()))
                ||(region.len()==3 && region.bytes().all(|x|x.is_ascii_digit()))) {
                return Err("RangeError: invalid Intl.Locale region".into());
            }
            locale.id.region=Some(region.parse().map_err(|_|"RangeError: invalid region option")?);
        }
        if let Some(variants)=get_option(self,"variants")? {
            let mut parsed=icu_locale::subtags::Variants::new();
            for part in variants.split('-') {
                let variant=part.parse::<icu_locale::subtags::Variant>()
                    .map_err(|_|"RangeError: invalid Intl.Locale variant".to_string())?;
                if !parsed.push(variant) {return Err("RangeError: duplicate Intl.Locale variant".into());}
            }
            locale.id.variants=parsed;
        }
        let mut mods=Vec::new();
        for (option,key) in [
            ("calendar","ca"),("collation","co"),("firstDayOfWeek","fw"),
            ("hourCycle","hc"),("caseFirst","kf"),("numeric","kn"),
            ("numberingSystem","nu"),
        ]{
            // Numeric is ToBoolean, unlike every other Unicode extension
            // option; its Get must occur before numberingSystem.
            if option=="numeric" {
                if !matches!(opts,Value::Undefined) {
                    let raw=self.intl_get_prop(opts.clone(),Value::String("numeric".into()))?;
                    if !matches!(raw,Value::Undefined) {
                        mods.push(("kn".into(),if self.intl_truthy(raw){"true".into()}else{"false".into()}));
                    }
                }
                continue;
            }
            if let Some(v)=get_option(self,option)?{
                // WeekdayToUValue maps decimal single digits 0..7, then
                // accepts every well-formed Unicode locale type, including
                // values unknown to the current CLDR week-data provider.
                let v = if option == "firstDayOfWeek" {
                    v.to_ascii_lowercase()
                } else { v };
                let valid=match option {
                    "firstDayOfWeek"=>matches!(v.as_str(),"0"|"1"|"2"|"3"|"4"|"5"|"6"|"7")
                        || v.split('-').all(|part|(3..=8).contains(&part.len())
                            &&part.bytes().all(|x|x.is_ascii_alphanumeric())),
                    "hourCycle"=>matches!(v.as_str(),"h11"|"h12"|"h23"|"h24"),
                    "caseFirst"=>matches!(v.as_str(),"upper"|"lower"|"false"),
                    _=>v.split('-').all(|part|(3..=8).contains(&part.len())
                        &&part.bytes().all(|x|x.is_ascii_alphanumeric())),
                };
                if !valid{return Err(format!("RangeError: invalid Intl.Locale {option} option"));}
                let normalized=if option=="firstDayOfWeek"{
                    match v.as_str(){"1"=>"mon","2"=>"tue","3"=>"wed","4"=>"thu","5"=>"fri","6"=>"sat","0"|"7"=>"sun",_=>&v}.to_owned()
                }else{v.to_ascii_lowercase()};
                mods.push((key.into(),normalized));
            }
        }
        let tag=crate::runtime::intl::restore_language(locale.to_string(),long.as_deref());
        let tag=crate::runtime::intl::with_unicode_options(&tag,&mods)?;
        Ok(self.intl_locale_wrap(tag))
    }
    fn intl_locale_getter(&mut self,name:&str,receiver:Value)->Result<Value,String>{
        let tag=self.intl_locale_get_tag(&receiver)?;
        let v=match name {
            "baseName"=>Some(crate::runtime::intl::base_name(&tag)?),
            "language"=>Some(crate::runtime::intl::language(&tag)?),
            "script"=>crate::runtime::intl::script(&tag)?,
            "region"=>crate::runtime::intl::region(&tag)?,
            "calendar"=>crate::runtime::intl::extension(&tag,"ca")?,
            "collation"=>crate::runtime::intl::extension(&tag,"co")?,
            "firstDayOfWeek"=>crate::runtime::intl::extension(&tag,"fw")?,
            "hourCycle"=>crate::runtime::intl::extension(&tag,"hc")?,
            "caseFirst"=>crate::runtime::intl::extension(&tag,"kf")?,
            "numberingSystem"=>crate::runtime::intl::extension(&tag,"nu")?,
            "numeric"=>return Ok(Value::Bool(
                matches!(crate::runtime::intl::extension(&tag,"kn")?.as_deref(),Some("true"))
            )),
            "variants"=> {
                let loc=crate::runtime::intl::parse(&tag)?;
                if loc.id.variants.is_empty(){None}else{Some(loc.id.variants.to_string())}
            },
            _=>return Ok(Value::Undefined),
        };
        Ok(v.map(|s| Value::String(s.into())).unwrap_or(Value::Undefined))
    }
    fn intl_locale_method(&mut self,name:&str,recv:Value,args:&[Value])->Result<Value,String>{
        let tag=self.intl_locale_get_tag(&recv)?;
        match name {
            "toString"=>Ok(Value::String(tag.into())),
            "maximize"=>Ok(self.intl_locale_wrap(crate::runtime::intl::maximize(&tag)?)),
            "minimize"=>Ok(self.intl_locale_wrap(crate::runtime::intl::minimize(&tag)?)),
            "getTextInfo"=>{
                let value=crate::runtime::intl::locale_direction(&tag)?.map(|s|Value::String(s.into())).unwrap_or(Value::Undefined);
                Ok(self.intl_make_object(vec![("direction".into(),value)]))
            }
            "getCalendars"=>Ok(self.make_array_value(crate::runtime::intl::locale_calendars(&tag)?.into_iter().map(|s| Value::String(s.into())).collect())),
            "getHourCycles"=>Ok(self.make_array_value(crate::runtime::intl::locale_hour_cycles(&tag)?.into_iter().map(|s| Value::String(s.into())).collect())),
            "getNumberingSystems"=>{
                let val=match crate::runtime::intl::extension(&tag,"nu")?{
                    Some(v)=>v,
                    None=>crate::runtime::intl::decimal_numbering_system(&tag)?,
                };
                Ok(self.make_array_value(vec![Value::String(val.into())]))
            }
            "getCollations"=>Ok(self.make_array_value(crate::runtime::intl::locale_collations(&tag)?.into_iter().map(|s| Value::String(s.into())).collect())),
            "getTimeZones"=>Ok(match crate::runtime::intl::locale_time_zones(&tag)?{
                Some(zones)=>self.make_array_value(zones.into_iter().map(|s| Value::String(s.into())).collect()),
                None=>Value::Undefined,
            }),
            "getWeekInfo"=>{
                let mut loc=crate::runtime::intl::parse(&tag)?;
                let region=crate::runtime::intl::locale_data_region(&tag)?;
                loc.id.region=Some(region.parse().map_err(|_|"RangeError: invalid locale region")?);
                for key in ["rg","sd"]{
                    loc.extensions.unicode.keywords.remove(key.parse::<icu_locale::extensions::unicode::Key>().unwrap());
                }
                let info=icu_calendar::week::WeekInformation::try_new((&loc).into()).map_err(|e|format!("RangeError: week data: {e}"))?;
                let mut days:Vec<_>=info.weekend().map(|d|d as u8).collect();days.sort_unstable();
                let weekend=self.make_array_value(days.into_iter().map(|d|Value::Number(d as f64)).collect());
                Ok(self.intl_make_object(vec![("firstDay".into(),Value::Number(info.first_weekday as u8 as f64)),("weekend".into(),weekend)]))
            },
            _=>Err(format!("TypeError: invalid Intl.Locale method {name}")),
        }
    }
    pub(super) fn intl_builtin(&mut self,method:&str,receiver:Value,args:&[Value])
        ->Result<Value,String>
    {
        if method.starts_with("Intl.DateTimeFormat"){return self.intl_datetime_method(method,receiver,args);}
        if method.starts_with("Intl.DisplayNames"){return self.intl_display_method(method,receiver,args);}
        if method.starts_with("Intl.DurationFormat"){return self.intl_duration_method(method,receiver,args);}
        if method.starts_with("Intl.NumberFormat") {
            return self.intl_number_method(method,receiver,args);
        }
        if method.starts_with("Intl.PluralRules") {
            return self.intl_plural_method(method,receiver,args);
        }
        if method.starts_with("Intl.Collator") {
            return self.intl_collator_method(method,receiver,args);
        }
        if method.starts_with("Intl.ListFormat") {
            return self.intl_list_method(method,receiver,args);
        }
        if method.starts_with("Intl.Segmenter.") || method.starts_with("Intl.Segments.") ||
            method.starts_with("Intl.SegmentIterator.") || method=="Intl.Segmenter" {
            return self.intl_segmenter_method(method,receiver,args);
        }
        if method.starts_with("Intl.RelativeTimeFormat") {
            return self.intl_relatime_method(method,receiver,args);
        }
        match method {
            "Intl.Locale"=>Err("TypeError: Intl.Locale must be called with new".into()),
            "Intl.getCanonicalLocales"=>{
                let list=self.intl_locale_list(args.first().unwrap_or(&Value::Undefined))?;
                Ok(self.make_array_value(list.into_iter().map(|s| Value::String(s.into())).collect()))
            }
            "Intl.supportedValuesOf"=>{
                let key=self.intl_to_string(args.first().unwrap_or(&Value::Undefined))?;
                if key=="currency"{return Ok(self.intl_supported_currencies());}
                if key=="numberingSystem"{
                    return Ok(self.make_array_value(crate::runtime::intl::numbering_system_ids().into_iter().map(|s| Value::String(s.into())).collect()));
                }
                if key=="collation"{
                    return Ok(self.make_array_value(crate::runtime::intl::supported_collations().into_iter().map(|s| Value::String(s.into())).collect()));
                }
                if key=="timeZone"{
                    return Ok(self.make_array_value(crate::runtime::intl::time_zone_ids().into_iter().map(|s| Value::String(s.into())).collect()));
                }
                let values:&[&str]=match key.as_str(){
                    "unit"=>&["acre","bit","byte","celsius","centimeter","day","degree","fahrenheit","fluid-ounce","foot","gallon","gigabit","gigabyte","gram","hectare","hour","inch","kilobit","kilobyte","kilogram","kilometer","liter","megabit","megabyte","meter","microsecond","mile","mile-scandinavian","milliliter","millimeter","millisecond","minute","month","nanosecond","ounce","percent","petabyte","pound","second","stone","terabit","terabyte","week","yard","year"],
                    "calendar"=>&["buddhist","chinese","coptic","dangi","ethioaa","ethiopic","gregory","hebrew","indian","islamic-civil","islamic-tbla","islamic-umalqura","iso8601","japanese","persian","roc"],
                    _=>return Err("RangeError: unsupported Intl.supportedValuesOf key".into())
                };
                Ok(self.make_array_value(values.iter().map(|s|Value::String(s.to_string().into())).collect()))
            },
            m if m.starts_with("Intl.Locale.get ")=>{
                self.intl_locale_getter(&m["Intl.Locale.get ".len()..],receiver)
            }
            m if m.starts_with("Intl.Locale.")=>{
                self.intl_locale_method(&m["Intl.Locale.".len()..],receiver,args)
            }
            _=>Err(format!("TypeError: unimplemented Intl operation {method}")),
        }
    }
}
