//! ECMA-402 NumberFormat: observable option coercions/validation and
//! instance internal slots. The numeric fast path delegates localized glyphs,
//! grouping, digit systems and decimal symbols to ICU4X compiled CLDR data.
use crate::vm::interpreter::Interpreter;
use crate::runtime::value::{ObjectRef,Value};
use crate::vm::intl_support::symbol_key;
use crate::runtime::symbol::well_known_symbol;
use crate::ir::types::ElemKind;

// CLDR patterns, rather than English names, provide both the unit inflection
// and the position of the number. Keep numeric formatting in the decimal path.
fn icu_unit_parts(locale:&icu_locale::Locale, value:&fixed_decimal::Decimal, unit:&str, width:&str, number:&[(String,String)]) -> Option<Vec<(String,String)>> {
    use icu_experimental::{provider::Baked,dimension::provider::units::categorized_display_names::*};
    use icu_provider::prelude::*;
    use icu_pattern::PatternItem;
    let loc=DataLocale::from(locale);
    let attr=format!("{width}-{unit}");
    let attr=DataMarkerAttributes::try_from_str(&attr).ok()?;
    let mut meta=DataRequestMetadata::default();meta.silent=true;
    let req=DataRequest{id:DataIdentifierBorrowed::for_marker_attributes_and_locale(attr,&loc),metadata:meta};
    macro_rules! get {($($m:ty),+) => {{
        let mut result:Option<DataPayload<UnitsNamesDurationCoreV1>>=None;
        $(if result.is_none(){result=DataProvider::<$m>::load(&Baked,req).ok().map(|v|v.payload.cast());})+
        result
    }}}
    let data=get!(UnitsNamesDurationCoreV1,UnitsNamesDurationExtendedV1,UnitsNamesDurationOutlierV1,
        UnitsNamesLengthCoreV1,UnitsNamesLengthExtendedV1,UnitsNamesLengthOutlierV1,
        UnitsNamesAreaCoreV1,UnitsNamesAreaExtendedV1,UnitsNamesAreaOutlierV1,
        UnitsNamesMassCoreV1,UnitsNamesMassExtendedV1,UnitsNamesMassOutlierV1,
        UnitsNamesVolumeCoreV1,UnitsNamesVolumeExtendedV1,UnitsNamesVolumeOutlierV1)?;
    let rules=icu_plurals::PluralRules::try_new_cardinal(locale.into()).ok()?;
    let pattern=data.get().get((&value.absolute).into(),&rules);
    let mut out=Vec::new();
    for item in pattern.iter(){
        match item{
            PatternItem::Placeholder(_)=>out.extend_from_slice(number),
            PatternItem::Literal(lit)=>{
                let middle=lit.trim_matches(char::is_whitespace);
                if middle.is_empty(){if !lit.is_empty(){out.push(("literal".into(),lit.into()));}continue;}
                let start=lit.len()-lit.trim_start_matches(char::is_whitespace).len();
                if start>0{out.push(("literal".into(),lit[..start].into()));}
                out.push(("unit".into(),middle.into()));
                let end=start+middle.len();
                if end<lit.len(){out.push(("literal".into(),lit[end..].into()));}
            }
        }
    }
    Some(out)
}

pub(super) fn unit_parts(locale:&icu_locale::Locale,value:&fixed_decimal::Decimal,unit:&str,width:&str,number:&[(String,String)])->Option<Vec<(String,String)>>{
    // CLDR unit data also includes compound and digital units not in
    // the ICU4X 2.4 categorized unit provider inventory.
    if let Some(parts)=icu_unit_parts(locale,value,unit,width,number){
        if parts.iter().any(|(k,_)|k=="unit"){return Some(parts);}
    }
    let rules=icu_plurals::PluralRules::try_new_cardinal(locale.into()).ok()?;
    let cat=crate::runtime::intl::plural_category_name(rules.category_for(value));
    let find=|unit:&str,field:&str|crate::runtime::intl::number_unit_pattern(locale,&format!("{width}|unit|{unit}|{field}"));
    let pattern=find(unit,&format!("unitPattern-count-{cat}")).or_else(||find(unit,"unitPattern-count-other"));
    if let Some(pattern)=pattern{
        let mut out=vec![];
        for (i,part) in pattern.split("{0}").enumerate(){
            if i>0{out.extend_from_slice(number);}
            if !part.is_empty(){
                let trimmed=part.trim_matches(char::is_whitespace);
                let start=part.len()-part.trim_start_matches(char::is_whitespace).len();
                if start>0{out.push(("literal".into(),part[..start].into()));}
                if !trimmed.is_empty(){out.push(("unit".into(),trimmed.into()));}
                let end=start+trimmed.len();
                if end<part.len(){out.push(("literal".into(),part[end..].into()));}
            }
        }
        return Some(out);
    }
    if let Some((num,den))=unit.split_once("-per-"){
        let mut base=unit_parts(locale,value,num,width,number)?;
        if let Some(per)=find(den,"perUnitPattern"){
            if let Some((a,b))=per.split_once("{0}"){
                if !a.is_empty(){base.insert(0,("unit".into(),a.into()));}
                if !b.is_empty(){
                    if let Some((k,v))=base.last_mut(){if k=="unit"{v.push_str(b);return Some(base);}}
                    base.push(("unit".into(),b.into()));
                }
                return Some(base);
            }
        }
    }
    None
}

/// Apply CLDR currency affixes to already rounded and localized digits.
/// Using the patterns directly preserves the ECMA-402 precision options
/// (the convenience currency formatter would round again).
fn currency_parts(locale:&icu_locale::Locale, code:&str, display:&str, accounting:bool, number:&[(String,String)]) -> Option<Vec<(String,String)>> {
    use icu_experimental::{provider::Baked,dimension::{currency::CurrencyType,provider::currency::{essentials::CurrencyEssentialsV1,symbols::CurrencySymbolsV1}}};
    use icu_provider::prelude::*;
    use icu_pattern::{DoublePlaceholderKey,PatternItem};
    let currency=CurrencyType::try_from_str(code).ok()?;
    let loc=DataLocale::from(locale);
    let mut meta=DataRequestMetadata::default();meta.silent=true;
    let mut attr=Default::default();
    let symbol_data=if display=="code"{None}else{
        let width=if display=="narrowSymbol"{CurrencySymbolsV1::NARROW}else{CurrencySymbolsV1::SHORT};
        DataProvider::<CurrencySymbolsV1>::load(&Baked,DataRequest{
            id:DataIdentifierBorrowed::for_marker_attributes_and_locale(CurrencySymbolsV1::make_attributes(currency,width,&mut attr),&loc),metadata:meta
        }).ok()
    };
    let (symbol,alpha_start,alpha_end)=symbol_data.as_ref().map(|r|{
        let x=r.payload.get();(x.as_str(),x.starts_with_letter(),x.ends_with_letter())
    }).unwrap_or((code,true,true));
    let data=DataProvider::<CurrencyEssentialsV1>::load(&Baked,DataRequest{
        id:DataIdentifierBorrowed::for_locale(&loc),metadata:meta
    }).ok()?;
    let ess=data.payload.get();
    let minus=number.iter().find(|(k,_)|k=="minusSign");
    let plus=number.iter().find(|(k,_)|k=="plusSign");
    let explicit=if minus.is_some(){
        if accounting{ess.get_negative_accounting(alpha_start,alpha_end)}else{ess.get_negative(alpha_start,alpha_end)}
    }else{None};
    let pattern=explicit.unwrap_or_else(||if accounting{ess.get_positive_accounting(alpha_start,alpha_end)}else{ess.get_positive(alpha_start,alpha_end)});
    let mut out=vec![];
    if explicit.is_none(){if let Some(sign)=minus.or(plus){out.push(sign.clone());}}
    for item in pattern.iter(){
        match item{
            PatternItem::Placeholder(DoublePlaceholderKey::Place0)=>out.extend(number.iter().filter(|(k,_)|k!="minusSign"&&k!="plusSign").cloned()),
            PatternItem::Placeholder(DoublePlaceholderKey::Place1)=>{if !symbol.is_empty(){out.push(("currency".into(),symbol.into()));}},
            PatternItem::Literal(lit)=>{
                // CLDR's explicit negative patterns can contain either
                // parentheses or a minus sign. The sign itself is not literal.
                let mut rest=lit;
                if let Some((_,sign))=minus{
                    if !sign.is_empty(){
                        if let Some(i)=rest.find(sign.as_str()){
                            if i>0{out.push(("literal".into(),rest[..i].into()));}
                            out.push(("minusSign".into(),sign.clone()));rest=&rest[i+sign.len()..];
                        }
                    }
                }
                if !rest.is_empty(){out.push(("literal".into(),rest.into()));}
            }
        }
    }
    Some(out)
}

fn currency_digits(code:&str)->u8{
    use icu_experimental::{provider::Baked,dimension::{currency::CurrencyType,provider::currency::fractions::CurrencyFractionsV1}};
    use icu_provider::prelude::*;
    let Ok(currency)=CurrencyType::try_from_str(code) else{return 2};
    DataProvider::<CurrencyFractionsV1>::load(&Baked,Default::default())
        .map(|r|r.payload.get().resolve(currency).digits).unwrap_or(2)
}

const SLOTS:&[&str]=&[
    "locale","numberingSystem","style","currency","currencyDisplay",
    "currencySign","unit","unitDisplay","minimumIntegerDigits",
    "minimumFractionDigits","maximumFractionDigits",
    "minimumSignificantDigits","maximumSignificantDigits","useGrouping",
    "notation","compactDisplay","signDisplay","roundingIncrement",
    "roundingMode","roundingPriority","trailingZeroDisplay",
];
const METHODS:&[&str]=&[
    "resolvedOptions","formatToParts","formatRange","formatRangeToParts",
];

impl Interpreter {
    pub(super) fn intl_number_proto(&mut self)->ObjectRef{
        if let Some(p)=self.builtin_protos.get("Intl.NumberFormat"){return *p;}
        let mut keys=vec!["«get»format".to_string()];
        keys.extend(METHODS.iter().map(|s|s.to_string()));
        keys.push("constructor".into());
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        keys.push(tag.clone());
        let shape=self.heap.create_shape("Intl.NumberFormatPrototype".into(),keys,vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,METHODS.len()+3);
        self.heap.get_mut(o).fields[0]=Value::BuiltinMethod{
            receiver:Box::new(Value::Null),method:"Intl.NumberFormat.get format".into()};
        self.property_attrs.insert((o.0,"format".into()),(false,false,true));
        for (i,m) in METHODS.iter().enumerate(){
            self.heap.get_mut(o).fields[i+1]=Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:format!("Intl.NumberFormat.{m}"),
            };
            self.property_attrs.insert((o.0,(*m).into()),(true,false,true));
        }
        self.heap.get_mut(o).fields[METHODS.len()+1]=Value::BuiltinMethod{
            receiver:Box::new(Value::Null),method:"Intl.NumberFormat".into()};
        self.property_attrs.insert((o.0,"constructor".into()),(true,false,true));
        self.heap.get_mut(o).fields[METHODS.len()+2]=Value::String("Intl.NumberFormat".into());
        self.property_attrs.insert((o.0,tag),(false,false,true));
        let parent=self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(parent));
        self.builtin_protos.insert("Intl.NumberFormat".into(),o);
        o
    }
    fn numberformat_slot(&self,o:ObjectRef,key:&str)->Value {
        if let Some(name)=self.intl_shape_name(o) {
            if name=="Intl.NumberFormat" {
                if let Some(shape)=self.heap.get_shape(self.heap.get(o).shape_id) {
                    let hidden=format!("«nf»{key}");
                    if let Some(index)=shape.field_names.iter().position(|n|n==&hidden){
                        return self.heap.get(o).fields.get(index).cloned().unwrap_or(Value::Undefined);
                    }
                }
            }
        }
        Value::Undefined
    }
    fn numberformat_this(&self,recv:&Value)->Result<ObjectRef,String>{
        if let Value::Object(o)=recv{
            if self.intl_shape_name(*o).as_deref()==Some("Intl.NumberFormat"){return Ok(*o)}
        }
        Err("TypeError: Intl.NumberFormat method requires a NumberFormat receiver".into())
    }
    fn numberformat_get_str(&self,o:ObjectRef,key:&str)->String {
        if let Value::String(s)=self.numberformat_slot(o,key){s.to_string()}else{String::new()}
    }
    fn numberformat_get_u8(&self,o:ObjectRef,key:&str,default:u8)->u8 {
        match self.numberformat_slot(o,key){
            Value::Number(n)=>n as u8,Value::Int(n)=>n as u8,_=>default
        }
    }
    pub(super) fn numberformat_option(&mut self,opts:&Value,key:&str)->Result<Option<Value>,String>{
        if matches!(opts,Value::Undefined){return Ok(None)}
        let got=self.intl_get_prop(opts.clone(),Value::String(key.into()))?;
        if matches!(got,Value::Undefined){Ok(None)}else{Ok(Some(got))}
    }
    pub(super) fn numberformat_string(&mut self,opts:&Value,key:&str,allowed:&[&str],default:&str)
        ->Result<String,String>
    {
        match self.numberformat_option(opts,key)? {
            None=>Ok(default.into()),
            Some(v)=>{
                if matches!(v,Value::Symbol(_)){
                    return Err("TypeError: cannot convert Symbol to string".into());
                }
                let s=self.intl_to_string(&v)?;
                if !allowed.is_empty()&&!allowed.contains(&s.as_str()){
                    return Err(format!("RangeError: invalid Intl.NumberFormat {key} option"));
                }
                Ok(s)
            }
        }
    }
    pub(super) fn numberformat_int(&mut self,opts:&Value,key:&str,min:u8,max:u8,default:u8)
        ->Result<u8,String>
    {
        let Some(v)=self.numberformat_option(opts,key)? else{return Ok(default)};
        let n=self.intl_to_number(&v)?;
        if !n.is_finite() || n < min as f64 || n > max as f64 {
            return Err(format!("RangeError: invalid Intl.NumberFormat {key} option"));
        }
        Ok(n.trunc() as u8)
    }
    pub(super) fn numberformat_locales(&mut self,value:&Value)->Result<String,String>{
        Ok(self.intl_locale_list(value)?.into_iter().find(|s|crate::runtime::intl::supported_locale(s)).unwrap_or_else(||"en-US".into()))
    }
    pub(super) fn intl_number_construct(&mut self,args:&[Value])->Result<Value,String>{
        let locale=self.numberformat_locales(args.first().unwrap_or(&Value::Undefined))?;
        let opts=args.get(1).cloned().unwrap_or(Value::Undefined);
        if matches!(opts,Value::Null){
            return Err("TypeError: Intl.NumberFormat options cannot be null".into());
        }
        // ECMA-402 GetOption order is observable through property getters.
        self.numberformat_string(&opts,"localeMatcher",&["lookup","best fit"],"best fit")?;
        let ns=match self.numberformat_option(&opts,"numberingSystem")? {
            Some(v)=>Some(self.intl_to_string(&v)?),None=>None,
        };
        if ns.as_ref().is_some_and(|ns|!ns.split('-').all(|s|(3..=8).contains(&s.len())&&s.bytes().all(|b|b.is_ascii_alphanumeric()))) {
            return Err("RangeError: invalid numberingSystem".into());
        }
        let (resolved_locale,resolved_nu,locale_with_num)=crate::runtime::intl::resolve_numbering_system(&locale,ns.as_deref())?;
        let style=self.numberformat_string(&opts,"style",&["decimal","percent","currency","unit"],"decimal")?;
        let currency=match self.numberformat_option(&opts,"currency")? {
            Some(v)=>{let c=self.intl_to_string(&v)?;
                if c.len()!=3||!c.bytes().all(|c|c.is_ascii_alphabetic()){return Err("RangeError: malformed ISO 4217 currency".into());}c},
            None=>String::new(),
        };
        if !currency.is_empty() && (currency.len()!=3 || !currency.bytes().all(|c|c.is_ascii_alphabetic())){
            return Err("RangeError: malformed ISO 4217 currency".into())
        }
        if style=="currency"&&currency.is_empty(){return Err("TypeError: currency option required for currency style".into());}
        let currency_display=self.numberformat_string(&opts,"currencyDisplay",
            &["code","symbol","narrowSymbol","name"],"symbol")?;
        let currency_sign=self.numberformat_string(&opts,"currencySign",
            &["standard","accounting"],"standard")?;
        let unit=match self.numberformat_option(&opts,"unit")? {
            Some(v)=>{
                let u=self.intl_to_string(&v)?;
                let allowed=&["acre","bit","byte","celsius","centimeter","day","degree","fahrenheit","fluid-ounce","foot","gallon","gigabit","gigabyte","gram","hectare","hour","inch","kilobit","kilobyte","kilogram","kilometer","liter","megabit","megabyte","meter","microsecond","mile","mile-scandinavian","milliliter","millimeter","millisecond","minute","month","nanosecond","ounce","percent","petabyte","pound","second","stone","terabit","terabyte","week","yard","year"];
                let mut parts=u.split("-per-");
                if !parts.next().is_some_and(|p|allowed.contains(&p))||
                   parts.next().is_some_and(|p|!allowed.contains(&p))||parts.next().is_some(){
                    return Err("RangeError: malformed Intl unit".into());
                }u
            },None=>String::new(),
        };
        let unit_display=self.numberformat_string(&opts,"unitDisplay",
            &["long","short","narrow"],"short")?;
        if style=="currency"&&currency.is_empty() {
            return Err("TypeError: currency option required for currency style".into());
        }
        if style=="unit"&&unit.is_empty() {
            return Err("TypeError: unit option required for unit style".into());
        }
        let notation=self.numberformat_string(&opts,"notation",
            &["standard","scientific","engineering","compact"],"standard")?;
        let min_integer=self.numberformat_int(&opts,"minimumIntegerDigits",1,21,1)?;
        let currency_digits=currency_digits(&currency.to_ascii_uppercase());
        let fraction_default=if style=="percent"{0}
            else if style=="currency"&&notation=="standard"{currency_digits}else{3};
        let min_default=if style=="currency"&&notation=="standard"{currency_digits}else{0};
        let min_frac=self.numberformat_option(&opts,"minimumFractionDigits")?;
        let max_frac=self.numberformat_option(&opts,"maximumFractionDigits")?;
        let min_sig=self.numberformat_option(&opts,"minimumSignificantDigits")?;
        let max_sig=self.numberformat_option(&opts,"maximumSignificantDigits")?;
        let inc=self.numberformat_option(&opts,"roundingIncrement")?;
        let increment=if let Some(v)=inc{
            let n=self.intl_to_number(&v)?;
            if !n.is_finite()||!(1.0..=5000.0).contains(&n){return Err("RangeError: invalid roundingIncrement".into());}
            n.trunc() as u16
        }else{1};
        if !matches!(increment,1|2|5|10|20|25|50|100|200|250|500|1000|2000|2500|5000){return Err("RangeError: invalid roundingIncrement".into());}
        let rounding_mode=self.numberformat_string(&opts,"roundingMode",
            &["ceil","floor","expand","trunc","halfCeil","halfFloor","halfExpand","halfTrunc","halfEven"],"halfExpand")?;
        let rounding_priority=self.numberformat_string(&opts,"roundingPriority",&["auto","morePrecision","lessPrecision"],"auto")?;
        let compact_default=notation=="compact"&&rounding_priority=="auto"&&min_frac.is_none()&&max_frac.is_none()&&min_sig.is_none()&&max_sig.is_none();
        let rounding_priority=if compact_default{"morePrecision".into()}else{rounding_priority};

        let trailing_zero_display=self.numberformat_string(&opts,"trailingZeroDisplay",&["auto","stripIfInteger"],"auto")?;
        let need_fraction=rounding_priority!="auto"||(min_sig.is_none()&&max_sig.is_none());
        let get_fraction=|this:&mut Self,v:Option<Value>|->Result<Option<u8>,String>{
            if let Some(v)=v{let n=this.intl_to_number(&v)?;if !n.is_finite()||!(0.0..=100.0).contains(&n){return Err("RangeError: invalid fraction digit count".into());}Ok(Some(n.trunc() as u8))}else{Ok(None)}
        };
        let (min_fraction,max_fraction)=if compact_default{(0,0)}else if need_fraction{
            let lo=get_fraction(self,min_frac)?;let hi=get_fraction(self,max_frac)?;
            let lo=lo.unwrap_or_else(||min_default.min(hi.unwrap_or(min_default)));
            let hi=hi.unwrap_or(fraction_default.max(lo));
            if hi<lo{return Err("RangeError: maximumFractionDigits less than minimumFractionDigits".into());}
            (lo,hi)
        }else{(0,0)};
        let (min_significant,max_significant)=if compact_default{(Some(1),Some(2))}else if min_sig.is_some()||max_sig.is_some()||rounding_priority!="auto"{
            let get=|this:&mut Self, v:Option<Value>,default:u8|->Result<u8,String>{
                if let Some(v)=v{
                    let n=this.intl_to_number(&v)?;
                    if !n.is_finite()||n<1.0||n>21.0{
                        return Err("RangeError: invalid significant digit count".into())
                    }
                    Ok(n.trunc() as u8)
                }else{Ok(default)}
            };
            let min=get(self,min_sig,1)?;
            let max=get(self,max_sig,21)?;
            if max<min {return Err("RangeError: significant digit range".into());}
            (Some(min),Some(max))
        }else{(None,None)};
        if increment!=1{
            if min_significant.is_some()||rounding_priority!="auto"{return Err("TypeError: roundingIncrement requires fraction rounding".into());}
            if min_fraction!=max_fraction{return Err("RangeError: roundingIncrement requires equal fraction digits".into());}
        }
        let compact_display=self.numberformat_string(&opts,"compactDisplay",&["short","long"],"short")?;
        let default_group=if notation=="compact"{"min2"}else{"auto"};
        let group=match self.numberformat_option(&opts,"useGrouping")?{
            None=>default_group.into(),
            Some(v) if !self.intl_truthy(v.clone())=>"false".into(),
            Some(Value::Bool(true))=>"always".into(),
            Some(v)=>{let s=self.intl_to_string(&v)?;match s.as_str(){"auto"|"always"|"min2"=>s,"true"|"false"=>default_group.into(),_=>return Err("RangeError: invalid useGrouping".into())}},
        };
        let sign_display=self.numberformat_string(&opts,"signDisplay",
            &["auto","never","always","exceptZero","negative"],"auto")?;
        let mut values=vec![
            Value::String(resolved_locale.into()),Value::String(resolved_nu.into()),
            Value::String(style.into()),Value::String(currency.to_ascii_uppercase().into()),
            Value::String(currency_display.into()),Value::String(currency_sign.into()),
            Value::String(unit.into()),Value::String(unit_display.into()),
            Value::Number(min_integer as f64),Value::Number(min_fraction as f64),
            Value::Number(max_fraction as f64),
            min_significant.map(|n|Value::Number(n as f64)).unwrap_or(Value::Undefined),
            max_significant.map(|n|Value::Number(n as f64)).unwrap_or(Value::Undefined),
            Value::String(group.into()),Value::String(notation.into()),Value::String(compact_display.into()),
            Value::String(sign_display.into()),Value::Number(increment as f64),
            Value::String(rounding_mode.into()),Value::String(rounding_priority.into()),
            Value::String(trailing_zero_display.into()),Value::String(locale_with_num.into()),
        ];
        let shape=self.heap.create_shape("Intl.NumberFormat".into(),
            SLOTS.iter().copied().chain(std::iter::once("formatLocale")).map(|s|format!("«nf»{s}")).collect(),vec![],0,ElemKind::PackedObject);
        let obj=self.heap.allocate(shape,values.len());
        self.heap.get_mut(obj).fields=std::mem::take(&mut values);
        let proto=self.intl_number_proto();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(obj),Some(proto));
        Ok(Value::Object(obj))
    }
    fn numberformat_parts(&mut self,o:ObjectRef,args:&[Value])->Result<Vec<(String,String)>,String>{
        let input=args.first().cloned().unwrap_or(Value::Undefined);
        let primitive=if self.intl_bigint_digits(&input).is_some(){input}else{self.intl_to_primitive(input,true)?};
        self.numberformat_primitive_parts(o,primitive)
    }
    fn numberformat_primitive_parts(&mut self,o:ObjectRef,primitive:Value)->Result<Vec<(String,String)>,String>{
        use fixed_decimal::{Decimal,FloatPrecision,Sign,SignedRoundingMode as S,UnsignedRoundingMode as U,RoundingIncrement as I};
        use icu_decimal::{DecimalFormatter,options::{DecimalFormatterOptions,GroupingStrategy}};
        use writeable::{Writeable,PartsWrite,Part};
        struct Sink{parts:Vec<(String,String)>,kind:String}
        impl std::fmt::Write for Sink{
            fn write_str(&mut self,s:&str)->std::fmt::Result{
                if s.is_empty(){return Ok(());}
                if let Some((k,v))=self.parts.last_mut(){if *k==self.kind{v.push_str(s);return Ok(());}}
                self.parts.push((self.kind.clone(),s.into()));Ok(())
            }
        }
        impl PartsWrite for Sink{
            type SubPartsWrite=Self;
            fn with_part(&mut self,p:Part,mut f:impl FnMut(&mut Self)->std::fmt::Result)->std::fmt::Result{
                let old=std::mem::replace(&mut self.kind,p.value.into());let r=f(self);self.kind=old;r
            }
        }
        let loc=crate::runtime::intl::parse(&self.numberformat_get_str(o,"formatLocale"))?;
        let ns=self.numberformat_get_str(o,"numberingSystem");
        let style=self.numberformat_get_str(o,"style");
        let sym=|field:&str,default:&str|crate::runtime::intl::number_pattern(&loc,&ns,"symbols",field).unwrap_or_else(||default.into());
        let exact=if let Some(d)=self.intl_bigint_digits(&primitive){Decimal::try_from_str(&d).ok()}
            else if let Value::String(s)=&primitive{
                let t=s.trim_matches(crate::runtime::regexp::is_js_whitespace);
                Decimal::try_from_str(t).ok()
            }else{None};
        let mut value=if let Some(v)=exact{Some(v)}else{
            let n=self.intl_to_number(&primitive)?;
            if !n.is_finite(){
                let sign=self.numberformat_get_str(o,"signDisplay");
                let mut parts=Vec::new();
                if n.is_nan()&&sign=="always"{parts.push(("plusSign".into(),"+".into()));}
                if !n.is_nan()&&sign!="never"{
                    if n.is_sign_negative(){parts.push(("minusSign".into(),"-".into()));}
                    else if matches!(sign.as_str(),"always"|"exceptZero"){parts.push(("plusSign".into(),"+".into()));}
                }
                parts.push((if n.is_nan(){"nan"}else{"infinity"}.into(),if n.is_nan(){sym("nan","NaN")}else{sym("infinity","∞")}));
                if style=="currency"{
                    let currency=self.numberformat_get_str(o,"currency");
                    let display=self.numberformat_get_str(o,"currencyDisplay");
                    let accounting=self.numberformat_get_str(o,"currencySign")=="accounting";
                    if let Some(v)=currency_parts(&loc,&currency,&display,accounting,&parts){parts=v;}
                }else if style=="percent"{parts=Self::percent_parts(&loc,&ns,parts);}
                else if style=="unit"{
                    if let Some(v)=unit_parts(&loc,&Decimal::from(2),&self.numberformat_get_str(o,"unit"),&self.numberformat_get_str(o,"unitDisplay"),&parts){parts=v;}
                }
                return Ok(parts);
            }
            Some(Decimal::try_from_f64(n,FloatPrecision::RoundTrip).map_err(|_|"RangeError: decimal quantity not representable")?)
        }.unwrap();
        if style=="percent"{value.multiply_pow10(2);}
        let notation=self.numberformat_get_str(o,"notation");
        let mut options=DecimalFormatterOptions::default();
        options.grouping_strategy=Some(match self.numberformat_get_str(o,"useGrouping").as_str(){
            "false"=>GroupingStrategy::Never,"always"=>GroupingStrategy::Always,"min2"=>GroupingStrategy::Min2,_=>GroupingStrategy::Auto
        });
        let compact=if notation=="compact" {
            Some(if self.numberformat_get_str(o,"compactDisplay")=="long"{
                icu_decimal::CompactDecimalFormatter::try_new_long((&loc).into(),options.into())
            }else{icu_decimal::CompactDecimalFormatter::try_new_short((&loc).into(),options.into())}
                .map_err(|e|format!("RangeError: compact notation locale: {e}"))?)
        }else{None};
        let magnitude=|n:&Decimal|if n.is_zero(){0}else{n.nonzero_magnitude_start()};
        let exponent_for=|m:i16|match notation.as_str(){
            "scientific"=>m,"engineering"=>m.div_euclid(3)*3,
            "compact"=>compact.as_ref().map(|f|f.compact_exponent_for_magnitude(m) as i16).unwrap_or(0),
            _=>0
        };
        let original=value.clone();
        let mut exponent=exponent_for(magnitude(&value));
        let min=self.numberformat_get_u8(o,"minimumFractionDigits",0) as i16;
        let max=self.numberformat_get_u8(o,"maximumFractionDigits",3) as i16;
        let mode=match self.numberformat_get_str(o,"roundingMode").as_str(){
            "ceil"=>S::Ceil,"floor"=>S::Floor,"halfCeil"=>S::HalfCeil,"halfFloor"=>S::HalfFloor,
            "expand"=>S::Unsigned(U::Expand),"trunc"=>S::Unsigned(U::Trunc),"halfTrunc"=>S::Unsigned(U::HalfTrunc),
            "halfEven"=>S::Unsigned(U::HalfEven),_=>S::Unsigned(U::HalfExpand)
        };
        let increment=match self.numberformat_slot(o,"roundingIncrement"){Value::Number(n)=>n as u16,_=>1};
        let mut base=increment;let mut pos=-max;
        while base>1&&base%10==0{base/=10;pos+=1;}
        let inc=match base{2=>I::MultiplesOf2,5=>I::MultiplesOf5,25=>I::MultiplesOf25,_=>I::MultiplesOf1};
        let sig=self.numberformat_get_u8(o,"maximumSignificantDigits",0) as i16;
        let priority=self.numberformat_get_str(o,"roundingPriority");
        // Rounding can change the magnitude (9.999 -> 10). Recompute the
        // notation exponent using the unrounded input in that case.
        for _ in 0..2 {
            value=original.clone();
            value.multiply_pow10(-exponent);
            let sig_pos=magnitude(&value)-sig+1;
            let use_sig=sig>0&&match priority.as_str(){"morePrecision"=>sig_pos<=-max,"lessPrecision"=>sig_pos>=-max,_=>true};
            if use_sig{
                value.round_with_mode(sig_pos,mode);value.trim_end();
                let min_sig=self.numberformat_get_u8(o,"minimumSignificantDigits",1) as i16;
                let min_pos=(magnitude(&value)-min_sig+1).min(0);value.pad_end(min_pos);
            }else{
                value.round_with_mode_and_increment(pos,mode,inc);value.trim_end();value.pad_end(-min);
            }
            let next=exponent_for(magnitude(&value)+exponent);
            if next==exponent||value.is_zero(){break;}
            exponent=next;
        }
        if self.numberformat_get_str(o,"trailingZeroDisplay")=="stripIfInteger"{value.trim_end_if_integer();}
        value.pad_start(self.numberformat_get_u8(o,"minimumIntegerDigits",1) as i16);
        let sign=self.numberformat_get_str(o,"signDisplay");
        let negative=value.sign()==Sign::Negative;
        let zero=value.is_zero();
        value.set_sign(match sign.as_str(){
            "never"=>Sign::None,"negative" if zero=>Sign::None,"exceptZero" if zero=>Sign::None,
            _ if negative=>Sign::Negative,"always"|"exceptZero"=>Sign::Positive,_=>Sign::None
        });
        let formatter=DecimalFormatter::try_new((&loc).into(),options).map_err(|e|format!("RangeError: Intl.NumberFormat locale: {e}"))?;
        let mut sink=Sink{parts:vec![],kind:"literal".into()};
        if let Some(compact)=compact.as_ref(){
            compact.format_with_exponent(&value,exponent as u8).map_err(|_|"RangeError: compact exponent")?
                .write_to_parts(&mut sink).map_err(|_|"RangeError: number formatting failed")?;
        }else{
            formatter.format(&value).write_to_parts(&mut sink).map_err(|_|"RangeError: number formatting failed")?;
        }
        let mut parts=sink.parts;
        // ICU's compact interpolation does not annotate the affix. Split
        // the non-whitespace affix from the literal boundary, preserving
        // all CLDR text and its position.
        if notation=="compact"&&exponent!=0{
            let mut split=vec![];
            for (k,v) in parts{
                if k=="literal"&&!v.trim_matches(char::is_whitespace).is_empty(){
                    let n=v.len()-v.trim_start_matches(char::is_whitespace).len();
                    let end=v.trim_end_matches(char::is_whitespace).len();
                    if n>0{split.push(("literal".into(),v[..n].into()));}
                    split.push(("compact".into(),v[n..end].into()));
                    if end<v.len(){split.push(("literal".into(),v[end..].into()));}
                }else{split.push((k,v));}
            }
            parts=split;
        }
        if notation=="scientific"||notation=="engineering"{
            parts.push(("exponentSeparator".into(),sym("exponential","E")));
            let mut opt=DecimalFormatterOptions::default();opt.grouping_strategy=Some(GroupingStrategy::Never);
            let expfmt=DecimalFormatter::try_new((&loc).into(),opt).map_err(|_|"RangeError: exponent locale")?;
            let mut es=Sink{parts:vec![],kind:"literal".into()};
            expfmt.format(&Decimal::from(exponent as i32)).write_to_parts(&mut es).map_err(|_|"RangeError: exponent formatting")?;
            parts.extend(es.parts.into_iter().map(|(k,v)|(match k.as_str(){"integer"=>"exponentInteger","minusSign"=>"exponentMinusSign",_=>"literal"}.into(),v)));
        }

        if style=="currency"{
            let currency=self.numberformat_get_str(o,"currency");
            let display=self.numberformat_get_str(o,"currencyDisplay");
            let accounting=self.numberformat_get_str(o,"currencySign")=="accounting";
            if let Some(localized)=currency_parts(&loc,&currency,&display,accounting,&parts){parts=localized;}
            else{
                let i=usize::from(parts.first().is_some_and(|(k,_)|matches!(k.as_str(),"minusSign"|"plusSign")));
                parts.insert(i,("currency".into(),currency));
                parts.insert(i+1,("literal".into()," ".into()));
            }
        }else if style=="percent"{parts=Self::percent_parts(&loc,&ns,parts);}
        else if style=="unit"{
            let unit=self.numberformat_get_str(o,"unit");
            if let Some(localized)=unit_parts(&loc,&value,&unit,&self.numberformat_get_str(o,"unitDisplay"),&parts){parts=localized;}
            else{parts.push(("literal".into()," ".into()));parts.push(("unit".into(),unit));}
        }
        if let Some(map)=crate::runtime::intl::supplemental_digit_map(&loc){
            for(k,v)in &mut parts{
                if matches!(k.as_str(),"integer"|"fraction"|"exponentInteger"){
                    *v=crate::runtime::intl::remap_digits(v,&map);
                }
            }
        }
        Ok(parts)
    }
    fn percent_parts(loc:&icu_locale::Locale,ns:&str,number:Vec<(String,String)>)->Vec<(String,String)>{
        let pattern=crate::runtime::intl::number_pattern(loc,ns,"percentFormats","standard").unwrap_or("#,##0%".into());
        let symbol=crate::runtime::intl::number_pattern(loc,ns,"symbols","percentSign").unwrap_or("%".into());
        let pattern=pattern.split(';').next().unwrap_or(&pattern);
        let first=pattern.find(|c:char|matches!(c,'#'|'0')).unwrap_or(0);
        let end=pattern.rfind(|c:char|matches!(c,'#'|'0')).map(|i|i+1).unwrap_or(first);
        let mut out=vec![];
        for (i,affix) in [&pattern[..first],&pattern[end..]].into_iter().enumerate(){
            if i==1{out.extend(number.iter().cloned());}
            for (j,lit) in affix.split('%').enumerate(){
                if j>0{out.push(("percentSign".into(),symbol.clone()));}
                if !lit.is_empty(){out.push(("literal".into(),lit.into()));}
            }
        }
        out
    }
    fn numberformat_range_parts(&mut self,o:ObjectRef,args:&[Value])->Result<Vec<(String,String,String)>,String>{
        if args.len()<2||args[..2].iter().any(|v|matches!(v,Value::Undefined)){return Err("TypeError: NumberFormat range requires two values".into());}
        let mut values=Vec::with_capacity(2);
        for v in &args[..2]{
            values.push(if self.intl_bigint_digits(v).is_some(){v.clone()}else{self.intl_to_primitive(v.clone(),true)?});
        }
        let mut parts=Vec::with_capacity(2);
        for v in values{
            let p=self.numberformat_primitive_parts(o,v)?;
            if p.iter().any(|(k,_)|k=="nan"){return Err("RangeError: NaN in NumberFormat range".into());}
            parts.push(p);
        }
        let mut right=parts.pop().unwrap();let mut left=parts.pop().unwrap();
        let loc=crate::runtime::intl::parse(&self.numberformat_get_str(o,"formatLocale"))?;
        let ns=self.numberformat_get_str(o,"numberingSystem");
        let lookup=|field:&str,default:&str|crate::runtime::intl::number_pattern(&loc,&ns,"miscPatterns",field).unwrap_or(default.into());
        let shared=|k:String,v:String|(k,v,"shared".into());
        if left==right{
            let approx=lookup("approximately","~{0}");
            let (a,b)=approx.split_once("{0}").unwrap_or(("~",""));
            let mut out=vec![];
            if !a.is_empty(){out.push(shared("approximatelySign".into(),a.into()));}
            out.extend(left.into_iter().map(|(k,v)|shared(k,v)));
            if !b.is_empty(){out.push(shared("approximatelySign".into(),b.into()));}
            return Ok(out);
        }
        let affix=|k:&str|matches!(k,"currency"|"unit"|"percentSign"|"literal"|"plusSign"|"minusSign"|"compact");
        let mut prefix=0usize;
        while prefix<left.len().min(right.len())&&left[prefix]==right[prefix]&&affix(&left[prefix].0){prefix+=1;}
        // Keep repeated leading currency symbols when not accompanied
        // by a common explicit sign; collapse shared unit/sign affixes.
        if !left[..prefix].iter().any(|(k,_)|matches!(k.as_str(),"plusSign"|"minusSign"|"unit")){prefix=0;}
        let mut suffix=0usize;
        while suffix<left.len().min(right.len())-prefix&&left[left.len()-1-suffix]==right[right.len()-1-suffix]&&affix(&left[left.len()-1-suffix].0){suffix+=1;}
        let prefix_rows:Vec<_>=left.drain(..prefix).collect();right.drain(..prefix);
        let suffix_rows=left.split_off(left.len()-suffix);right.truncate(right.len()-suffix);
        let mut range=lookup("range","{0}–{1}");
        // CLDR auto range collapse: space the separator when the
        // uncollapsed right prefix is a currency/unit affix.
        if right.first().is_some_and(|(k,_)|matches!(k.as_str(),"currency"|"unit"))&&range=="{0}–{1}"{range="{0} – {1}".into();}
        let (before,tail)=range.split_once("{0}").unwrap_or(("", "–{1}"));
        let (between,after)=tail.split_once("{1}").unwrap_or(("–",""));
        let mut out=vec![];
        if !before.is_empty(){out.push(shared("literal".into(),before.into()));}
        out.extend(prefix_rows.into_iter().map(|(k,v)|shared(k,v)));
        out.extend(left.into_iter().map(|(k,v)|(k,v,"startRange".into())));
        if !between.is_empty(){out.push(shared("literal".into(),between.into()));}
        out.extend(right.into_iter().map(|(k,v)|(k,v,"endRange".into())));
        out.extend(suffix_rows.into_iter().map(|(k,v)|shared(k,v)));
        if !after.is_empty(){out.push(shared("literal".into(),after.into()));}
        Ok(out)
    }
    fn numberformat_format(&mut self,o:ObjectRef,args:&[Value])->Result<Value,String>{
        Ok(Value::String(self.numberformat_parts(o,args)?.into_iter().map(|(_,v)|v).collect()))
    }
    fn numberformat_resolved(&mut self,o:ObjectRef)->Value{
        let mut fields=Vec::new();
        for key in SLOTS {
            if matches!(*key,"unit"|"unitDisplay")&&self.numberformat_get_str(o,"style")!="unit" {
                continue;
            }
            if matches!(*key,"currency"|"currencyDisplay"|"currencySign")
                &&self.numberformat_get_str(o,"style")!="currency" {continue;}
            if matches!(*key,"minimumSignificantDigits"|"maximumSignificantDigits") {
                if matches!(self.numberformat_slot(o,key),Value::Undefined){continue;}
            }
            if matches!(*key,"minimumFractionDigits"|"maximumFractionDigits"){
                if self.numberformat_get_str(o,"roundingPriority")=="auto"&&!matches!(self.numberformat_slot(o,"minimumSignificantDigits"),Value::Undefined){continue;}
            }
            if *key=="compactDisplay"&&self.numberformat_get_str(o,"notation")!="compact" {continue;}
            let mut val=self.numberformat_slot(o,key);
            if *key=="useGrouping" && val==Value::String("false".into()){
                val=Value::Bool(false);
            }
            fields.push(((*key).into(),val));
        }
        self.intl_make_object(fields)
    }
    pub(super) fn intl_number_method(&mut self,method:&str,receiver:Value,args:&[Value])
        ->Result<Value,String>
    {
        match method {
            "Intl.NumberFormat" => self.intl_number_construct(args),
            "Intl.NumberFormat.supportedLocalesOf"=>self.intl_supported_locale_list(args),
            "Intl.NumberFormat.get format"=>{
                let o=self.numberformat_this(&receiver)?;
                Ok(Value::BuiltinMethod{receiver:Box::new(Value::Object(o)),
                    method:"Intl.NumberFormat.boundFormat".into()})
            },
            "Intl.NumberFormat.boundFormat"=>{
                let o=self.numberformat_this(&receiver)?;
                self.numberformat_format(o,args)
            },
            "Intl.NumberFormat.resolvedOptions"=>{
                let o=self.numberformat_this(&receiver)?;
                Ok(self.numberformat_resolved(o))
            },
            "Intl.NumberFormat.formatToParts"=>{
                let o=self.numberformat_this(&receiver)?;
                let parts=self.numberformat_parts(o,args)?;
                let values=parts.into_iter().map(|(k,v)|self.intl_make_object(vec![("type".into(),Value::String(k.into())),("value".into(),Value::String(v.into()))])).collect();
                Ok(self.make_array_value(values))
            },
            "Intl.NumberFormat.formatRange"|"Intl.NumberFormat.formatRangeToParts"=>{
                let o=self.numberformat_this(&receiver)?;
                let parts=self.numberformat_range_parts(o,args)?;
                if method.ends_with("ToParts"){
                    let values=parts.into_iter().map(|(k,v,r)|self.intl_make_object(vec![("type".into(),Value::String(k.into())),("value".into(),Value::String(v.into())),("source".into(),Value::String(r.into()))])).collect();
                    Ok(self.make_array_value(values))
                }else{Ok(Value::String(parts.into_iter().map(|(_,v,_)|v).collect()))}
            },
            _=>Err(format!("TypeError: unknown NumberFormat method: {method}")),
        }
    }
}
