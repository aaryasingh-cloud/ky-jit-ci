//! ECMA-402 DurationFormat backed by ICU4X duration and unit data.
use crate::vm::interpreter::Interpreter;
use crate::runtime::value::{ObjectRef,Value};
use crate::vm::intl_support::symbol_key;
use crate::runtime::symbol::well_known_symbol;
use crate::ir::types::ElemKind;
use fixed_decimal::{Decimal,Sign};
use std::fmt::Write as _;
use writeable::{Writeable,PartsWrite,Part};
const UNITS:[&str;10]=["years","months","weeks","days","hours","minutes","seconds","milliseconds","microseconds","nanoseconds"];
const SINGULAR:[&str;10]=["year","month","week","day","hour","minute","second","millisecond","microsecond","nanosecond"];
type Row=(String,String,Option<String>);
struct ExactDuration { values:[u128;10], negative:bool }
struct Parts { rows:Vec<Row>,kind:String,unit:Option<String> }
impl std::fmt::Write for Parts{
    fn write_str(&mut self,s:&str)->std::fmt::Result{
        if s.is_empty(){return Ok(());}
        if let Some((k,v,u))=self.rows.last_mut(){if *k==self.kind&&*u==self.unit{v.push_str(s);return Ok(());}}
        self.rows.push((self.kind.clone(),s.into(),self.unit.clone()));Ok(())
    }
}
impl PartsWrite for Parts{
    type SubPartsWrite=Self;
    fn with_part(&mut self,p:Part,mut f:impl FnMut(&mut Self)->std::fmt::Result)->std::fmt::Result{
        let (kind,unit)=(self.kind.clone(),self.unit.clone());
        match p.category{
            "duration-field"=>self.unit=Some(p.value.into()),
            "duration-kind"|"decimal"=>self.kind=p.value.into(),
            "duration-separator"|"list" if p.value=="literal"=>{self.kind="literal".into();self.unit=None;},
            _=>{}
        }
        let r=f(self);self.kind=kind;self.unit=unit;r
    }
}
struct Group(Vec<Row>);
impl Writeable for Group {
    fn write_to_parts<S:PartsWrite+?Sized>(&self,sink:&mut S)->std::fmt::Result{
        for (kind,text,unit) in &self.0{
            let kind=match kind.as_str(){
                "integer"=>"integer","group"=>"group","fraction"=>"fraction",
                "decimal"=>"decimal","minusSign"=>"minusSign","plusSign"=>"plusSign","unit"=>"unit",_=>"literal"
            };
            let part=Part{category:"duration-kind",value:kind};
            if let Some(unit)=unit.as_deref().and_then(|u|SINGULAR.iter().copied().find(|v|*v==u)){
                sink.with_part(Part{category:"duration-field",value:unit},|s|s.with_part(part,|t|t.write_str(text)))?;
            }else{
                sink.with_part(Part{category:"duration-separator",value:"literal"},|s|s.write_str(text))?;
            }
        }
        Ok(())
    }
}
impl Interpreter{
    pub(super) fn intl_duration_proto(&mut self)->ObjectRef{
        if let Some(p)=self.builtin_protos.get("Intl.DurationFormat"){return *p;}
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap());
        let names=["constructor","format","formatToParts","resolvedOptions"];
        let mut keys:Vec<_>=names.iter().map(|s|s.to_string()).collect();keys.push(tag.clone());
        let shape=self.heap.create_shape("Intl.DurationFormatPrototype".into(),keys,vec![],0,ElemKind::PackedObject);
        let p=self.heap.allocate(shape,5);
        for (i,n) in names.iter().enumerate(){
            self.heap.get_mut(p).fields[i]=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:if i==0{"Intl.DurationFormat".into()}else{format!("Intl.DurationFormat.{n}")}};
            self.property_attrs.insert((p.0,n.to_string()),(true,false,true));
        }
        self.heap.get_mut(p).fields[4]=Value::String("Intl.DurationFormat".into());
        self.property_attrs.insert((p.0,tag),(false,false,true));
        let parent=self.object_prototype();crate::vm::helpers::set_proto_link(self.heap.get_mut(p),Some(parent));
        self.builtin_protos.insert("Intl.DurationFormat".into(),p);p
    }
    pub(super) fn intl_duration_construct(&mut self,args:&[Value])->Result<Value,String>{
        let locale=self.numberformat_locales(args.first().unwrap_or(&Value::Undefined))?;
        let opts=args.get(1).cloned().unwrap_or(Value::Undefined);
        if matches!(opts,Value::Null){return Err("TypeError: null duration options".into());}
        self.numberformat_string(&opts,"localeMatcher",&["lookup","best fit"],"best fit")?;
        let ns=match self.numberformat_option(&opts,"numberingSystem")?{
            Some(v)=>{let s=self.intl_to_string(&v)?;
                if !s.split('-').all(|s|(3..=8).contains(&s.len())&&s.bytes().all(|b|b.is_ascii_alphanumeric())){return Err("RangeError: invalid numberingSystem".into());}
                Some(s)
            },None=>None
        };
        let (locale,ns,format_locale)=crate::runtime::intl::resolve_numbering_system(&locale,ns.as_deref())?;
        let style=self.numberformat_string(&opts,"style",&["long","short","narrow","digital"],"short")?;
        let mut fields=vec![("locale".into(),Value::String(locale.into())),("numberingSystem".into(),Value::String(ns.into())),("style".into(),Value::String(style.clone().into())),("formatLocale".into(),Value::String(format_locale.into()))];
        let mut prev=String::new();
        for (i,u) in UNITS.iter().enumerate(){
            let allowed:&[&str]=if i<4{&["long","short","narrow"]}else if i<7{&["long","short","narrow","numeric","2-digit"]}else{&["long","short","narrow","numeric"]};
            let raw=self.numberformat_string(&opts,u,allowed,"")?;
            let numeric=matches!(prev.as_str(),"numeric"|"2-digit");
            let mut chosen=if raw.is_empty(){
                if style=="digital"{if i<4{"short".into()}else if i==4{"numeric".into()}else if i<7{"2-digit".into()}else{"numeric".into()}}
                else if numeric{"numeric".into()}else{style.clone()}
            }else{raw.clone()};
            let display_default=if i>=7&&chosen=="numeric"{"auto"}else if !raw.is_empty()||style=="digital"&&(4..7).contains(&i)||numeric&&(5..7).contains(&i){"always"}else{"auto"};
            let display=self.numberformat_string(&opts,&format!("{u}Display"),&["auto","always"],display_default)?;
            if i>=7&&chosen=="numeric"&&display=="always"{return Err("RangeError: fractional unit cannot always display".into());}
            if numeric&&!matches!(chosen.as_str(),"numeric"|"2-digit"){return Err("RangeError: incompatible duration unit style".into());}
            if numeric&&(5..7).contains(&i){chosen="2-digit".into();}
            prev=chosen.clone();fields.push((u.to_string(),Value::String(chosen.into())));fields.push((format!("{u}Display"),Value::String(display.into())));
        }
        if let Some(v)=self.numberformat_option(&opts,"fractionalDigits")?{
            let n=self.intl_to_number(&v)?;if !n.is_finite()||!(0.0..=9.0).contains(&n){return Err("RangeError: invalid fractionalDigits".into());}
            fields.push(("fractionalDigits".into(),Value::Number(n.trunc())));
        }
        let shape=self.heap.create_shape("Intl.DurationFormat".into(),fields.iter().map(|(k,_)|format!("«df»{k}")).collect(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,fields.len());self.heap.get_mut(o).fields=fields.into_iter().map(|(_,v)|v).collect();
        let p=self.intl_duration_proto();crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));Ok(Value::Object(o))
    }
    fn duration_slot(&self,o:ObjectRef,k:&str)->Value{
        let obj=self.heap.get(o);self.heap.get_shape(obj.shape_id).and_then(|s|s.field_names.iter().position(|n|n==&format!("«df»{k}"))).and_then(|i|obj.fields.get(i)).cloned().unwrap_or(Value::Undefined)
    }
    fn duration_str(&self,o:ObjectRef,k:&str)->String{if let Value::String(s)=self.duration_slot(o,k){s.to_string()}else{String::new()}}
    fn duration_record(&mut self,v:Value)->Result<ExactDuration,String>{
        use crate::runtime::temporal::NativeTemporal;
        let native=match &v{
            Value::String(text)=>Some(NativeTemporal::parse_external("Duration",text)?),
            Value::Object(o)=>self.temporal_epoch_slots.get(&o.0).filter(|n|n.constructor_name()=="Duration").cloned(),
            _=>None,
        };
        if native.is_none()&&!self.intl_is_object(&v){return Err("TypeError: duration must be an object or string".into());}
        let mut nums=[0u128;10];let mut sign=0i8;let mut any=false;
        // GetTemporalDurationFields uses alphabetical property order for bags,
        // while native Temporal.Duration reads its internal slots.
        for i in [3,4,8,7,5,1,9,6,2,0]{
            let n=if let Some(n)=&native{n.numeric_property(UNITS[i]).unwrap_or(0)}else{
                let x=self.intl_get_prop(v.clone(),Value::String(UNITS[i].into()))?;
                if matches!(x,Value::Undefined){continue;}
                let n=self.intl_to_number(&x)?;
                if !n.is_finite()||n.fract()!=0.0||n.abs()>1.0e25{return Err("RangeError: invalid duration field".into());}
                n as i128
            };
            any=true;
            if n!=0{let s=if n<0{-1}else{1};if sign!=0&&sign!=s{return Err("RangeError: mixed duration signs".into());}sign=s;}
            nums[i]=n.unsigned_abs();
        }
        if !any{return Err("TypeError: duration has no fields".into());}
        if nums[..3].iter().any(|n|*n>=4294967296){return Err("RangeError: duration field out of range".into());}
        let nanos=nums[3..].iter().zip([86_400_000_000_000u128,3_600_000_000_000,60_000_000_000,1_000_000_000,1_000_000,1_000,1])
            .try_fold(0u128,|sum,(&n,m)|sum.checked_add(n.checked_mul(m)?))
            .ok_or("RangeError: duration too large")?;
        if nanos>=(1u128<<53)*1_000_000_000{return Err("RangeError: duration too large".into());}
        Ok(ExactDuration{negative:sign<0,values:nums})
    }
    fn duration_parts(&self,o:ObjectRef,d:&ExactDuration)->Result<Vec<Row>,String>{
        use icu_decimal::{DecimalFormatter,options::{DecimalFormatterOptions,GroupingStrategy}};
        use icu_list::{ListFormatter,options::{ListFormatterOptions,ListLength}};
        use icu_experimental::{provider::Baked,duration::provider::UnitsDurationDigitalV1};
        use icu_provider::prelude::*;
        let loc=crate::runtime::intl::parse(&self.duration_str(o,"formatLocale"))?;
        let styles:Vec<_>=UNITS.iter().map(|u|self.duration_str(o,u)).collect();
        let always:Vec<_>=UNITS.iter().map(|u|self.duration_str(o,&format!("{u}Display"))=="always").collect();
        let frac=match self.duration_slot(o,"fractionalDigits"){Value::Number(n)=>Some(n as i16),_=>None};
        let numeric=|i:usize|matches!(styles[i].as_str(),"numeric"|"2-digit");
        // All decimal quantities are represented exactly as unsigned integer
        // multiples of 10^-3, 10^-6, or 10^-9. No f64 addition or modulo loss.
        let combined=|i:usize|->Result<(Decimal,bool,usize),String>{
            let mut end=i;
            if i>=6{while end+1<10&&styles[end+1]=="numeric"{end+=1;}}
            let mut n=d.values[i];
            for j in i+1..=end{
                n=n.checked_mul(1000).and_then(|x|x.checked_add(d.values[j])).ok_or("RangeError: duration too large")?;
            }
            let mut v=Decimal::from(n);
            if end>i{
                v.multiply_pow10(-3*((end-i)as i16));
                if let Some(f)=frac{v.trunc(-f);v.pad_end(-f);}else{v.trim_end();}
            }
            Ok((v,n!=0,end))
        };
        let mut sign=d.negative;
        let mut groups:Vec<Group>=vec![];
        let mut i=0usize;
        let mut opts=DecimalFormatterOptions::default();
        opts.grouping_strategy=Some(GroupingStrategy::Auto);
        let regular=DecimalFormatter::try_new((&loc).into(),opts).map_err(|e|format!("RangeError: duration decimal locale: {e}"))?;
        let mut opts=DecimalFormatterOptions::default();
        opts.grouping_strategy=Some(GroupingStrategy::Never);
        let digital=DecimalFormatter::try_new((&loc).into(),opts).map_err(|e|format!("RangeError: duration digital locale: {e}"))?;
        let format_num=|fmt:&DecimalFormatter,v:&Decimal,unit:&str|->Result<Vec<Row>,String>{
            let mut sink=Parts{rows:vec![],kind:"literal".into(),unit:Some(unit.into())};
            fmt.format(v).write_to_parts(&mut sink).map_err(|_|"RangeError: duration formatting failed")?;
            Ok(sink.rows)
        };
        while i<10{
            if (4..=6).contains(&i)&&numeric(i){
                let (mut seconds,nonzero,_)=combined(6)?;
                if let Some(f)=frac{seconds.trunc(-f);seconds.pad_end(-f);}else{seconds.trim_end();}
                let show_h=i==4&&(d.values[4]!=0||always[4]);
                let show_s=nonzero||always[6];
                let show_m=i<=5&&(d.values[5]!=0||always[5]||(show_h&&show_s));
                let data=DataProvider::<UnitsDurationDigitalV1>::load(&Baked,DataRequest{
                    id:DataIdentifierBorrowed::for_locale(&DataLocale::from(&loc)),..Default::default()
                }).map_err(|e|format!("RangeError: duration time pattern: {e}"))?;
                let sep=data.payload.get().separator.as_ref();
                let mut rows=vec![];
                for (j,show,mut v) in [(4,show_h,Decimal::from(d.values[4])),(5,show_m,Decimal::from(d.values[5])),(6,show_s,seconds)]{
                    if !show{continue;}
                    if !rows.is_empty(){rows.push(("literal".into(),sep.into(),None));}
                    if styles[j]=="2-digit"{v.pad_start(2);}
                    if sign{v.set_sign(Sign::Negative);sign=false;}
                    rows.extend(format_num(&digital,&v,SINGULAR[j])?);
                }
                if !rows.is_empty(){groups.push(Group(rows));}
                break;
            }
            let (mut v,nonzero,end)=combined(i)?;
            if nonzero||always[i]{
                if sign{v.set_sign(Sign::Negative);sign=false;}
                let rows=format_num(&regular,&v,SINGULAR[i])?;
                let number:Vec<_>=rows.into_iter().map(|(k,v,_)|(k,v)).collect();
                let parts=crate::vm::intl_number::unit_parts(&loc,&v,SINGULAR[i],&styles[i],&number)
                    .ok_or("RangeError: unavailable duration unit data")?;
                groups.push(Group(parts.into_iter().map(|(k,v)|(k,v,Some(SINGULAR[i].into()))).collect()));
            }
            i=end+1;
        }
        if groups.is_empty(){return Ok(vec![]);}
        let length=match self.duration_str(o,"style").as_str(){"long"=>ListLength::Wide,"narrow"=>ListLength::Narrow,_=>ListLength::Short};
        let list=ListFormatter::try_new_unit((&loc).into(),ListFormatterOptions::default().with_length(length))
            .map_err(|e|format!("RangeError: duration list data: {e}"))?;
        let mut sink=Parts{rows:vec![],kind:"literal".into(),unit:None};
        list.format(groups.iter()).write_to_parts(&mut sink).map_err(|_|"RangeError: duration list formatting failed")?;
        Ok(sink.rows)
    }

    pub(super) fn intl_duration_method(&mut self,method:&str,recv:Value,args:&[Value])->Result<Value,String>{
        if method=="Intl.DurationFormat"{return Err("TypeError: Intl.DurationFormat requires new".into());}
        if method=="Intl.DurationFormat.supportedLocalesOf"{return self.intl_supported_locale_list(args);}
        let Value::Object(o)=recv else{return Err("TypeError: invalid DurationFormat receiver".into());};
        if self.intl_shape_name(o).as_deref()!=Some("Intl.DurationFormat"){return Err("TypeError: invalid DurationFormat receiver".into());}
        if method.ends_with(".resolvedOptions"){
            let obj=self.heap.get(o);let shape=self.heap.get_shape(obj.shape_id).unwrap();
            let fields=shape.field_names.iter().zip(&obj.fields).filter_map(|(k,v)|k.strip_prefix("«df»").filter(|k|*k!="formatLocale").map(|k|(k.into(),v.clone()))).collect();
            return Ok(self.intl_make_object(fields));
        }
        let d=self.duration_record(args.first().cloned().unwrap_or(Value::Undefined))?;
        let normalized=self.duration_parts(o,&d)?;
        if method.ends_with(".format"){return Ok(Value::String(normalized.iter().map(|(_,v,_)|v.as_str()).collect()));}
        if method.ends_with(".formatToParts"){
            let rows=normalized.into_iter().map(|(k,v,u)|{
                let mut fields=vec![("type".into(),Value::String(k.into())),("value".into(),Value::String(v.into()))];
                if let Some(u)=u{fields.push(("unit".into(),Value::String(u.into())));}
                self.intl_make_object(fields)
            }).collect();
            return Ok(self.make_array_value(rows));
        }
        Err("TypeError: invalid DurationFormat method".into())
    }
}
