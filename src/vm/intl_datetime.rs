//! ECMA-402 date formatting backed by ICU4X CLDR data and temporal_rs tzdb.
use crate::vm::interpreter::Interpreter;
use crate::runtime::value::{ObjectRef,Value};
use crate::vm::intl_support::symbol_key;
use crate::runtime::symbol::well_known_symbol;
use crate::ir::types::ElemKind;
use crate::runtime::temporal::NativeTemporal;
use icu_datetime::{DateTimeFormatter,fieldbag::DateTimeFieldBag,fieldsets::enums::CompositeFieldSet,range::DateRangeFormatter};
use icu_time::{Time,TimeZone as IcuZone,ZonedDateTime as IcuDateTime,zone::{UtcOffset,ZoneNameTimestamp,models::AtTime,TimeZoneInfo,iana::IanaParserExtendedBorrowed}};
use icu_calendar::{Date,Iso,AnyCalendarKind};
use writeable::{Writeable,PartsWrite,Part};
// Prepared date formatting and calendar semantics now share the canonical runtime.
use crate::runtime::intl_datetime::*;
fn plain_input(ns:i128)->Result<IcuDateTime<Iso,TimeZoneInfo<AtTime>>,String>{
    let (y,m,d,_,h,min,sec,_)=crate::runtime::date::date_fields(ns.div_euclid(1_000_000) as f64);
    let date=iso_date(y,m,d);
    let time=Time::try_new(h as u8,min as u8,sec as u8,ns.rem_euclid(1_000_000_000) as u32).map_err(|e|format!("RangeError: {e}"))?;
    let zone=IcuZone::from_iana_id("UTC").with_offset(UtcOffset::try_from_seconds(0).ok()).with_zone_name_timestamp(ZoneNameTimestamp::from_epoch_seconds(ns.div_euclid(1_000_000_000) as i64));
    Ok(IcuDateTime{date,time,zone})
}
/// ECMAScript keeps the requested weekday *width* even when ICU4X's
/// semantic field-set best-fit matcher promotes another field (such as a
/// long month name) to a wide CLDR date pattern. Reformat only that weekday
/// field with ICU4X's true, locale-specific weekday naming data; preserve
/// every other part, literal, calendar and timezone choice.
fn intl_restore_weekday_width(
    locale:&icu_locale::Locale,
    bag:&DateTimeFieldBag,
    instant:&IcuDateTime<Iso,TimeZoneInfo<AtTime>>,
    rows:&mut Vec<(String,String,String)>,
){
    use icu_datetime::fieldbag::field::Weekday;
    use icu_datetime::pattern::{
        DateTimePattern,FixedCalendarDateTimeNames,WeekdayNameLength
    };
    use icu_calendar::Gregorian;
    use writeable::TryWriteable;
    let (width,pattern)=match bag.weekday{
        Some(Weekday::Short)=>(WeekdayNameLength::Abbreviated,"E"),
        Some(Weekday::Narrow)=>(WeekdayNameLength::Narrow,"EEEEE"),
        _=>return,
    };
    if !rows.iter().any(|(kind,_,_)|kind=="weekday"){return;}
    let Ok(mut names)=
        FixedCalendarDateTimeNames::<Gregorian,CompositeFieldSet>::try_new(locale.into())
    else{return;};
    if names.include_weekday_names(width).is_err(){return;}
    let Ok(pattern)=pattern.parse::<DateTimePattern>() else{return;};
    let value=icu_time::ZonedDateTime{
        date:instant.date.to_calendar(Gregorian),
        time:instant.time,
        zone:instant.zone,
    };
    let formatter=names.with_pattern_unchecked(&pattern);
    let formatted=formatter.format(&value);
    let Ok(name)=formatted.try_write_to_string() else{return;};
    for (kind,text,_) in rows{
        if kind=="weekday"{*text=name.to_string();}
    }
}

impl Interpreter{
    pub(super) fn intl_datetime_proto(&mut self)->ObjectRef{
        if let Some(p)=self.builtin_protos.get("Intl.DateTimeFormat"){return *p;}
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap());
        let names=["constructor","«get»format","formatToParts","formatRange","formatRangeToParts","resolvedOptions"];
        let mut keys:Vec<_>=names.iter().map(|s|s.to_string()).collect();keys.push(tag.clone());
        let shape=self.heap.create_shape("Intl.DateTimeFormatPrototype".into(),keys,vec![],0,ElemKind::PackedObject);
        let p=self.heap.allocate(shape,names.len()+1);
        for (i,n) in names.iter().enumerate(){
            let method=match *n{"constructor"=>"Intl.DateTimeFormat".into(),"«get»format"=>"Intl.DateTimeFormat.get format".into(),_=>format!("Intl.DateTimeFormat.{n}")};
            self.heap.get_mut(p).fields[i]=Value::BuiltinMethod{receiver:Box::new(Value::Null),method};
            self.property_attrs.insert((p.0,n.trim_start_matches("«get»").into()),(i!=1,false,true));
        }
        self.heap.get_mut(p).fields[names.len()]=Value::String("Intl.DateTimeFormat".into());
        self.property_attrs.insert((p.0,tag),(false,false,true));
        let parent=self.object_prototype();crate::vm::helpers::set_proto_link(self.heap.get_mut(p),Some(parent));
        self.builtin_protos.insert("Intl.DateTimeFormat".into(),p);p
    }
    fn datetime_slot(&self,o:ObjectRef,k:&str)->Value{
        let obj=self.heap.get(o);self.heap.get_shape(obj.shape_id).and_then(|s|s.field_names.iter().position(|n|n==&format!("«dtf»{k}"))).and_then(|i|obj.fields.get(i)).cloned().unwrap_or(Value::Undefined)
    }
    fn datetime_str(&self,o:ObjectRef,k:&str)->String{match self.datetime_slot(o,k){Value::String(s)=>s.to_string(),_=>String::new()}}
    pub(super) fn intl_datetime_construct(&mut self,args:&[Value])->Result<Value,String>{
        self.intl_datetime_construct_defaults(args,"date","any")
    }
    pub(super) fn date_locale_format(&mut self,t:f64,args:&[Value],mode:&str)->Result<Value,String>{
        if !t.is_finite(){return Ok(Value::String("Invalid Date".into()));}
        let required=if mode=="all"{"any"}else{mode};
        let formatter=self.intl_datetime_construct_defaults(args,mode,required)?;
        self.intl_datetime_method("Intl.DateTimeFormat.boundFormat",formatter,&[Value::Number(t)])
    }
    fn intl_datetime_construct_defaults(&mut self,args:&[Value],defaults:&str,required:&str)->Result<Value,String>{
        let locale=self.numberformat_locales(args.first().unwrap_or(&Value::Undefined))?;
        let opts=args.get(1).cloned().unwrap_or(Value::Undefined);
        if matches!(opts,Value::Null){return Err("TypeError: null DateTimeFormat options".into());}
        self.numberformat_string(&opts,"localeMatcher",&["lookup","best fit"],"best fit")?;
        let mut unicode_type=|key:&str|->Result<String,String>{
            match self.numberformat_option(&opts,key)?{
                None=>Ok(String::new()),
                Some(v)=>{
                    let s=self.intl_to_string(&v)?;
                    if !s.split('-').all(|s|(3..=8).contains(&s.len())&&s.bytes().all(|b|b.is_ascii_alphanumeric())){
                        return Err("RangeError: invalid Unicode locale option".into());
                    }
                    Ok(s.to_ascii_lowercase())
                }
            }
        };
        let ca=unicode_type("calendar")?;
        let nu=unicode_type("numberingSystem")?;
        let hour12=self.numberformat_option(&opts,"hour12")?.map(|v|self.intl_truthy(v));
        let hc=self.numberformat_string(&opts,"hourCycle",&["h11","h12","h23","h24"],"")?;
        let tz_opt=self.numberformat_option(&opts,"timeZone")?;
        let tz_explicit=tz_opt.is_some();
        let tz=match tz_opt{Some(v)=>timezone(&self.intl_to_string(&v)?)?,None=>"UTC".into()};
        let mut fields:Vec<(String,Value)>=vec![];let mut skeleton=String::new();let mut hour=false;
        for (k,allowed,patterns) in FIELDS{
            if k=="timeZoneName"{
                if let Some(v)=self.numberformat_option(&opts,"fractionalSecondDigits")?{
                    let n=self.intl_to_number(&v)?;if !n.is_finite()||!(1.0..=3.0).contains(&n){return Err("RangeError: invalid fractionalSecondDigits".into());}
                    fields.push(("fractionalSecondDigits".into(),Value::Number(n.trunc())));skeleton.push_str(&"S".repeat(n as usize));
                }
            }
            let v=self.numberformat_string(&opts,k,allowed,"")?;
            if !v.is_empty(){
                if k=="hour"{hour=true;}
                skeleton.push_str(patterns[allowed.iter().position(|s|s==&v).unwrap()]);
                fields.push((k.into(),Value::String(v.into())));
            }
        }
        self.numberformat_string(&opts,"formatMatcher",&["basic","best fit"],"best fit")?;
        let ds=self.numberformat_string(&opts,"dateStyle",&["full","long","medium","short"],"")?;
        let ts=self.numberformat_string(&opts,"timeStyle",&["full","long","medium","short"],"")?;
        if (!ds.is_empty()||!ts.is_empty())&&!fields.is_empty(){return Err("TypeError: dateStyle/timeStyle conflict with component options".into());}
        if (required=="date"&&!ts.is_empty())||(required=="time"&&!ds.is_empty()){
            return Err("TypeError: incompatible Date locale style".into());
        }
        if !ds.is_empty(){
            skeleton.push_str(match ds.as_str(){"full"=>"yMMMMdEEEE","long"=>"yMMMMd","medium"=>"yMMMd",_=>"yyMd"});
            fields.push(("dateStyle".into(),Value::String(ds.into())));
        }
        if !ts.is_empty(){
            skeleton.push_str(match ts.as_str(){"full"=>"jmmsszzzz","long"=>"jmmssz","medium"=>"jmmss",_=>"jmm"});
            hour=true;fields.push(("timeStyle".into(),Value::String(ts.into())));
        }
        let date_fields=fields.iter().any(|(k,_)|matches!(k.as_str(),"weekday"|"year"|"month"|"day"));
        let time_fields=fields.iter().any(|(k,_)|matches!(k.as_str(),"dayPeriod"|"hour"|"minute"|"second"|"fractionalSecondDigits"));
        let styles=fields.iter().any(|(k,_)|matches!(k.as_str(),"dateStyle"|"timeStyle"));
        let need_defaults=!styles && match required{"date"=>!date_fields,"time"=>!time_fields,_=>!date_fields&&!time_fields};
        if need_defaults{
            if matches!(defaults,"date"|"all"){
                skeleton.push_str("yMd");
                for k in ["year","month","day"]{fields.push((k.into(),Value::String("numeric".into())));}
            }
            if matches!(defaults,"time"|"all"){
                skeleton.push_str("jms");hour=true;
                for k in ["hour","minute","second"]{fields.push((k.into(),Value::String("numeric".into())));}
            }
        }
        let loc=crate::runtime::intl::parse(&locale)?;
        let base=loc.id.to_string();
        let ext_ca=crate::runtime::intl::extension(&locale,"ca")?;
        let ext_nu=crate::runtime::intl::extension(&locale,"nu")?;
        let ext_hc=crate::runtime::intl::extension(&locale,"hc")?;
        let lang=loc.id.language.to_string();
        let default_hc=if lang=="ja"{"h11".into()}else{crate::runtime::intl::locale_hour_cycles(&base)?.into_iter().next().unwrap_or("h23".into())};
        let ext_hc=ext_hc.filter(|v|matches!(v.as_str(),"h11"|"h12"|"h23"|"h24"));
        let hc=if let Some(v)=hour12{
            if v{if default_hc=="h11"{"h11".into()}else{"h12".into()}}
            else{if default_hc=="h24"{"h24".into()}else{"h23".into()}}
        }else if !hc.is_empty(){hc}else{ext_hc.clone().unwrap_or(default_hc)};
        let mut prefs=vec![("hc".into(),hc.clone())];
        // Resolve a supported explicit option over a supported extension;
        // unsupported explicit values must not erase valid extensions.
        let supported=|v:&str|matches!(v,"buddhist"|"chinese"|"coptic"|"dangi"|"ethioaa"|"ethiopic"|"gregory"|"hebrew"|"indian"|"islamic-civil"|"islamic-tbla"|"islamic-umalqura"|"iso8601"|"japanese"|"persian"|"roc");
        // Canonicalize an explicit Unicode calendar type before testing support.
        // This uses the same alias table as the locale's -u-ca- extension.
        let ca=if ca.is_empty(){ca}else{crate::runtime::intl::extension(&format!("und-u-ca-{ca}"),"ca")?.unwrap_or(ca)};
        let ca=if supported(&ca){ca}else{ext_ca.clone().filter(|v|supported(v)).unwrap_or_default()};
        let (_,nu,_)=crate::runtime::intl::resolve_numbering_system(&locale,if nu.is_empty(){None}else{Some(nu.as_str())})?;
        if !ca.is_empty(){prefs.push(("ca".into(),ca.clone()));}
        if !nu.is_empty(){prefs.push(("nu".into(),nu.clone()));}
        let format_locale=crate::runtime::intl::with_unicode_options(&base,&prefs)?;
        let format_loc=crate::runtime::intl::parse(&format_locale)?;
        let bag=DateTimeFieldBag::from_skeleton(&skeleton);
        let formatter=DateTimeFormatter::try_new((&format_loc).into(),bag.to_composite_field_set()).map_err(|e|format!("RangeError: date format data: {e}"))?;
        let calendar=if ca=="iso8601" && formatter.calendar().kind()==AnyCalendarKind::Gregorian{"iso8601".to_owned()}else{calendar_name(formatter.calendar().kind()).to_owned()};
        let nu=crate::runtime::intl::decimal_numbering_system(&format_locale)?;
        let mut retain=vec![];
        if ext_ca.as_ref()==Some(&calendar){retain.push(("ca".into(),calendar.clone()));}
        if ext_nu.as_ref()==Some(&nu){retain.push(("nu".into(),nu.clone()));}
        if hour12.is_none()&&ext_hc.as_ref()==Some(&hc){retain.push(("hc".into(),hc.clone()));}
        let resolved=crate::runtime::intl::with_unicode_options(&base,&retain)?;
        let mut slots:Vec<(String,Value)>=vec![("locale".into(),Value::String(resolved.into())),("calendar".into(),Value::String(calendar.into())),("numberingSystem".into(),Value::String(nu.into())),("timeZone".into(),Value::String(tz.into()))];
        if hour{slots.push(("hourCycle".into(),Value::String(hc.clone().into())));slots.push(("hour12".into(),Value::Bool(matches!(hc.as_str(),"h11"|"h12"))));}
        slots.extend(fields);
        slots.push(("«defaulted»".into(),Value::Bool(need_defaults)));
        slots.push(("«tzExplicit»".into(),Value::Bool(tz_explicit)));
        slots.push(("«skeleton»".into(),Value::String(skeleton.into())));slots.push(("«formatLocale»".into(),Value::String(format_locale.into())));
        let shape=self.heap.create_shape("Intl.DateTimeFormat".into(),slots.iter().map(|(k,_)|format!("«dtf»{k}")).collect(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,slots.len());self.heap.get_mut(o).fields=slots.into_iter().map(|(_,v)|v).collect();
        let p=self.intl_datetime_proto();crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));Ok(Value::Object(o))
    }
    fn datetime_native(&self,v:&Value)->Option<NativeTemporal>{
        if let Value::Object(o)=v{self.temporal_epoch_slots.get(&o.0).cloned()}else{None}
    }
    fn datetime_temporal_input(&self,o:ObjectRef,native:&NativeTemporal,zoned:bool)->Result<(IcuDateTime<Iso,TimeZoneInfo<AtTime>>,i128),String>{
        use NativeTemporal::*;
        let calendar=self.datetime_str(o,"calendar");
        if let Some(cal)=native.text_property("calendarId"){
            if cal!=calendar && (cal!="iso8601"||matches!(native,PlainYearMonth(_)|PlainMonthDay(_))){
                return Err("RangeError: Temporal calendar does not match formatter".into());
            }
        }
        let (ns,plain,tz)=match native{
            PlainDate(d)=>(d.epoch_ns_for_utc().0,true,String::new()),
            PlainDateTime(d)=>(d.epoch_ns_for_utc().0,true,String::new()),
            PlainTime(d)=>(d.epoch_ns_for_utc().0,true,String::new()),
            PlainYearMonth(d)=>(d.epoch_ns_for_utc().0,true,String::new()),
            PlainMonthDay(d)=>(d.epoch_ns_for_utc().0,true,String::new()),
            Instant(i)=>(i.as_i128(),false,self.datetime_str(o,"timeZone")),
            ZonedDateTime(z) if zoned=>(z.epoch_nanoseconds().0,false,z.time_zone().identifier().map_err(|e|format!("RangeError: {e}"))?),
            _=>return Err("TypeError: unsupported Temporal value for DateTimeFormat".into()),
        };
        let date=if plain{plain_input(ns)?}else{input_ns(ns,&tz)?};
        Ok((date,ns))
    }
    fn datetime_temporal_skeleton(&self,o:ObjectRef,kind:&str)->Result<String,String>{
        let date=matches!(kind,"PlainDate"|"PlainDateTime"|"PlainYearMonth"|"PlainMonthDay"|"Instant"|"ZonedDateTime");
        let time=matches!(kind,"PlainTime"|"PlainDateTime"|"Instant"|"ZonedDateTime");
        let zone=matches!(kind,"Instant"|"ZonedDateTime");
        let allowed=|k:&str|match k{
            "weekday"=>date&&!matches!(kind,"PlainYearMonth"|"PlainMonthDay"),
            "year"|"era"=>date&&kind!="PlainMonthDay",
            "month"=>date,
            "day"=>date&&kind!="PlainYearMonth",
            "timeZoneName"=>zone,
            _=>time,
        };
        let defaulted=self.datetime_slot(o,"«defaulted»")==Value::Bool(true);
        let ds=self.datetime_str(o,"dateStyle");let ts=self.datetime_str(o,"timeStyle");
        let mut skeleton=String::new();
        if defaulted{
            if date{
                if allowed("year"){skeleton.push('y');}
                if allowed("era"){let era=self.datetime_str(o,"era");if let Some(i)=["narrow","short","long"].iter().position(|v|*v==era){skeleton.push_str(["GGGGG","GGG","GGGG"][i]);}}
                skeleton.push('M');
                if allowed("day"){skeleton.push('d');}
            }
            if time{skeleton.push_str("jms");}
            if zone{
                let zone_name=self.datetime_str(o,"timeZoneName");
                if let Some(i)=["short","long","shortOffset","longOffset","shortGeneric","longGeneric"].iter().position(|v|*v==zone_name){
                    skeleton.push_str(["z","zzzz","O","OOOO","v","vvvv"][i]);
                }else if kind=="ZonedDateTime"{skeleton.push('z');}
            }
        }else if !ds.is_empty()||!ts.is_empty(){
            if date&&!ds.is_empty(){
                if allowed("year"){skeleton.push_str(if ds=="short"{"yy"}else{"y"});}
                skeleton.push_str(match ds.as_str(){"full"|"long"=>"MMMM","medium"=>"MMM",_=>"M"});
                if allowed("day"){skeleton.push('d');}
                if ds=="full"&&allowed("weekday"){skeleton.push_str("EEEE");}
            }
            if time&&!ts.is_empty(){
                skeleton.push_str(match ts.as_str(){"short"=>"jmm",_=>"jmmss"});
                if zone{if ts=="full"{skeleton.push_str("zzzz");}else if ts=="long"{skeleton.push('z');}}
            }
        }else{
            for (k,values,patterns) in FIELDS{
                if !allowed(k){continue;}
                let v=self.datetime_str(o,k);
                if let Some(i)=values.iter().position(|s|s==&v){skeleton.push_str(patterns[i]);}
            }
            if time{if let Value::Number(n)=self.datetime_slot(o,"fractionalSecondDigits"){skeleton.push_str(&"S".repeat(n as usize));}}
        }
        if skeleton.is_empty(){return Err("TypeError: no matching Temporal format components".into());}
        Ok(skeleton)
    }
    pub(super) fn temporal_locale_format(&mut self,name:&str,receiver:Value,args:&[Value])->Result<Value,String>{
        let native=self.datetime_native(&receiver).filter(|n|n.constructor_name()==name).ok_or("TypeError: incompatible Temporal receiver")?;
        let required=match name{"PlainTime"=>"time","PlainDate"|"PlainYearMonth"|"PlainMonthDay"=>"date",_=>"any"};
        let defaults=match required{"date"=>"date","time"=>"time",_=>"all"};
        let formatter=self.intl_datetime_construct_defaults(args,defaults,required)?;
        let Value::Object(o)=formatter else{unreachable!()};
        if name=="ZonedDateTime"&&self.datetime_slot(o,"«tzExplicit»")==Value::Bool(true){return Err("TypeError: ZonedDateTime disallows timeZone option".into());}
        let (start,_)=self.datetime_temporal_input(o,&native,true)?;
        let skeleton=self.datetime_temporal_skeleton(o,name)?;
        let loc=crate::runtime::intl::parse(&self.datetime_str(o,"«formatLocale»"))?;
        let fmt=DateTimeFormatter::<CompositeFieldSet>::try_new((&loc).into(),DateTimeFieldBag::from_skeleton(&skeleton).to_composite_field_set()).map_err(|e|format!("RangeError: {e}"))?;
        let bag=DateTimeFieldBag::from_skeleton(&skeleton);
        let hc=self.datetime_str(o,"hourCycle");
        let mut sink=Sink{rows:vec![],kind:"literal".into(),source:"shared".into()};
        if let Some(rows)=time_subset(&loc,&bag,start.time,&hc){sink.rows=rows;}
        else{fmt.format(&start).write_to_parts(&mut sink).map_err(|_|"RangeError: date formatting failed")?;}
        fix_hour_cycle(&loc,&hc,start.time,&mut sink.rows);
        normalize_date_parts(&loc,&bag,&mut sink.rows);
        intl_restore_weekday_width(&loc,&bag,&start,&mut sink.rows);
        Ok(Value::String(sink.rows.into_iter().map(|(_,v,_)|v).collect()))
    }
    fn datetime_parts(&mut self,o:ObjectRef,args:&[Value],range:bool)->Result<Vec<(String,String,String)>,String>{
        let val=args.first().cloned().unwrap_or(Value::Undefined);
        if range&&(matches!(val,Value::Undefined)||args.get(1).is_none_or(|v|matches!(v,Value::Undefined))){return Err("TypeError: formatRange requires two values".into());}
        let tz=self.datetime_str(o,"timeZone");
        let native=self.datetime_native(&val);
        let end_native=if range{self.datetime_native(&args[1])}else{None};
        // ToDateTimeFormattable applies ToNumber to non-Temporal values in
        // argument order before checking the kinds or performing TimeClip.
        let start_numeric=if range&&native.is_none(){Some(self.intl_to_number(&val)?)}else{None};
        let end_numeric=if range&&end_native.is_none(){Some(self.intl_to_number(&args[1])?)}else{None};
        if range&&native.as_ref().map(|n|n.constructor_name())!=end_native.as_ref().map(|n|n.constructor_name()){
            return Err("TypeError: date range arguments have different Temporal types".into());
        }
        let (start,a,skeleton)=if let Some(n)=native.as_ref(){
            let (start,ns)=self.datetime_temporal_input(o,n,false)?;
            (start,ns,self.datetime_temporal_skeleton(o,n.constructor_name())?)
        }else{
            let ms=if let Some(n)=start_numeric{n}else if matches!(val,Value::Undefined){std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d|d.as_millis() as f64).unwrap_or(0.0)}else{self.intl_to_number(&val)?};
            (input(ms,&tz)?,ms.trunc() as i128*1_000_000,self.datetime_str(o,"«skeleton»"))
        };
        let loc=crate::runtime::intl::parse(&self.datetime_str(o,"«formatLocale»"))?;
        let bag=DateTimeFieldBag::from_skeleton(&skeleton);
        let hc=self.datetime_str(o,"hourCycle");
        let mut sink=Sink{rows:vec![],kind:"literal".into(),source:"shared".into()};
        let subset=time_subset(&loc,&bag,start.time,&hc);
        if range{
            let (end,b)=if let Some(n)=end_native.as_ref(){self.datetime_temporal_input(o,n,false)?}else{let ms=end_numeric.ok_or("TypeError: missing numeric range end")?;(input(ms,&tz)?,ms.trunc() as i128*1_000_000)};
            if let Some(mut left)=subset{
                if let Some(mut right)=time_subset(&loc,&bag,end.time,&hc){
                    normalize_date_parts(&loc,&bag,&mut left);
                    normalize_date_parts(&loc,&bag,&mut right);
                    if left==right{return Ok(left);}
                    let pat=crate::runtime::intl::date_pattern(&loc,"range").unwrap_or_else(||"{0} – {1}".into());
                    for (_,_,r) in &mut left{*r="startRange".into();}
                    for (_,_,r) in &mut right{*r="endRange".into();}
                    let mut result=vec![];
                    let mut rem=pat.as_str();
                    while let Some(i)=rem.find('{'){
                        if i>0{result.push(("literal".into(),rem[..i].into(),"shared".into()));}
                        let tail=&rem[i..];
                        if tail.starts_with("{0}"){result.extend(left.clone());}
                        else if tail.starts_with("{1}"){result.extend(right.clone());}
                        else{break;}
                        rem=&tail[3..];
                    }
                    if !rem.is_empty(){result.push(("literal".into(),rem.into(),"shared".into()));}
                    return Ok(result);
                }
            }
            let single=DateTimeFormatter::<CompositeFieldSet>::try_new((&loc).into(),bag.to_composite_field_set()).map_err(|e|format!("RangeError: {e}"))?;
            let mut end_sink=Sink{rows:vec![],kind:"literal".into(),source:"shared".into()};
            single.format(&start).write_to_parts(&mut sink).map_err(|_|"RangeError: date formatting failed")?;
            normalize_date_parts(&loc,&bag,&mut sink.rows);
            if a==b {return Ok(sink.rows);}
            single.format(&end).write_to_parts(&mut end_sink).map_err(|_|"RangeError: date formatting failed")?;
            normalize_date_parts(&loc,&bag,&mut end_sink.rows);
            if sink.rows==end_sink.rows{return Ok(sink.rows);}
            // icu_datetime's DateRangeFormatter *panics* ("unexpected error in
            // FormattedSingleSide: NamesNotLoaded") for calendar/field
            // combinations it cannot express as a range — a Hebrew calendar
            // with a long weekday, for instance. A panic is never an
            // acceptable outcome for a formatting request, so it is caught
            // here and answered with the two single sides joined by the
            // locale's range pattern: the same text the range formatter
            // produces when it can express the range.
            let prev_hook=std::panic::take_hook();
            std::panic::set_hook(Box::new(|_|{}));
            let ranged=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
                let mut out=Sink{rows:vec![],kind:"literal".into(),source:"shared".into()};
                let fmt=DateRangeFormatter::<CompositeFieldSet>::try_new((&loc).into(),bag.to_composite_field_set()).map_err(|e|format!("RangeError: {e}"))?;
                fmt.format(&start,&end).write_to_parts(&mut out).map_err(|_|"RangeError: date range formatting failed")?;
                Ok(out.rows)
            }));
            std::panic::set_hook(prev_hook);
            match ranged{
                Ok(Ok(rows))=>{sink.rows=rows;}
                Ok(Err(e))=>return Err(e),
                Err(_)=>{
                    let pat=crate::runtime::intl::date_pattern(&loc,"range").unwrap_or_else(||"{0} – {1}".into());
                    let mut left=sink.rows.clone();let mut right=end_sink.rows.clone();
                    for (_,_,r) in &mut left{*r="startRange".into();}
                    for (_,_,r) in &mut right{*r="endRange".into();}
                    let mut result=vec![];let mut rem=pat.as_str();
                    while let Some(i)=rem.find('{'){
                        if i>0{result.push(("literal".into(),rem[..i].into(),"shared".into()));}
                        let tail=&rem[i..];
                        if tail.starts_with("{0}"){result.extend(left.clone());}
                        else if tail.starts_with("{1}"){result.extend(right.clone());}
                        else{break;}
                        rem=&tail[3..];
                    }
                    if !rem.is_empty(){result.push(("literal".into(),rem.into(),"shared".into()));}
                    return Ok(result);
                }
            }
        }else{
            if let Some(rows)=subset{sink.rows=rows;}
            else{
                let fmt=DateTimeFormatter::<CompositeFieldSet>::try_new((&loc).into(),bag.to_composite_field_set()).map_err(|e|format!("RangeError: {e}"))?;
                fmt.format(&start).write_to_parts(&mut sink).map_err(|_|"RangeError: date formatting failed")?;
            }
            fix_hour_cycle(&loc,&hc,start.time,&mut sink.rows);
        }
        normalize_date_parts(&loc,&bag,&mut sink.rows);
        if !range {
            intl_restore_weekday_width(&loc,&bag,&start,&mut sink.rows);
        }
        Ok(sink.rows)
    }
    pub(super) fn intl_datetime_method(&mut self,method:&str,recv:Value,args:&[Value])->Result<Value,String>{
        if method=="Intl.DateTimeFormat"{return self.intl_datetime_construct(args);}
        if method=="Intl.DateTimeFormat.supportedLocalesOf"{return self.intl_supported_locale_list(args);}
        let Value::Object(o)=recv else{return Err("TypeError: incompatible DateTimeFormat receiver".into());};
        if self.intl_shape_name(o).as_deref()!=Some("Intl.DateTimeFormat"){return Err("TypeError: incompatible DateTimeFormat receiver".into());}
        if method=="Intl.DateTimeFormat.get format"{return Ok(Value::BuiltinMethod{receiver:Box::new(Value::Object(o)),method:"Intl.DateTimeFormat.boundFormat".into()});}
        if method=="Intl.DateTimeFormat.resolvedOptions"{
            let obj=self.heap.get(o);let shape=self.heap.get_shape(obj.shape_id).unwrap();
            let fields=shape.field_names.iter().zip(&obj.fields).filter_map(|(k,v)|k.strip_prefix("«dtf»").filter(|k|!k.starts_with('«')).map(|k|(k.into(),v.clone()))).collect();
            return Ok(self.intl_make_object(fields));
        }
        let range=method.contains("formatRange");
        let rows=self.datetime_parts(o,args,range)?;
        if method.ends_with("ToParts"){
            let parts=rows.into_iter().map(|(k,v,r)|{let mut fields=vec![("type".into(),Value::String(k.into())),("value".into(),Value::String(v.into()))];if range{fields.push(("source".into(),Value::String(r.into())));}self.intl_make_object(fields)}).collect();
            return Ok(self.make_array_value(parts));
        }
        Ok(Value::String(rows.into_iter().map(|(_,v,_)|v).collect()))
    }
}
