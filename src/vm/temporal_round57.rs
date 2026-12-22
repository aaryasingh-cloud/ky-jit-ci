//! Native Temporal preparation with rooted VM continuations.
use super::*;
use crate::runtime::temporal::{NativeTemporal, NativeArg, construct_native};
use temporal_rs::{Calendar, MonthCode, TimeZone, UtcOffset, PlainDate,
    PlainDateTime, PlainMonthDay, PlainYearMonth, PlainTime, ZonedDateTime};
use temporal_rs::fields::{CalendarFields, DateTimeFields, ZonedDateTimeFields};
use temporal_rs::partial::{PartialDate, PartialDateTime, PartialYearMonth, PartialTime, PartialZonedDateTime};
use temporal_rs::options::{Overflow, Disambiguation, OffsetDisambiguation};
use temporal_rs::parsed_intermediates::ParsedZonedDateTime;

#[derive(Debug,Clone,Default)]
struct PreparedFields {
    year: Option<f64>,
    month: Option<f64>,
    day: Option<f64>,
    era_year: Option<f64>,
    era: Option<String>,
    month_code: Option<String>,
    hour: Option<f64>,
    minute: Option<f64>,
    second: Option<f64>,
    millisecond: Option<f64>,
    microsecond: Option<f64>,
    nanosecond: Option<f64>,
    offset: Option<String>,
    timezone: Option<TimeZone>,
    provided: bool,
}

#[derive(Debug,Clone,Default)]
struct DateOptions {
    overflow: Option<Overflow>,
    disambiguation: Option<Disambiguation>,
    offset: Option<OffsetDisambiguation>,
}

fn native_error(e: temporal_rs::TemporalError) -> String {
    // Preserve the native TypeError/RangeError distinction (missing fields
    // versus calendar arithmetic errors). Parse syntax errors are RangeError
    // at the ECMAScript Temporal API boundary.
    match e.kind() {
        temporal_rs::error::ErrorKind::Syntax => format!("RangeError: {}", e.into_message()),
        _ => e.to_string(),
    }
}

fn calendar_from_text(s: &str) -> Result<Calendar,String> {
    // ParseTemporalCalendarString: the pinned temporal_rs parser handles
    // date/time, time-only, year-month and month-day forms and annotations.
    let id=match temporal_rs::parsers::parse_allowed_calendar_formats(s.as_bytes()){
        Some([])=>return Ok(Calendar::ISO),
        Some(id)=>id,
        None=>s.as_bytes(),
    };
    // Intl.DateTimeFormat allows a fallback for this unspecified Islamic
    // algorithm; Temporal requires a supported, specific calendar.
    if id.eq_ignore_ascii_case(b"islamic"){return Err("RangeError: unsupported Temporal calendar".into());}
    Calendar::try_from_utf8(id).map_err(native_error)
}

impl PreparedFields {
    fn check_required(&self, name:&str, calendar:&Calendar)->Result<(),String> {
        if name=="PlainTime" {
            return if self.provided {Ok(())}else{Err("TypeError: at least one time field is required".into())};
        }
        let year=self.year.is_some() || (self.era.is_some() && self.era_year.is_some());
        let month=self.month.is_some() || self.month_code.is_some();
        if self.era.is_some()!=self.era_year.is_some() {
            return Err("TypeError: era and eraYear must both be supplied".into());
        }
        if !month || (name!="PlainMonthDay" && !year)
            || (name!="PlainYearMonth" && self.day.is_none()) {
            return Err("TypeError: missing required Temporal date fields".into());
        }
        if name=="PlainMonthDay" && calendar.identifier()!="iso8601" && self.month_code.is_none() && !year {
            return Err("TypeError: non-ISO month requires year or monthCode".into());
        }
        if name=="ZonedDateTime" && self.timezone.is_none() {
            return Err("TypeError: timeZone is required".into());
        }
        Ok(())
    }

    fn date_fields(&self, name:&str, calendar:&Calendar, overflow:Option<Overflow>)->Result<CalendarFields,String> {
        let constrain=overflow.unwrap_or(Overflow::Constrain)==Overflow::Constrain;
        let positive=|n:Option<f64>|->Result<Option<u8>,String>{
            n.map(|n| {
                if n<=0.0 {return Err("RangeError: month/day must be positive".into());}
                if n>u8::MAX as f64 && !constrain {return Err("RangeError: date field out of range".into());}
                Ok(n.min(u8::MAX as f64) as u8)
            }).transpose()
        };
        let year=self.year.map(|n| {
            // ISO MonthDay uses year solely for leap-year regulation; its
            // Gregorian leap pattern repeats every 400 years.
            let n=if name=="PlainMonthDay" && calendar.identifier()=="iso8601" {
                n.rem_euclid(400.0)+2000.0
            }else{n};
            if n<i32::MIN as f64 || n>i32::MAX as f64 {Err("RangeError: year out of range".to_string())}
            else{Ok(n as i32)}
        }).transpose()?;
        let era_year=self.era_year.map(|n|{
            if n<i32::MIN as f64 || n>i32::MAX as f64 {Err("RangeError: eraYear out of range".to_string())}
            else{Ok(n as i32)}
        }).transpose()?;
        let month_code=self.month_code.as_ref().map(|s|MonthCode::try_from_utf8(s.as_bytes()).map_err(native_error)).transpose()?;
        let era=self.era.as_ref().map(|s|s.parse().map_err(|_|"RangeError: invalid era".to_string())).transpose()?;
        Ok(CalendarFields{year,month:positive(self.month)?,month_code,day:positive(self.day)?,era,era_year})
    }

    fn time_fields(&self, overflow:Option<Overflow>)->Result<PartialTime,String> {
        let constrain=overflow.unwrap_or(Overflow::Constrain)==Overflow::Constrain;
        let regulate=|n:Option<f64>,max:f64|->Result<Option<u16>,String>{
            n.map(|n| {
                if !constrain && (n<0.0 || n>max) {return Err("RangeError: time field out of range".into());}
                Ok(n.clamp(0.0,max) as u16)
            }).transpose()
        };
        Ok(PartialTime{
            hour:regulate(self.hour,23.0)?.map(|n|n as u8),
            minute:regulate(self.minute,59.0)?.map(|n|n as u8),
            second:regulate(self.second,59.0)?.map(|n|n as u8),
            millisecond:regulate(self.millisecond,999.0)?,
            microsecond:regulate(self.microsecond,999.0)?,
            nanosecond:regulate(self.nanosecond,999.0)?,
        })
    }

    fn resolve(self,name:&str,calendar:Calendar,options:DateOptions)->Result<NativeTemporal,String> {
        self.check_required(name,&calendar)?;
        let date=self.date_fields(name,&calendar,options.overflow)?;
        let time=self.time_fields(options.overflow)?;
        Ok(match name {
            "PlainDate"=>NativeTemporal::PlainDate(PlainDate::from_partial(PartialDate{calendar_fields:date,calendar},options.overflow).map_err(native_error)?),
            "PlainDateTime"=>NativeTemporal::PlainDateTime(PlainDateTime::from_partial(PartialDateTime{fields:DateTimeFields{calendar_fields:date,time},calendar},options.overflow).map_err(native_error)?),
            "PlainTime"=>NativeTemporal::PlainTime(PlainTime::from_partial(time,options.overflow).map_err(native_error)?),
            "PlainYearMonth"=>NativeTemporal::PlainYearMonth(PlainYearMonth::from_partial(PartialYearMonth{calendar_fields:date.into(),calendar},options.overflow).map_err(native_error)?),
            "PlainMonthDay"=>NativeTemporal::PlainMonthDay(PlainMonthDay::from_partial(PartialDate{calendar_fields:date,calendar},options.overflow).map_err(native_error)?),
            "ZonedDateTime"=>{
                let offset=self.offset.as_ref().map(|s|UtcOffset::from_utf8(s.as_bytes()).map_err(native_error)).transpose()?;
                let partial=PartialZonedDateTime{fields:ZonedDateTimeFields{calendar_fields:date,time,offset},timezone:self.timezone,calendar};
                NativeTemporal::ZonedDateTime(ZonedDateTime::from_partial(partial,options.overflow,options.disambiguation,options.offset).map_err(native_error)?)
            }
            _=>return Err("TypeError: unsupported Temporal property bag".into()),
        })
    }
}


#[derive(Debug,Clone)]
pub(crate) struct TemporalPrepareState {
    name:String,
    source:Value,
    options:Value,
    calendar:Calendar,
    fields:PreparedFields,
    date_options:DateOptions,
    native:Option<NativeTemporal>,
    parsed_zoned:Option<String>,
    action:Option<NativeTemporal>,
    stage:u8,
    index:usize,
}
impl TemporalPrepareState {
    pub(super) fn visit_values(&self,mut f:impl FnMut(&Value)){f(&self.source);f(&self.options);}
    pub(super) fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){f(&mut self.source);f(&mut self.options);}
    fn keys(&self)->&'static [&'static str] {
        match (self.stage,self.name.as_str()) {
            (0,_)=>&["calendar"],
            (1,"PlainDate"|"PlainMonthDay")=>&["day","era","eraYear","month","monthCode","year"],
            (1,"PlainDateTime")=>&["day","era","eraYear","hour","microsecond","millisecond","minute","month","monthCode","nanosecond","second","year"],
            (1,"PlainYearMonth")=>&["era","eraYear","month","monthCode","year"],
            (1,"PlainTime")=>&["hour","microsecond","millisecond","minute","nanosecond","second"],
            (1,"ZonedDateTime") if self.action.is_some()=>&["day","era","eraYear","hour","microsecond","millisecond","minute","month","monthCode","nanosecond","offset","second","year"],
            (1,"ZonedDateTime")=>&["day","era","eraYear","hour","microsecond","millisecond","minute","month","monthCode","nanosecond","offset","second","timeZone","year"],
            (2,"ZonedDateTime")=>&["disambiguation","offset","overflow"],
            (2,_)=>&["overflow"],
            (3,_)=>&["calendar","timeZone"],
            _=>&[],
        }
    }
}
impl Interpreter {
    fn r57_slot_conversion(&self,name:&str,source:&Value)->Result<Option<NativeTemporal>,String>{
        let Value::Object(o)=source else{return Ok(None)};
        let Some(native)=self.temporal_epoch_slots.get(&o.0) else{return Ok(None)};
        if native.constructor_name()==name{return Ok(Some(native.clone()));}
        Ok(match (name,native) {
            ("PlainDate",NativeTemporal::PlainDateTime(d))=>Some(NativeTemporal::PlainDate(d.to_plain_date())),
            ("PlainDate",NativeTemporal::ZonedDateTime(z))=>Some(NativeTemporal::PlainDate(z.to_plain_date())),
            ("PlainDateTime",NativeTemporal::PlainDate(d))=>Some(NativeTemporal::PlainDateTime(d.to_plain_date_time(None).map_err(native_error)?)),
            ("PlainDateTime",NativeTemporal::ZonedDateTime(z))=>Some(NativeTemporal::PlainDateTime(z.to_plain_date_time())),
            ("PlainTime",NativeTemporal::PlainDateTime(d))=>Some(NativeTemporal::PlainTime(d.to_plain_time())),
            ("PlainTime",NativeTemporal::ZonedDateTime(z))=>Some(NativeTemporal::PlainTime(z.to_plain_time())),
            _=>None,
        })
    }
    pub(super) fn r57_temporal_start(&mut self,module:&BytecodeModule,name:&str,op:&str,receiver:Value,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let source=args.first().cloned().unwrap_or(Value::Undefined);
        let mut state=TemporalPrepareState{name:name.into(),source,options:args.get(1).cloned().unwrap_or(Value::Undefined),calendar:Calendar::ISO,fields:PreparedFields::default(),date_options:DateOptions::default(),native:None,parsed_zoned:None,action:None,stage:0,index:0};
        if op=="with" {
            let native=self.temporal_ext_value(name,receiver,false)?;
            if !self.reflect_object(&state.source){return Err("TypeError: Temporal.with requires object fields".into());}
            if matches!(&state.source,Value::Object(o) if self.temporal_epoch_slots.contains_key(&o.0)){return Err("TypeError: Temporal.with does not accept Temporal instances".into());}
            state.calendar=native.text_property("calendarId").map(|id|calendar_from_text(&id)).transpose()?.unwrap_or(Calendar::ISO);
            state.action=Some(native);state.stage=3;
        } else if let Some(native)=self.r57_slot_conversion(name,&state.source)? {
            state.native=Some(native);state.stage=2;
        } else if matches!(state.source,Value::String(_)|Value::Utf16String(_)){
            let s=match &state.source{Value::String(s)=>s.clone(),Value::Utf16String(u)=>String::from_utf16(u).map_err(|_|"RangeError: invalid Temporal string")?.into(),_=>unreachable!()};
            if name=="ZonedDateTime" {
                ParsedZonedDateTime::from_utf8(s.as_bytes()).map_err(native_error)?;
                state.parsed_zoned=Some(s.to_string());
            }else{state.native=Some(NativeTemporal::parse_external(name,&s)?);}
            state.stage=2;
        }else{
            if !self.reflect_object(&state.source){return Err("TypeError: Temporal input must be an object or string".into());}
            if name=="PlainTime"{state.stage=1;}
        }
        self.r57_temporal_next(module,state)
    }
    fn r57_temporal_next(&mut self,module:&BytecodeModule,mut state:TemporalPrepareState)->Result<BuiltinOutcome,String>{
        loop{
            if state.stage==2 && state.index==0{
                if matches!(state.options,Value::Undefined){return self.r57_temporal_finish(state);}
                if !self.reflect_object(&state.options){return Err("TypeError: Temporal options must be an object".into());}
            }
            let Some(&key)=state.keys().get(state.index) else{
                if state.stage==2{return self.r57_temporal_finish(state);}
                if state.stage==1 && (state.name=="PlainTime" || state.action.is_some()) && !state.fields.provided{
                    return Err("TypeError: at least one Temporal field required".into());
                }
                state.stage=if state.stage==3{1}else{state.stage+1};state.index=0;continue;
            };
            if state.stage==1 && matches!(key,"era"|"eraYear") && matches!(state.calendar.identifier(),"iso8601"|"chinese"|"dangi"){state.index+=1;continue;}
            let source=if state.stage==2{state.options.clone()}else{state.source.clone()};
            let key=Value::String(key.into());
            let outcome=match self.vm_get_until_proxy(source.clone(),&key,source.clone())? {
                Ok(outcome)=>outcome,
                Err(_)=>return self.reflect_suboperation(module,ReflectContinuation::TemporalPrepare{state,converted:false},"Reflect.get",vec![source,key]),
            };
            return match outcome{
                crate::vm::ops_classes::PropOutcome::Value(v)=>self.r57_temporal_accept(module,state,v,false),
                crate::vm::ops_classes::PropOutcome::Getter(f,recv)=>self.reflect_callback(module,ReflectContinuation::TemporalPrepare{state,converted:false},f,recv,vec![]),
            }
        }
    }
    pub(super) fn r57_temporal_accept(&mut self,module:&BytecodeModule,mut state:TemporalPrepareState,v:Value,converted:bool)->Result<BuiltinOutcome,String>{
        let key=state.keys()[state.index];
        if state.stage==3 {
            if !matches!(v,Value::Undefined){return Err(format!("TypeError: forbidden Temporal field {key}"));}
        }else if state.stage==0{
            state.calendar=match &v {
                Value::Undefined=>Calendar::ISO,
                Value::String(s)=>calendar_from_text(s)?,
                Value::Utf16String(u)=>calendar_from_text(&String::from_utf16(u).map_err(|_|"RangeError: invalid calendar")?)?,
                Value::Object(o)=>calendar_from_text(&self.temporal_epoch_slots.get(&o.0).and_then(|n|n.text_property("calendarId")).ok_or("TypeError: invalid Temporal calendar object")?)?,
                _=>return Err("TypeError: invalid Temporal calendar".into()),
            };
        }else if converted || !matches!(v,Value::Undefined) {
            if state.stage==1 && key=="timeZone"{
                state.fields.provided=true;
                state.fields.timezone=Some(match &v{
                    Value::String(s)=>TimeZone::try_from_str(s).map_err(native_error)?,
                    Value::Object(o)=>match self.temporal_epoch_slots.get(&o.0){Some(NativeTemporal::ZonedDateTime(z))=>z.time_zone().clone(),_=>return Err("TypeError: invalid Temporal time zone".into())},
                    _=>return Err("TypeError: invalid Temporal time zone".into()),
                });
            } else if state.stage==2 || matches!(key,"monthCode"|"era"|"offset") {
                if !converted && self.reflect_object(&v){
                    let marker=if state.stage==2{"TemplateToString"}else{"«R57StringPrimitive»"};
                    return self.reflect_callback(module,ReflectContinuation::TemporalPrepare{state,converted:true},Value::BuiltinMethod{receiver:Box::new(Value::Null),method:marker.into()},Value::Undefined,vec![v]);
                }
                let v=if state.stage==2 && !converted{
                    match self.vm_finish_string_value(v)?{BuiltinOutcome::Direct(v)=>v,_=>unreachable!()}
                }else{v};
                let s=match v{Value::String(s)=>s,Value::Utf16String(u)=>String::from_utf16(&u).map_err(|_|"RangeError: invalid Temporal text")?.into(),_=>return Err(format!("TypeError: {key} must be a string"))};
                if state.stage==2{
                    match key{
                        "overflow"=>state.date_options.overflow=Some(s.parse::<Overflow>().map_err(|e|format!("RangeError: {e}"))?),
                        "disambiguation"=>state.date_options.disambiguation=Some(s.parse::<Disambiguation>().map_err(|e|format!("RangeError: {e}"))?),
                        "offset"=>state.date_options.offset=Some(s.parse::<OffsetDisambiguation>().map_err(|e|format!("RangeError: {e}"))?),
                        _=>unreachable!(),
                    }
                }else{
                    state.fields.provided=true;
                    match key{
                        "monthCode"=>{MonthCode::try_from_utf8(s.as_bytes()).map_err(native_error)?;state.fields.month_code=Some(s.to_string());},
                        "era"=>state.fields.era=Some(s.to_string()),
                        "offset"=>{UtcOffset::from_utf8(s.as_bytes()).map_err(native_error)?;state.fields.offset=Some(s.to_string());},
                        _=>unreachable!(),
                    }
                }
            }else{
                if !converted && self.reflect_object(&v){
                    return self.reflect_callback(module,ReflectContinuation::TemporalPrepare{state,converted:true},Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![v]);
                }
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: Cannot convert BigInt to number".into());}
                let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: Temporal field requires primitive")??;
                if !n.is_finite(){return Err("RangeError: Temporal field must be finite".into());}
                let n=n.trunc();
                if matches!(key,"month"|"day")&&n<=0.0{return Err(format!("RangeError: {key} must be positive"));}
                state.fields.provided=true;
                let field=match key{
                    "year"=>&mut state.fields.year,"month"=>&mut state.fields.month,"day"=>&mut state.fields.day,
                    "eraYear"=>&mut state.fields.era_year,"hour"=>&mut state.fields.hour,"minute"=>&mut state.fields.minute,
                    "second"=>&mut state.fields.second,"millisecond"=>&mut state.fields.millisecond,
                    "microsecond"=>&mut state.fields.microsecond,"nanosecond"=>&mut state.fields.nanosecond,_=>unreachable!(),
                };*field=Some(n);
            }
        }
        state.index+=1;self.r57_temporal_next(module,state)
    }
    fn r57_temporal_finish(&mut self,state:TemporalPrepareState)->Result<BuiltinOutcome,String>{
        let TemporalPrepareState{name,calendar,fields,date_options:opts,native,parsed_zoned,action,..}=state;
        let result=if let Some(n)=native{n}
        else if let Some(s)=parsed_zoned{
            let parsed=ParsedZonedDateTime::from_utf8(s.as_bytes()).map_err(native_error)?;
            NativeTemporal::ZonedDateTime(ZonedDateTime::from_parsed(parsed,opts.disambiguation.unwrap_or(Disambiguation::Compatible),opts.offset.unwrap_or(OffsetDisambiguation::Reject)).map_err(native_error)?)
        }else if let Some(n)=action{
            let date=fields.date_fields(&name,&calendar,opts.overflow)?;
            let time=fields.time_fields(opts.overflow)?;
            match n{
                NativeTemporal::PlainDate(d)=>NativeTemporal::PlainDate(d.with(date,opts.overflow).map_err(native_error)?),
                NativeTemporal::PlainDateTime(d)=>NativeTemporal::PlainDateTime(d.with(DateTimeFields{calendar_fields:date,time},opts.overflow).map_err(native_error)?),
                NativeTemporal::PlainTime(t)=>NativeTemporal::PlainTime(t.with(time,opts.overflow).map_err(native_error)?),
                NativeTemporal::PlainYearMonth(d)=>NativeTemporal::PlainYearMonth(d.with(date.into(),opts.overflow).map_err(native_error)?),
                NativeTemporal::PlainMonthDay(d)=>NativeTemporal::PlainMonthDay(d.with(date,opts.overflow).map_err(native_error)?),
                NativeTemporal::ZonedDateTime(d)=>{
                    let offset=fields.offset.as_ref().map(|s|UtcOffset::from_utf8(s.as_bytes()).map_err(native_error)).transpose()?;
                    NativeTemporal::ZonedDateTime(d.with(ZonedDateTimeFields{calendar_fields:date,time,offset},opts.disambiguation,opts.offset,opts.overflow).map_err(native_error)?)
                },
                _=>return Err("TypeError: unsupported Temporal.with receiver".into()),
            }
        }else{fields.resolve(&name,calendar,opts)?};
        Ok(BuiltinOutcome::Direct(self.temporal_wrap_native(result)?))
    }
}
