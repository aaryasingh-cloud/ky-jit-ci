//! ECMAScript Temporal property-bag preparation.
//!
//! JS property reads/coercions happen here, exactly once and in sorted field
//! order. Native calendar resolution is intentionally deferred until AFTER
//! options have been processed. This separates observable JavaScript effects
//! from calendar/time-zone arithmetic performed by temporal_rs.
use super::{Interpreter, Value};
use crate::runtime::temporal::{NativeTemporal, NativeArg, construct_native};
use temporal_rs::{Calendar, MonthCode, TimeZone, UtcOffset, PlainDate,
    PlainDateTime, PlainMonthDay, PlainYearMonth, PlainTime, ZonedDateTime};
use temporal_rs::fields::{CalendarFields, DateTimeFields, ZonedDateTimeFields};
use temporal_rs::partial::{PartialDate, PartialDateTime, PartialYearMonth, PartialTime, PartialZonedDateTime};
use temporal_rs::options::{Overflow, Disambiguation, OffsetDisambiguation};
use temporal_rs::parsed_intermediates::ParsedZonedDateTime;

#[derive(Default)]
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

#[derive(Default)]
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

impl Interpreter {
    pub(super) fn temporal_object_value(&self,value:&Value)->bool {
        matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}) && self.bigint_digits(value).is_none()
    }

    /// ToIntegerWithTruncation (or ToIntegerIfIntegral for Duration).
    pub(super) fn temporal_integer(&mut self,v:&Value,integral:bool)->Result<f64,String> {
        let n=self.ta_to_number(v)?;
        if !n.is_finite() || (integral && n.fract()!=0.0) {
            return Err("RangeError: Temporal field must be a finite integer".into());
        }
        Ok(n.trunc())
    }

    fn temporal_string_primitive(&mut self,v:&Value,field:&str)->Result<String,String> {
        let p=if self.temporal_object_value(v) {self.to_primitive(v.clone(),false)?}else{v.clone()};
        match p {
            Value::String(s)=>Ok(s.to_string()),
            _=>Err(format!("TypeError: {field} must be a string")),
        }
    }

    // GetOption uses ordinary ToString, not ToPrimitiveAndRequireString.
    pub(super) fn temporal_option_string(&mut self,v:&Value)->Result<String,String> {
        let p=if self.temporal_object_value(v) {self.to_primitive(v.clone(),false)?}else{v.clone()};
        if matches!(p,Value::Symbol(_)) {return Err("TypeError: cannot convert Symbol to string".into());}
        if let Some(n)=self.bigint_digits(&p) {return Ok(n);}
        self.to_display(&p)
    }

    pub(super) fn temporal_calendar_value(&self,value:&Value)->Result<Calendar,String> {
        match value {
            Value::String(s)=>calendar_from_text(s),
            Value::Object(o)=>{
                let id=self.temporal_slots.get(&o.0).and_then(|n|n.text_property("calendarId"))
                    .ok_or_else(||"TypeError: invalid Temporal calendar object".to_string())?;
                calendar_from_text(&id)
            }
            _=>Err("TypeError: calendar must be a string or Temporal calendar-bearing object".into()),
        }
    }

    fn temporal_calendar_bag(&mut self,source:&Value)->Result<Calendar,String>{
        let value=self.get_prop(source.clone(),Value::String("calendar".into()))?;
        if matches!(value,Value::Undefined){Ok(Calendar::ISO)}else{self.temporal_calendar_value(&value)}
    }

    pub(super) fn temporal_timezone_bag(&mut self,v:&Value)->Result<TimeZone,String> {
        match v {
            Value::String(s)=>TimeZone::try_from_str(s).map_err(native_error),
            Value::Object(o) if self.shape_name(*o).as_deref()==Some("Temporal.ZonedDateTime")=>{
                let native=self.temporal_ext_value("ZonedDateTime",v.clone(),false)?;
                if let NativeTemporal::ZonedDateTime(z)=native {Ok(z.time_zone().clone())}
                else{Err("TypeError: invalid ZonedDateTime".into())}
            }
            _=>Err("TypeError: timeZone must be a string or ZonedDateTime".into()),
        }
    }

    fn temporal_read_fields(&mut self,name:&str,source:&Value,calendar:&Calendar)->Result<PreparedFields,String> {
        let keys:&[&str]=match name {
            "PlainDate"|"PlainMonthDay"=>&["day","era","eraYear","month","monthCode","year"],
            "PlainDateTime"=>&["day","era","eraYear","hour","microsecond","millisecond","minute","month","monthCode","nanosecond","second","year"],
            "PlainYearMonth"=>&["era","eraYear","month","monthCode","year"],
            "MonthDayToDate"=>&["era","eraYear","year"],
            "YearMonthToDate"=>&["day"],
            "PlainTime"=>&["hour","microsecond","millisecond","minute","nanosecond","second"],
            "ZonedDateTime"=>&["day","era","eraYear","hour","microsecond","millisecond","minute","month","monthCode","nanosecond","offset","second","timeZone","year"],
            "ZonedDateTimeWith"=>&["day","era","eraYear","hour","microsecond","millisecond","minute","month","monthCode","nanosecond","offset","second","year"],
            _=>return Err("TypeError: unknown Temporal field set".into()),
        };
        let has_eras=!matches!(calendar.identifier(),"iso8601"|"chinese"|"dangi");
        let mut fields=PreparedFields::default();
        for &key in keys {
            if !has_eras && matches!(key,"era"|"eraYear"){continue;}
            let value=self.get_prop(source.clone(),Value::String(key.into()))?;
            if matches!(value,Value::Undefined){continue;}
            fields.provided=true;
            match key {
                "monthCode"=>{
                    let code=self.temporal_string_primitive(&value,key)?;
                    // Syntax is checked during field preparation; calendar
                    // suitability is deliberately deferred until resolution.
                    MonthCode::try_from_utf8(code.as_bytes()).map_err(native_error)?;
                    fields.month_code=Some(code);
                    continue;
                },
                "era"=>{fields.era=Some(self.temporal_string_primitive(&value,key)?);continue;},
                "offset"=>{
                    let offset=self.temporal_string_primitive(&value,key)?;
                    UtcOffset::from_utf8(offset.as_bytes()).map_err(native_error)?;
                    fields.offset=Some(offset);
                    continue;
                },
                "timeZone"=>{fields.timezone=Some(self.temporal_timezone_bag(&value)?);continue;},
                _=>{},
            }
            let n=self.temporal_integer(&value,false)?;
            if matches!(key,"month"|"day") && n<=0.0 {return Err(format!("RangeError: {key} must be positive"));}
            match key {
                "year"=>fields.year=Some(n),"month"=>fields.month=Some(n),"day"=>fields.day=Some(n),
                "eraYear"=>fields.era_year=Some(n),"hour"=>fields.hour=Some(n),"minute"=>fields.minute=Some(n),
                "second"=>fields.second=Some(n),"millisecond"=>fields.millisecond=Some(n),
                "microsecond"=>fields.microsecond=Some(n),"nanosecond"=>fields.nanosecond=Some(n),
                _=>unreachable!(),
            }
        }
        // The time-record operation requires at least one specified field
        // before accessing the options object.
        if name=="PlainTime" && !fields.provided {return Err("TypeError: at least one time field required".into());}
        Ok(fields)
    }

    fn temporal_date_options(&mut self,name:&str,options:Option<&Value>)->Result<DateOptions,String>{
        let mut out=DateOptions::default();
        let Some(options)=options else{return Ok(out)};
        if matches!(options,Value::Undefined){return Ok(out);}
        if !self.temporal_object_value(options) {return Err("TypeError: Temporal options must be an object".into());}
        let keys:&[&str]=if name=="ZonedDateTime"{&["disambiguation","offset","overflow"]}else{&["overflow"]};
        for &key in keys {
            let raw=self.get_prop(options.clone(),Value::String(key.into()))?;
            if matches!(raw,Value::Undefined){continue;}
            let text=self.temporal_option_string(&raw)?;
            match key {
                "overflow"=>out.overflow=Some(text.parse::<Overflow>().map_err(|e|format!("RangeError: {e}"))?),
                "disambiguation"=>out.disambiguation=Some(text.parse::<Disambiguation>().map_err(|e|format!("RangeError: {e}"))?),
                "offset"=>out.offset=Some(text.parse::<OffsetDisambiguation>().map_err(|e|format!("RangeError: {e}"))?),
                _=>unreachable!(),
            }
        }
        Ok(out)
    }

    pub(super) fn temporal_overflow_option(&mut self,options:Option<&Value>)->Result<Option<Overflow>,String> {
        Ok(self.temporal_date_options("PlainDate",options)?.overflow)
    }

    fn temporal_duration_bag(&mut self,source:&Value)->Result<NativeTemporal,String>{
        self.temporal_duration_fields(source,vec![NativeArg::Integer(0);10])
    }
    pub(super) fn temporal_duration_with(&mut self,d:temporal_rs::Duration,source:&Value)->Result<Value,String>{
        let fields=[d.years() as i128,d.months() as i128,d.weeks() as i128,d.days() as i128,
            d.hours() as i128,d.minutes() as i128,d.seconds() as i128,d.milliseconds() as i128,
            d.microseconds(),d.nanoseconds()];
        let result=self.temporal_duration_fields(source,fields.into_iter().map(NativeArg::Integer).collect())?;
        self.temporal_wrap_native(result)
    }
    fn temporal_duration_fields(&mut self,source:&Value,mut args:Vec<NativeArg>)->Result<NativeTemporal,String>{
        if !self.temporal_object_value(source) {return Err("TypeError: Duration requires object fields".into());}
        let mut provided=false;
        // ToTemporalDurationRecord requires alphabetical field order.
        for (key,index) in crate::runtime::temporal::DURATION_FIELD_ORDER {
            let raw=self.get_prop(source.clone(),Value::String(key.into()))?;
            if matches!(raw,Value::Undefined){continue;}
            provided=true;
            let n=self.temporal_integer(&raw,true)?;
            args[index]=NativeArg::Integer(crate::runtime::temporal::duration_field_integer(n)?);
        }
        if !provided{return Err("TypeError: Duration requires at least one duration field".into());}
        construct_native("Duration",&args)
    }

    /// Convert plain objects, including callable objects and proxies, to a
    /// native Temporal value. Already-branded instances are handled by the
    /// caller's internal-slot fast path.
    pub(super) fn temporal_prepare_bag(&mut self,name:&str,source:Value,overflow:Option<Overflow>)->Result<NativeTemporal,String>{
        if name=="Duration"{return self.temporal_duration_bag(&source);}
        if name=="Instant" {
            let text=self.temporal_string_primitive(&source,"Instant")?;
            return NativeTemporal::parse_external(name,&text);
        }
        if !self.temporal_object_value(&source) {
            return Err("TypeError: invalid Temporal input".into());
        }
        let calendar=if name=="PlainTime"{Calendar::ISO}else{self.temporal_calendar_bag(&source)?};
        self.temporal_read_fields(name,&source,&calendar)?.resolve(name,calendar,DateOptions{overflow,..Default::default()})
    }

    /// ToRelativeTemporalObject, shared by Duration.compare/round/total.
    /// Prepare the full field set once, before choosing a plain or zoned date.
    /// This preserves getter/coercion order even when timeZone is absent.
    pub(super) fn temporal_relative_to(&mut self, value: Value) -> Result<Option<temporal_rs::options::RelativeTo>, String> {
        use temporal_rs::options::RelativeTo;
        if matches!(value, Value::Undefined) { return Ok(None); }
        if let Value::String(text) = &value {
            return RelativeTo::try_from_str(text).map(Some).map_err(native_error);
        }
        if !self.temporal_object_value(&value) {
            return Err("TypeError: relativeTo must be an object or string".into());
        }
        if let Value::Object(o) = &value {
            match self.temporal_slots.get(&o.0) {
                Some(NativeTemporal::PlainDate(d)) => return Ok(Some(RelativeTo::PlainDate(d.clone()))),
                Some(NativeTemporal::PlainDateTime(d)) => return Ok(Some(RelativeTo::PlainDate(d.to_plain_date()))),
                Some(NativeTemporal::ZonedDateTime(d)) => return Ok(Some(RelativeTo::ZonedDateTime(d.clone()))),
                _ => {}
            }
        }
        let calendar = self.temporal_calendar_bag(&value)?;
        let fields = self.temporal_read_fields("ZonedDateTime", &value, &calendar)?;
        let name = if fields.timezone.is_some() { "ZonedDateTime" } else { "PlainDate" };
        let native = fields.resolve(name, calendar, DateOptions {
            overflow: Some(Overflow::Constrain),
            disambiguation: Some(Disambiguation::Compatible),
            offset: Some(OffsetDisambiguation::Reject),
        })?;
        Ok(Some(match native {
            NativeTemporal::PlainDate(d) => RelativeTo::PlainDate(d),
            NativeTemporal::ZonedDateTime(d) => RelativeTo::ZonedDateTime(d),
            _ => unreachable!(),
        }))
    }

    pub(super) fn temporal_to_plain_date_fields(&mut self,native:&NativeTemporal,source:&Value)->Result<CalendarFields,String>{
        if !self.temporal_object_value(source){return Err("TypeError: toPlainDate requires an object".into());}
        let cal=native.text_property("calendarId").map(|id|calendar_from_text(&id)).transpose()?.unwrap_or(Calendar::ISO);
        let name=if native.constructor_name()=="PlainMonthDay"{"MonthDayToDate"}else{"YearMonthToDate"};
        let fields=self.temporal_read_fields(name,source,&cal)?;
        if name=="YearMonthToDate"&&fields.day.is_none(){
            return Err("TypeError: day is required".into());
        }
        if name=="MonthDayToDate"&&fields.year.is_none()&&(fields.era.is_none()||fields.era_year.is_none()){
            return Err("TypeError: year or era and eraYear are required".into());
        }
        fields.date_fields(name,&cal,Some(Overflow::Constrain))
    }

    /// Shared static from implementation. Object fields are collected before
    /// reading options. String syntax parsing occurs before option getters.
    pub(super) fn temporal_from_prepared(&mut self,name:&str,args:&[Value])->Result<Value,String>{
        let source=args.first().cloned().unwrap_or(Value::Undefined);
        if let Value::String(text)=&source {
            if name=="ZonedDateTime" {
                let parsed=ParsedZonedDateTime::from_utf8(text.as_bytes()).map_err(native_error)?;
                let options=self.temporal_date_options(name,args.get(1))?;
                let zoned=ZonedDateTime::from_parsed(parsed,
                    options.disambiguation.unwrap_or(Disambiguation::Compatible),
                    options.offset.unwrap_or(OffsetDisambiguation::Reject)).map_err(native_error)?;
                return self.temporal_wrap_native(NativeTemporal::ZonedDateTime(zoned));
            }
            let parsed=NativeTemporal::parse_external(name,text)?;
            if !matches!(name,"Instant"|"Duration"){self.temporal_date_options(name,args.get(1))?;}
            return self.temporal_wrap_native(parsed);
        }
        if !self.temporal_object_value(&source) {return Err("TypeError: Temporal input must be an object or string".into());}
        if let Some(native)=self.temporal_slot_conversion(name,&source)? {
            if !matches!(name,"Instant"|"Duration"){self.temporal_date_options(name,args.get(1))?;}
            return self.temporal_wrap_native(native);
        }
        if name=="Duration" {
            let native=self.temporal_duration_bag(&source)?;
            return self.temporal_wrap_native(native);
        }
        if name=="Instant" {
            let text=self.temporal_string_primitive(&source,"Instant")?;
            return self.temporal_wrap_native(NativeTemporal::parse_external(name,&text)?);
        }
        let calendar=if name=="PlainTime"{Calendar::ISO}else{self.temporal_calendar_bag(&source)?};
        let fields=self.temporal_read_fields(name,&source,&calendar)?;
        let options=self.temporal_date_options(name,args.get(1))?;
        let native=fields.resolve(name,calendar,options)?;
        self.temporal_wrap_native(native)
    }

    /// Native internal-slot conversion; no JS getters are invoked. Preserve
    /// reference year/day and calendar identities when cloning Temporal values.
    pub(super) fn temporal_slot_conversion(&self,name:&str,source:&Value)->Result<Option<NativeTemporal>,String>{
        let Value::Object(o)=source else{return Ok(None)};
        let Some(native)=self.temporal_slots.get(&o.0) else{return Ok(None)};
        if native.constructor_name()==name{return Ok(Some(native.clone()));}
        Ok(match (name,native) {
            ("PlainDate",NativeTemporal::PlainDateTime(d))=>Some(NativeTemporal::PlainDate(d.to_plain_date())),
            ("PlainDate",NativeTemporal::ZonedDateTime(z))=>Some(NativeTemporal::PlainDate(z.to_plain_date())),
            ("PlainDateTime",NativeTemporal::PlainDate(d))=>Some(NativeTemporal::PlainDateTime(d.to_plain_date_time(None).map_err(native_error)?)),
            ("PlainDateTime",NativeTemporal::ZonedDateTime(z))=>Some(NativeTemporal::PlainDateTime(z.to_plain_date_time())),
            ("PlainTime",NativeTemporal::PlainDateTime(d))=>Some(NativeTemporal::PlainTime(d.to_plain_time())),
            ("PlainTime",NativeTemporal::ZonedDateTime(z))=>Some(NativeTemporal::PlainTime(z.to_plain_time())),
            ("Instant",NativeTemporal::ZonedDateTime(z))=>Some(NativeTemporal::Instant(z.to_instant())),
            _=>None,
        })
    }

    /// The same field-preparation logic powers with(), including merged
    /// calendar fields, required nonempty partial records and overflow modes.
    pub(super) fn temporal_with_prepared(&mut self,native:NativeTemporal,bag:Value,options:Option<&Value>)->Result<Value,String>{
        if !self.temporal_object_value(&bag) {return Err("TypeError: Temporal.with requires object fields".into());}
        if matches!(&bag,Value::Object(o) if self.temporal_slots.contains_key(&o.0)) {
            return Err("TypeError: Temporal.with does not accept Temporal instances".into());
        }
        let name=native.constructor_name();
        for field in ["calendar","timeZone"] {
            let v=self.get_prop(bag.clone(),Value::String(field.into()))?;
            if !matches!(v,Value::Undefined){return Err(format!("TypeError: forbidden Temporal field {field}"));}
        }
        let cal=native.text_property("calendarId").map(|id|calendar_from_text(&id)).transpose()?.unwrap_or(Calendar::ISO);
        let field_type=if name=="ZonedDateTime"{"ZonedDateTimeWith"}else{name};
        let fields=self.temporal_read_fields(field_type,&bag,&cal)?;
        if !fields.provided {return Err("TypeError: Temporal.with requires at least one field".into());}
        let opts=self.temporal_date_options(name,options)?;
        let date=fields.date_fields(name,&cal,opts.overflow)?;
        let time=fields.time_fields(opts.overflow)?;
        let result=match native {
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
        };
        self.temporal_wrap_native(result)
    }
}

impl Interpreter {
    pub(super) fn temporal_format_prepared(&mut self,native:NativeTemporal,option:Option<&Value>)->Result<Value,String> {
        use temporal_rs::options::{DisplayCalendar,DisplayOffset,DisplayTimeZone,ToStringRoundingOptions,RoundingMode};
        use temporal_rs::parsers::Precision;
        use crate::runtime::temporal::external_unit;
        if let NativeTemporal::Instant(instant)=&native{
            use crate::runtime::temporal::InstantFormat;
            let mut prepared=InstantFormat::default();
            if let Some(arg)=option.filter(|v|!matches!(v,Value::Undefined)){
                if !self.temporal_object_value(arg){return Err("TypeError: Temporal options must be an object".into());}
                for (field,key) in InstantFormat::KEYS.into_iter().enumerate(){
                    let raw=self.get_prop(arg.clone(),Value::String(key.into()))?;
                    if matches!(raw,Value::Undefined){continue;}
                    if field==3{prepared.zone(self.temporal_timezone_bag(&raw)?);}
                    else if field==0 {
                        if let Some(n)=crate::runtime::coercion::numeric(&raw){prepared.fraction(n)?;}
                        else{prepared.text(field,&self.temporal_option_string(&raw)?)?;}
                    }else{prepared.text(field,&self.temporal_option_string(&raw)?)?;}
                }
            }
            return Ok(Value::String(prepared.finish(instant.clone())?.into()));
        }

        let name=native.constructor_name();
        let mut calendar=DisplayCalendar::Auto;
        let mut offset=DisplayOffset::Auto;
        let mut zone_name=DisplayTimeZone::Auto;
        let mut timezone=None;
        let mut options=ToStringRoundingOptions::default();
        let keys:&[&str]=match name {
            "PlainDate"|"PlainYearMonth"|"PlainMonthDay"=>&["calendarName"],
            "PlainDateTime"=>&["calendarName","fractionalSecondDigits","roundingMode","smallestUnit"],
            "Instant"=>&["fractionalSecondDigits","roundingMode","smallestUnit","timeZone"],
            "ZonedDateTime"=>&["calendarName","fractionalSecondDigits","offset","roundingMode","smallestUnit","timeZoneName"],
            _=>&["fractionalSecondDigits","roundingMode","smallestUnit"],
        };
        if let Some(arg)=option.filter(|v|!matches!(v,Value::Undefined)) {
            if !self.temporal_object_value(arg){return Err("TypeError: Temporal options must be an object".into());}
            for &key in keys {
                let raw=self.get_prop(arg.clone(),Value::String(key.into()))?;
                if matches!(raw,Value::Undefined){continue;}
                match key {
                    "fractionalSecondDigits"=>{
                        options.precision=match raw {
                            Value::Int(n) if (0..=9).contains(&n)=>Precision::Digit(n as u8),
                            Value::Number(n)|Value::Float(n) if n.is_finite() && n>=0.0 && n<10.0 =>Precision::Digit(n.floor() as u8),
                            Value::Int(_)|Value::Number(_)|Value::Float(_)=>return Err("RangeError: invalid fractionalSecondDigits".into()),
                            other if self.temporal_option_string(&other)?=="auto"=>Precision::Auto,
                            _=>return Err("RangeError: invalid fractionalSecondDigits".into()),
                        };
                    }
                    "calendarName"=>calendar=self.temporal_option_string(&raw)?.parse::<DisplayCalendar>().map_err(|e|format!("RangeError: {e}"))?,
                    "offset"=>offset=self.temporal_option_string(&raw)?.parse::<DisplayOffset>().map_err(|e|format!("RangeError: {e}"))?,
                    "timeZoneName"=>zone_name=self.temporal_option_string(&raw)?.parse::<DisplayTimeZone>().map_err(|e|format!("RangeError: {e}"))?,
                    "roundingMode"=>options.rounding_mode=Some(self.temporal_option_string(&raw)?.parse::<RoundingMode>().map_err(|e|format!("RangeError: {e}"))?),
                    "smallestUnit"=>options.smallest_unit=Some(external_unit(&self.temporal_option_string(&raw)?)?),
                    "timeZone"=>timezone=Some(self.temporal_timezone_bag(&raw)?),
                    _=>unreachable!(),
                }
            }
        }
        let text=match native {
            NativeTemporal::PlainDate(d)=>d.to_ixdtf_string(calendar),
            NativeTemporal::PlainYearMonth(d)=>d.to_ixdtf_string(calendar),
            NativeTemporal::PlainMonthDay(d)=>d.to_ixdtf_string(calendar),
            NativeTemporal::PlainDateTime(d)=>d.to_ixdtf_string(options,calendar).map_err(native_error)?,
            NativeTemporal::PlainTime(t)=>t.to_ixdtf_string(options).map_err(native_error)?,
            NativeTemporal::Instant(i)=>i.to_ixdtf_string(timezone,options).map_err(native_error)?,
            NativeTemporal::ZonedDateTime(z)=>z.to_ixdtf_string(offset,zone_name,calendar,options).map_err(native_error)?,
            NativeTemporal::Duration(d)=>d.as_temporal_string(options).map_err(native_error)?,
        };
        Ok(Value::String(text.into()))
    }
}
