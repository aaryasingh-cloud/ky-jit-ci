//! JX native Temporal value backend, powered by `temporal_rs = 0.2.6`.
//!
//! This module models all eight Temporal native value categories, and exposes
//! validated constructors, comparison, selected arithmetic, and typed accessors.
//!
//! IMPORTANT: This is the native backend, NOT an implementation of the JS-facing
//! Temporal namespace, prototypes, property descriptors, `ToTemporal*` coercion,
//! `Now`, or Intl.DateTimeFormat. Those must be wired into JX's interpreter and VM.
//!
//! The JavaScript binding layer MUST perform ECMAScript ToNumber/ToInteger/
//! ToBigInt and ToString conversions in spec order before calling these methods.
//!
//! See README.md in the accompanying package.

use std::cmp::Ordering;
use std::str::FromStr;

use temporal_rs::{
    Calendar, Duration, Instant, PlainDate, PlainDateTime, PlainMonthDay,
    PlainTime, PlainYearMonth, TimeZone, ZonedDateTime,
};
use temporal_rs::options::Overflow;

/// A low-level, already-coerced argument. Keep JS coercion OUT of this enum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeArg {
    Integer(i128),
    Text(String),
    Missing,
}

impl From<i64> for NativeArg {
    fn from(value: i64) -> Self { Self::Integer(i128::from(value)) }
}

/// Each variant retains temporal_rs native internal slots.
/// This preserves the library's calendar and nanosecond precision.
#[derive(Debug, Clone)]
pub enum NativeTemporal {
    PlainDate(PlainDate),
    PlainTime(PlainTime),
    PlainDateTime(PlainDateTime),
    PlainYearMonth(PlainYearMonth),
    PlainMonthDay(PlainMonthDay),
    Instant(Instant),
    Duration(Duration),
    ZonedDateTime(ZonedDateTime),
}

impl NativeTemporal {
    /// ECMAScript Duration slots hold integral Numbers, not arbitrary-precision
    /// integers. Round each component independently at object creation, so
    /// subsequent arithmetic and formatting observe the same values as getters.
    /// Other Temporal types retain exact native slots (notably epoch nanoseconds).
    pub fn into_js_duration_slots(self) -> Result<Self,String> {
        let Self::Duration(d)=self else{return Ok(self);};
        let ms=d.milliseconds();let us=d.microseconds();let ns=d.nanoseconds();
        let r_ms=ms as f64 as i64;let r_us=us as f64 as i128;let r_ns=ns as f64 as i128;
        // All other components are bounded below 2^53 by IsValidDuration.
        if (ms,us,ns)==(r_ms,r_us,r_ns){return Ok(Self::Duration(d));}
        Duration::new(d.years(),d.months(),d.weeks(),d.days(),d.hours(),d.minutes(),d.seconds(),r_ms,r_us,r_ns)
            .map(Self::Duration).map_err(|e|format!("RangeError: {e}"))
    }
    pub fn constructor_name(&self) -> &'static str {
        match self {
            Self::PlainDate(_) => "PlainDate",
            Self::PlainTime(_) => "PlainTime",
            Self::PlainDateTime(_) => "PlainDateTime",
            Self::PlainYearMonth(_) => "PlainYearMonth",
            Self::PlainMonthDay(_) => "PlainMonthDay",
            Self::Instant(_) => "Instant",
            Self::Duration(_) => "Duration",
            Self::ZonedDateTime(_) => "ZonedDateTime",
        }
    }

    /// Lossless IXDTF internal-slot serialization for non-ISO calendar objects.
    /// The engine serializes using ISO coordinates and a calendar annotation.
    pub fn calendar_slot_text(&self) -> Option<String> {
        use temporal_rs::options::DisplayCalendar;
        match self {
            Self::PlainDate(d)=>Some(d.to_ixdtf_string(DisplayCalendar::Always)),
            Self::PlainDateTime(d)=>d.to_ixdtf_string(Default::default(),DisplayCalendar::Always).ok(),
            Self::PlainYearMonth(d)=>Some(d.to_ixdtf_string(DisplayCalendar::Always)),
            Self::PlainMonthDay(d)=>Some(d.to_ixdtf_string(DisplayCalendar::Always)),
            _=>None,
        }
    }

    /// Numeric read-only Temporal properties. The JS layer converts them to
    /// `Number`, except epochNanoseconds, which MUST be exposed as `BigInt`.
    /// Unknown properties return None (not a missing-property error).
    pub fn numeric_property(&self, property: &str) -> Option<i128> {
        match self {
            Self::PlainDate(d) => match property {
                "year" => Some(i128::from(d.year())),
                "month" => Some(i128::from(d.month())),
                "day" => Some(i128::from(d.day())),
                "dayOfWeek" => Some(i128::from(d.day_of_week())),
                "dayOfYear" => Some(i128::from(d.day_of_year())),
                "daysInMonth" => Some(i128::from(d.days_in_month())),
                "daysInYear" => Some(i128::from(d.days_in_year())),
                "monthsInYear" => Some(i128::from(d.months_in_year())),
                "daysInWeek" => Some(i128::from(d.days_in_week())),
                "weekOfYear" => d.week_of_year().map(i128::from),
                "yearOfWeek" => d.year_of_week().map(i128::from),
                "eraYear" => d.era_year().map(i128::from),
                _ => None,
            },
            Self::PlainTime(t) => match property {
                "hour" => Some(i128::from(t.hour())),
                "minute" => Some(i128::from(t.minute())),
                "second" => Some(i128::from(t.second())),
                "millisecond" => Some(i128::from(t.millisecond())),
                "microsecond" => Some(i128::from(t.microsecond())),
                "nanosecond" => Some(i128::from(t.nanosecond())),
                _ => None,
            },
            Self::PlainDateTime(d) => match property {
                "year" => Some(i128::from(d.year())),
                "month" => Some(i128::from(d.month())),
                "day" => Some(i128::from(d.day())),
                "hour" => Some(i128::from(d.hour())),
                "minute" => Some(i128::from(d.minute())),
                "second" => Some(i128::from(d.second())),
                "millisecond" => Some(i128::from(d.millisecond())),
                "microsecond" => Some(i128::from(d.microsecond())),
                "nanosecond" => Some(i128::from(d.nanosecond())),
                "dayOfWeek" => Some(i128::from(d.day_of_week())),
                "dayOfYear" => Some(i128::from(d.day_of_year())),
                "daysInWeek" => Some(i128::from(d.days_in_week())),
                "weekOfYear" => d.week_of_year().map(i128::from),
                "yearOfWeek" => d.year_of_week().map(i128::from),
                "daysInMonth" => Some(i128::from(d.days_in_month())),
                "daysInYear" => Some(i128::from(d.days_in_year())),
                "monthsInYear" => Some(i128::from(d.months_in_year())),
                "eraYear" => d.era_year().map(i128::from),
                _ => None,
            },
            Self::PlainYearMonth(d) => match property {
                "year" => Some(i128::from(d.year())),
                "month" => Some(i128::from(d.month())),
                "daysInMonth" => Some(i128::from(d.days_in_month())),
                "daysInYear" => Some(i128::from(d.days_in_year())),
                "monthsInYear" => Some(i128::from(d.months_in_year())),
                "eraYear" => d.era_year().map(i128::from),
                _ => None,
            },
            Self::PlainMonthDay(d) => match property {
                "day" => Some(i128::from(d.day())),
                _ => None,
            },
            Self::Instant(d) => match property {
                "epochNanoseconds" => Some(d.as_i128()),
                "epochMilliseconds" => Some(d.as_i128().div_euclid(1_000_000)),
                _ => None,
            },
            Self::Duration(d) => match property {
                "sign" => Some(d.sign() as i8 as i128),
                "years" => Some(i128::from(d.years())),
                "months" => Some(i128::from(d.months())),
                "weeks" => Some(i128::from(d.weeks())),
                "days" => Some(i128::from(d.days())),
                "hours" => Some(i128::from(d.hours())),
                "minutes" => Some(i128::from(d.minutes())),
                "seconds" => Some(i128::from(d.seconds())),
                "milliseconds" => Some(i128::from(d.milliseconds())),
                "microseconds" => Some(i128::from(d.microseconds())),
                "nanoseconds" => Some(i128::from(d.nanoseconds())),
                _ => None,
            },
            Self::ZonedDateTime(z) => match property {
                "year" => Some(i128::from(z.year())),
                "month" => Some(i128::from(z.month())),
                "day" => Some(i128::from(z.day())),
                "hour" => Some(i128::from(z.hour())),
                "minute" => Some(i128::from(z.minute())),
                "second" => Some(i128::from(z.second())),
                "millisecond" => Some(i128::from(z.millisecond())),
                "microsecond" => Some(i128::from(z.microsecond())),
                "nanosecond" => Some(i128::from(z.nanosecond())),
                "epochMilliseconds" => Some(i128::from(z.epoch_milliseconds())),
                "dayOfWeek" => Some(i128::from(z.day_of_week())),
                "dayOfYear" => Some(i128::from(z.day_of_year())),
                "daysInMonth" => Some(i128::from(z.days_in_month())),
                "daysInYear" => Some(i128::from(z.days_in_year())),
                "monthsInYear" => Some(i128::from(z.months_in_year())),
                "daysInWeek" => Some(i128::from(z.days_in_week())),
                "weekOfYear" => z.week_of_year().map(i128::from),
                "yearOfWeek" => z.year_of_week().map(i128::from),
                "offsetNanoseconds" => Some(i128::from(z.offset_nanoseconds())),
                "eraYear" => z.era_year().map(i128::from),
                _ => None,
            },
        }
    }

    /// Boolean Temporal accessors are internal-slot properties, not numbers.
    pub fn boolean_property(&self, property: &str) -> Option<bool> {
        match (self,property) {
            (Self::PlainDate(d),"inLeapYear")=>Some(d.in_leap_year()),
            (Self::PlainDateTime(d),"inLeapYear")=>Some(d.in_leap_year()),
            (Self::PlainYearMonth(d),"inLeapYear")=>Some(d.in_leap_year()),
            (Self::Duration(d),"blank")=>Some(d.is_zero()),
            (Self::ZonedDateTime(d),"inLeapYear")=>Some(d.in_leap_year()),
            _=>None,
        }
    }

    pub fn text_property(&self, property: &str) -> Option<String> {
        match (self, property) {
            (Self::PlainDate(d), "calendarId") => Some(d.calendar().identifier().to_owned()),
            (Self::PlainDateTime(d), "calendarId") => Some(d.calendar().identifier().to_owned()),
            (Self::PlainYearMonth(d), "calendarId") => Some(d.calendar().identifier().to_owned()),
            (Self::PlainMonthDay(d), "calendarId") => Some(d.calendar().identifier().to_owned()),
            (Self::PlainDate(d), "monthCode") => Some(d.month_code().as_str().to_owned()),
            (Self::PlainDateTime(d), "monthCode") => Some(d.month_code().as_str().to_owned()),
            (Self::PlainYearMonth(d), "monthCode") => Some(d.month_code().as_str().to_owned()),
            (Self::PlainMonthDay(d), "monthCode") => Some(d.month_code().as_str().to_owned()),
            (Self::ZonedDateTime(z), "calendarId") => Some(z.calendar().identifier().to_owned()),
            (Self::ZonedDateTime(z), "monthCode") => Some(z.month_code().as_str().to_owned()),
            (Self::ZonedDateTime(z), "timeZoneId") => z.time_zone().identifier().ok(),
            (Self::ZonedDateTime(z), "offset") => Some(z.offset()),
            (Self::PlainDate(d), "era") => d.era().map(|e|e.as_str().to_owned()),
            (Self::PlainDateTime(d), "era") => d.era().map(|e|e.as_str().to_owned()),
            (Self::PlainYearMonth(d), "era") => d.era().map(|e|e.as_str().to_owned()),
            (Self::ZonedDateTime(z), "era") => z.era().map(|e|e.as_str().to_owned()),
            _ => None,
        }
    }

    pub fn add_duration(&self, duration: &Duration) -> Result<Self, String> {
        let map_err = |e: temporal_rs::TemporalError| e.to_string();
        match self {
            Self::PlainDate(d) => d.add(duration, None).map(Self::PlainDate).map_err(map_err),
            Self::PlainTime(t) => t.add(duration).map(Self::PlainTime).map_err(map_err),
            Self::PlainDateTime(d) => d.add(duration, None).map(Self::PlainDateTime).map_err(map_err),
            Self::Duration(d) => d.add(duration).map(Self::Duration).map_err(map_err),
            _ => Err("TypeError: Temporal duration addition requires an appropriate receiver".into()),
        }
    }

    pub fn compare_iso(&self, other: &Self) -> Result<Ordering, String> {
        match (self, other) {
            (Self::PlainDate(a), Self::PlainDate(b)) => Ok(a.compare_iso(b)),
            (Self::PlainDateTime(a), Self::PlainDateTime(b)) => Ok(a.compare_iso(b)),
            (Self::Instant(a), Self::Instant(b)) => Ok(a.as_i128().cmp(&b.as_i128())),
            _ => Err("TypeError: incompatible Temporal comparison operands".into()),
        }
    }
}


impl NativeTemporal {
    pub fn difference(
        &self,
        other: &Self,
        since: bool,
    ) -> Result<Self, String> {
        use temporal_rs::options::DifferenceSettings;

        let settings = DifferenceSettings::default();

        let result = match (self, other) {
            (Self::PlainDate(a), Self::PlainDate(b)) => {
                if since { a.since(b, settings) }
                else { a.until(b, settings) }
            }
            (Self::PlainTime(a), Self::PlainTime(b)) => {
                if since { a.since(b, settings) }
                else { a.until(b, settings) }
            }
            (Self::PlainDateTime(a), Self::PlainDateTime(b)) => {
                if since { a.since(b, settings) }
                else { a.until(b, settings) }
            }
            (Self::PlainYearMonth(a), Self::PlainYearMonth(b)) => {
                if since { a.since(b, settings) }
                else { a.until(b, settings) }
            }
            _ => {
                return Err(
                    "TypeError: incompatible Temporal difference operands"
                        .into()
                );
            }
        };

        result
            .map(Self::Duration)
            .map_err(|e| e.to_string())
    }
}


/// Temporal ISO string parsing accepts a leap second (`:60`) and interprets
/// it as the final second (`:59`) of the minute. This applies to ISO string
/// inputs only; property-bag `second: 60` obeys overflow:constrain/reject.
/// The downstream temporal_rs parser still validates all other components.
fn temporal_normalize_iso_leap_second(text: &str) -> std::borrow::Cow<'_, str> {
    let bytes=text.as_bytes();
    let start=bytes.iter().position(|c|matches!(*c,b'T'|b't'|b' '))
        .map(|i|i+1).unwrap_or(0);
    let Some(part)=bytes.get(start..start.saturating_add(8)) else{
        return std::borrow::Cow::Borrowed(text);
    };
    if part[0].is_ascii_digit() && part[1].is_ascii_digit() && part[2]==b':' &&
        part[3].is_ascii_digit() && part[4].is_ascii_digit() && part[5]==b':' &&
        part[6]==b'6' && part[7]==b'0' {
        let mut result=bytes.to_vec();
        result[start+6]=b'5';result[start+7]=b'9';
        // Replacing ASCII digits never invalidates UTF-8.
        return std::borrow::Cow::Owned(String::from_utf8(result)
            .expect("temporal leap-second normalization preserves UTF-8"));
    }
    std::borrow::Cow::Borrowed(text)
}

impl NativeTemporal {
    pub fn parse_external(name: &str, text: &str) -> Result<Self, String> {
        let input=if name=="Duration"{
            std::borrow::Cow::Borrowed(text)
        }else{temporal_normalize_iso_leap_second(text)};
        let text=input.as_ref();
        let bad = |e: temporal_rs::TemporalError| match e.kind() {
            temporal_rs::error::ErrorKind::Syntax=>format!("RangeError: {}",e.into_message()),
            _=>e.to_string(),
        };
        Ok(match name {
            "PlainDate" => Self::PlainDate(PlainDate::from_str(text).map_err(bad)?),
            "PlainTime" => Self::PlainTime(PlainTime::from_str(text).map_err(bad)?),
            "PlainDateTime" => Self::PlainDateTime(PlainDateTime::from_str(text).map_err(bad)?),
            "PlainYearMonth" => Self::PlainYearMonth(PlainYearMonth::from_str(text).map_err(bad)?),
            "PlainMonthDay" => Self::PlainMonthDay(PlainMonthDay::from_str(text).map_err(bad)?),
            "Duration" => Self::Duration(Duration::from_str(text).map_err(bad)?),
            "Instant" => Self::Instant(Instant::from_str(text).map_err(bad)?),
            "ZonedDateTime" => Self::ZonedDateTime(ZonedDateTime::from_utf8(
                text.as_bytes(), temporal_rs::options::Disambiguation::Compatible,
                temporal_rs::options::OffsetDisambiguation::Reject,
            ).map_err(bad)?),
            _ => return Err("TypeError: unsupported Temporal string conversion".into()),
        })
    }

    pub fn difference_with_settings(&self, other: &Self, since: bool,
        settings: temporal_rs::options::DifferenceSettings) -> Result<Self,String> {
        let result = match (self,other) {
            (Self::PlainDate(a),Self::PlainDate(b)) => if since { a.since(b,settings) } else { a.until(b,settings) },
            (Self::PlainTime(a),Self::PlainTime(b)) => if since { a.since(b,settings) } else { a.until(b,settings) },
            (Self::PlainDateTime(a),Self::PlainDateTime(b)) => if since { a.since(b,settings) } else { a.until(b,settings) },
            (Self::PlainYearMonth(a),Self::PlainYearMonth(b)) => if since { a.since(b,settings) } else { a.until(b,settings) },
            (Self::Instant(a),Self::Instant(b)) => if since { a.since(b,settings) } else { a.until(b,settings) },
            (Self::ZonedDateTime(a),Self::ZonedDateTime(b)) => if since { a.since(b,settings) } else { a.until(b,settings) },
            _ => return Err("TypeError: incompatible Temporal difference operands".into()),
        };
        result.map(Self::Duration).map_err(|e| e.to_string())
    }

    pub fn native_add_sub(&self, duration: &Duration, subtract: bool) -> Result<Self,String> {
        self.native_add_sub_with_overflow(duration,subtract,None)
    }

    pub fn native_add_sub_with_overflow(&self,duration:&Duration,subtract:bool,
        overflow:Option<Overflow>) -> Result<Self,String> {
        let resolved=overflow.unwrap_or(Overflow::Constrain);
        let bad = |e: temporal_rs::TemporalError| e.to_string();
        match self {
            Self::PlainTime(a) => if subtract {
                a.subtract(duration).map(Self::PlainTime).map_err(bad)
            } else {
                a.add(duration).map(Self::PlainTime).map_err(bad)
            },
            Self::Duration(a) => if subtract {
                a.subtract(duration).map(Self::Duration).map_err(bad)
            } else {
                a.add(duration).map(Self::Duration).map_err(bad)
            },
            Self::PlainDate(a) => if subtract {
                a.subtract(duration,Some(resolved)).map(Self::PlainDate).map_err(bad)
            } else {
                a.add(duration,Some(resolved)).map(Self::PlainDate).map_err(bad)
            },
            Self::PlainDateTime(a) => if subtract {
                a.subtract(duration,Some(resolved)).map(Self::PlainDateTime).map_err(bad)
            } else {
                a.add(duration,Some(resolved)).map(Self::PlainDateTime).map_err(bad)
            },
            Self::PlainYearMonth(a) => if subtract {
                a.subtract(duration, resolved).map(Self::PlainYearMonth).map_err(bad)
            } else {
                a.add(duration, resolved).map(Self::PlainYearMonth).map_err(bad)
            },
            Self::Instant(a) => if subtract {
                a.subtract(duration).map(Self::Instant).map_err(bad)
            } else {
                a.add(duration).map(Self::Instant).map_err(bad)
            },
            Self::ZonedDateTime(a) => if subtract {
                a.subtract(duration,Some(resolved)).map(Self::ZonedDateTime).map_err(bad)
            } else {
                a.add(duration,Some(resolved)).map(Self::ZonedDateTime).map_err(bad)
            },
            _ => Err("TypeError: incompatible Temporal arithmetic receiver".into()),
        }
    }
}

/// ECMA-262 observable name/length of Temporal native functions.
#[inline]
pub fn function_metadata(method: &str) -> Option<(String,u32)> {
    if let Some(rest)=method.strip_prefix("TemporalGetter.") {
        let (_,key)=rest.split_once('.')?;
        return Some((format!("get {key}"),0));
    }
    let rest=method.strip_prefix("Temporal.")?;
    let (name,operation)=match rest.split_once('.') {
        Some((name,op))=>(name,Some(op)),
        None=>(rest,None),
    };
    if !matches!(name,"PlainDate"|"PlainTime"|"PlainDateTime"|"PlainYearMonth"|
        "PlainMonthDay"|"Instant"|"Duration"|"ZonedDateTime"|"Now") {
        return None;
    }
    let Some(op)=operation else {
        let n=match name {
            "PlainDate"|"PlainDateTime"=>3,
            "PlainYearMonth"|"PlainMonthDay"|"ZonedDateTime"=>2,
            "PlainTime"|"Duration"=>0,
            "Instant"=>1,
            _=>return None,
        };
        return Some((name.to_owned(),n));
    };
    if name=="Now" {return Some((op.to_owned(),0));}
    let n=match op {
        "compare"=>2,
        "from"|"fromEpochMilliseconds"|"fromEpochNanoseconds"=>1,
        "abs"|"negated"|"toString"|"toJSON"|"toLocaleString"|"valueOf"|
        "startOfDay"|"toInstant"|"toPlainTime"|"toPlainDateTime"|"toPlainYearMonth"|
        "toPlainMonthDay"|"withPlainTime"=>0,
        "toPlainDate" if matches!(name,"PlainDateTime"|"ZonedDateTime")=>0,
        "toPlainDate"|"toZonedDateTimeISO"|"getTimeZoneTransition"=>1,
        _=>1,
    };
    Some((op.to_owned(),n))
}

pub fn prototype_fields(typ: &str) -> Option<(&'static [&'static str],&'static [&'static str])> {
    let (getters,methods):(&[&str],&[&str])=match typ {
        "PlainDate"=>(
            &["calendarId","era","eraYear","year","month","monthCode","day","dayOfWeek",
              "dayOfYear","weekOfYear","yearOfWeek","daysInWeek","daysInMonth",
              "daysInYear","monthsInYear","inLeapYear"],
            &["add","subtract","with","withCalendar","until","since","equals",
              "toPlainDateTime","toPlainYearMonth","toPlainMonthDay","toZonedDateTime",
              "toString","toJSON","toLocaleString","valueOf"]),
        "PlainTime"=>(
            &["hour","minute","second","millisecond","microsecond","nanosecond"],
            &["add","subtract","with","until","since","equals","round",
              "toString","toJSON","toLocaleString","valueOf"]),
        "PlainDateTime"=>(
            &["calendarId","era","eraYear","year","month","monthCode","day",
              "hour","minute","second","millisecond","microsecond","nanosecond",
              "dayOfWeek","dayOfYear","weekOfYear","yearOfWeek","daysInWeek","daysInMonth",
              "daysInYear","monthsInYear","inLeapYear"],
            &["add","subtract","with","withPlainTime","withCalendar",
              "until","since","equals","round","toPlainDate","toPlainTime",
              "toZonedDateTime","toString","toJSON","toLocaleString","valueOf"]),
        "PlainYearMonth"=>(
            &["calendarId","era","eraYear","year","month","monthCode",
              "daysInMonth","daysInYear","monthsInYear","inLeapYear"],
            &["add","subtract","with","until","since","equals","toPlainDate",
              "toString","toJSON","toLocaleString","valueOf"]),
        "PlainMonthDay"=>(
            &["calendarId","monthCode","day"],
            &["with","equals","toPlainDate","toString","toJSON","toLocaleString","valueOf"]),
        "Duration"=>(
            &["sign","blank","years","months","weeks","days","hours","minutes",
              "seconds","milliseconds","microseconds","nanoseconds"],
            &["add","subtract","with","negated","abs","round","total",
              "toString","toJSON","toLocaleString","valueOf"]),
        "Instant"=>(
            &["epochMilliseconds","epochNanoseconds"],
            &["add","subtract","until","since","equals","round",
              "toZonedDateTimeISO","toString","toJSON","toLocaleString","valueOf"]),
        "ZonedDateTime"=>(
            &["epochMilliseconds","epochNanoseconds","calendarId","timeZoneId","offset",
              "offsetNanoseconds","year","month","monthCode","day","hour","minute","second",
              "millisecond","microsecond","nanosecond","era","eraYear","dayOfWeek",
              "dayOfYear","weekOfYear","yearOfWeek","daysInWeek","daysInMonth",
              "daysInYear","monthsInYear","inLeapYear","hoursInDay"],
            &["with","withPlainTime","withTimeZone","withCalendar",
              "add","subtract","until","since","equals","round","startOfDay",
              "toPlainDate","toPlainTime","toPlainDateTime","toInstant",
              "getTimeZoneTransition","toString","toJSON","toLocaleString","valueOf"]),
        _=>return None,
    };
    Some((getters,methods))
}
pub fn prototype_field_kind(typ:&str,field:&str)->Option<bool> {
    let (getters,methods)=prototype_fields(typ)?;
    if getters.contains(&field){Some(true)}
    else if methods.contains(&field){Some(false)}
    else{None}
}

pub fn extension_method(typ: &str, operation: &str) -> bool {
    match typ {
        "PlainDate" => matches!(operation,"toZonedDateTime" | "with" | "toPlainDateTime" | "toPlainYearMonth" | "toPlainMonthDay"),
        "PlainTime" => matches!(operation,"with" | "round"),
        "PlainDateTime" => matches!(operation,"toZonedDateTime" | "with" | "round" | "toPlainDate" | "toPlainTime" | "withPlainDate" | "withPlainTime"),
        "PlainYearMonth" => matches!(operation,"with" | "add" | "subtract" | "toPlainDate"),
        "PlainMonthDay" => matches!(operation,"with" | "equals" | "toPlainDate"),
        "Duration" => matches!(operation,"abs" | "negated" | "round" | "total"),
        "Instant" => matches!(operation,"add" | "subtract" | "round" | "until" | "since" | "equals" | "toString" | "toJSON" | "toLocaleString" | "toZonedDateTimeISO"),
        "Now" => matches!(operation,"instant" | "timeZoneId" | "zonedDateTimeISO" | "plainDateISO" | "plainDateTimeISO" | "plainTimeISO"),
        "ZonedDateTime" => matches!(operation,"getTimeZoneTransition" | "with" | "from" | "toString" | "toJSON" | "toInstant" | "toPlainDate" | "toPlainTime" | "toPlainDateTime" | "startOfDay" | "withTimeZone" | "withCalendar" | "withPlainTime" | "add" | "subtract" | "round" | "until" | "since" | "compare" | "equals"),
        _ => false,
    }
}

pub fn external_unit(s: &str) -> Result<temporal_rs::options::Unit,String> {
    use temporal_rs::options::Unit;
    match s {
        "auto" => Ok(Unit::Auto),
        "year" | "years" => Ok(Unit::Year),
        "month" | "months" => Ok(Unit::Month),
        "week" | "weeks" => Ok(Unit::Week),
        "day" | "days" => Ok(Unit::Day),
        "hour" | "hours" => Ok(Unit::Hour),
        "minute" | "minutes" => Ok(Unit::Minute),
        "second" | "seconds" => Ok(Unit::Second),
        "millisecond" | "milliseconds" => Ok(Unit::Millisecond),
        "microsecond" | "microseconds" => Ok(Unit::Microsecond),
        "nanosecond" | "nanoseconds" => Ok(Unit::Nanosecond),
        _ => Err("RangeError: invalid Temporal unit".into()),
    }
}

fn integer(args: &[NativeArg], index: usize, default: Option<i128>) -> Result<i128, String> {
    match args.get(index) {
        Some(NativeArg::Integer(n)) => Ok(*n),
        // Missing required numeric constructor arguments undergo ToNumber
        // (undefined → NaN), then ToIntegerIfIntegral rejects the NaN with
        // RangeError. BigInt/time-zone missing conversion is handled before
        // this bridge and keeps its distinct TypeError semantics.
        None | Some(NativeArg::Missing) => default.ok_or_else(|| format!("RangeError: Temporal argument {index} must be a finite integral number")),
        Some(NativeArg::Text(_)) => Err(format!("TypeError: Temporal argument {index} must be coerced to integer first")),
    }
}

fn i32_arg(args: &[NativeArg], index: usize, default: Option<i128>) -> Result<i32, String> {
    i32::try_from(integer(args, index, default)?).map_err(|_| format!("RangeError: Temporal argument {index} exceeds i32 range"))
}

fn u8_arg(args: &[NativeArg], index: usize, default: Option<i128>) -> Result<u8, String> {
    u8::try_from(integer(args, index, default)?).map_err(|_| format!("RangeError: Temporal argument {index} exceeds u8 range"))
}

fn u16_arg(args: &[NativeArg], index: usize, default: Option<i128>) -> Result<u16, String> {
    u16::try_from(integer(args, index, default)?).map_err(|_| format!("RangeError: Temporal argument {index} exceeds u16 range"))
}

fn i64_arg(args: &[NativeArg], index: usize, default: Option<i128>) -> Result<i64, String> {
    i64::try_from(integer(args, index, default)?).map_err(|_| format!("RangeError: Temporal argument {index} exceeds i64 range"))
}

fn text_arg<'a>(args: &'a [NativeArg], index: usize, default: Option<&'a str>) -> Result<&'a str, String> {
    match args.get(index) {
        Some(NativeArg::Text(s)) => Ok(s),
        None | Some(NativeArg::Missing) => default.ok_or_else(|| format!("TypeError: Temporal string argument {index} is required")),
        Some(NativeArg::Integer(_)) => Err(format!("TypeError: Temporal argument {index} must be coerced to string first")),
    }
}

/// Native construction of all eight Temporal value types.
///
/// NativeArg inputs are ALREADY coerced by JX's JS binding layer. This is an
/// important design boundary: ECMAScript conversion side effects, BigInt-only
/// arguments, and missing-vs-undefined rules MUST be handled there.
pub fn construct_native(name: &str, args: &[NativeArg]) -> Result<NativeTemporal, String> {
    let range_err = |e: temporal_rs::TemporalError| e.to_string();
    match name {
        "PlainDate" => {
            let calendar = Calendar::try_from_utf8(text_arg(args,3,Some("iso8601"))?.as_bytes())
                .map_err(range_err)?;
            let d = PlainDate::try_new(
                i32_arg(args, 0, None)?, u8_arg(args, 1, None)?, u8_arg(args, 2, None)?,calendar,
            ).map_err(range_err)?;
            Ok(NativeTemporal::PlainDate(d))
        }
        "PlainTime" => {
            let t = PlainTime::try_new(
                u8_arg(args, 0, Some(0))?, u8_arg(args, 1, Some(0))?,
                u8_arg(args, 2, Some(0))?, u16_arg(args, 3, Some(0))?,
                u16_arg(args, 4, Some(0))?, u16_arg(args, 5, Some(0))?,
            ).map_err(range_err)?;
            Ok(NativeTemporal::PlainTime(t))
        }
        "PlainDateTime" => {
            let calendar = Calendar::try_from_utf8(text_arg(args,9,Some("iso8601"))?.as_bytes())
                .map_err(range_err)?;
            let d = PlainDateTime::try_new(
                i32_arg(args, 0, None)?, u8_arg(args, 1, None)?, u8_arg(args, 2, None)?,
                u8_arg(args, 3, Some(0))?, u8_arg(args, 4, Some(0))?,
                u8_arg(args, 5, Some(0))?, u16_arg(args, 6, Some(0))?,
                u16_arg(args, 7, Some(0))?, u16_arg(args, 8, Some(0))?,calendar,
            ).map_err(range_err)?;
            Ok(NativeTemporal::PlainDateTime(d))
        }
        "PlainYearMonth" => {
            // Derive from the ISO date to avoid duplicating calendar algorithms.
            let calendar=Calendar::try_from_utf8(text_arg(args,2,Some("iso8601"))?.as_bytes())
                .map_err(range_err)?;
            let d=PlainYearMonth::try_new(
                i32_arg(args,0,None)?,u8_arg(args,1,None)?,
                Some(u8_arg(args,3,Some(1))?),calendar,
            ).map_err(range_err)?;
            Ok(NativeTemporal::PlainYearMonth(d))
        }
        "PlainMonthDay" => {
            let d = PlainMonthDay::new_with_overflow(
                u8_arg(args, 0, None)?, u8_arg(args, 1, None)?,
                Calendar::try_from_utf8(text_arg(args,2,Some("iso8601"))?.as_bytes()).map_err(range_err)?,
                Overflow::Reject, Some(i32_arg(args, 3, Some(1972))?),
            ).map_err(range_err)?;
            Ok(NativeTemporal::PlainMonthDay(d))
        }
        "Instant" => {
            let n = integer(args, 0, None)?;
            Ok(NativeTemporal::Instant(Instant::try_new(n).map_err(range_err)?))
        }
        "Duration" => {
            let d = Duration::new(
                i64_arg(args, 0, Some(0))?, i64_arg(args, 1, Some(0))?,
                i64_arg(args, 2, Some(0))?, i64_arg(args, 3, Some(0))?,
                i64_arg(args, 4, Some(0))?, i64_arg(args, 5, Some(0))?,
                i64_arg(args, 6, Some(0))?, i64_arg(args, 7, Some(0))?,
                integer(args, 8, Some(0))?, integer(args, 9, Some(0))?,
            ).map_err(range_err)?;
            Ok(NativeTemporal::Duration(d))
        }
        "ZonedDateTime" => {
            let epoch_ns = integer(args, 0, None)?;
            let zone = TimeZone::try_from_str(text_arg(args, 1, None)?)
                .map_err(range_err)?;
            let calendar_name = text_arg(args, 2, Some("iso8601"))?;
            let calendar = Calendar::try_from_utf8(calendar_name.as_bytes())
                .map_err(range_err)?;
            let z = ZonedDateTime::try_new(epoch_ns, zone, calendar).map_err(range_err)?;
            Ok(NativeTemporal::ZonedDateTime(z))
        }
        _ => Err(format!("TypeError: Unknown Temporal native type: {name}")),
    }
}

/// Convenience for the previous JX native module API; preserves existing tests.
pub fn iso_date_parts(year: i32, month: u8, day: u8) -> Result<(i32, u8, u8), String> {
    let d = PlainDate::try_new_iso(year, month, day).map_err(|e| e.to_string())?;
    Ok((d.year(), d.month(), d.day()))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ints(xs: &[i64]) -> Vec<NativeArg> { xs.iter().copied().map(NativeArg::from).collect() }

    #[test]
    fn valid_leap_date() { assert_eq!(iso_date_parts(2024, 2, 29).unwrap(), (2024, 2, 29)); }

    #[test]
    fn invalid_leap_date() { assert!(iso_date_parts(2025, 2, 29).is_err()); }

    #[test]
    fn construct_plain_date() {
        let d = construct_native("PlainDate", &ints(&[2024, 2, 29])).unwrap();
        assert_eq!(d.numeric_property("year"), Some(2024));
        assert_eq!(d.numeric_property("day"), Some(29));
        assert_eq!(d.text_property("calendarId").as_deref(), Some("iso8601"));
    }

    #[test]
    fn construct_plain_time() {
        let t = construct_native("PlainTime", &ints(&[12, 30, 5, 4, 3, 2])).unwrap();
        assert_eq!(t.numeric_property("microsecond"), Some(3));
    }

    #[test]
    fn construct_plain_datetime() {
        let d = construct_native("PlainDateTime", &ints(&[2024, 2, 29, 12])).unwrap();
        assert_eq!(d.numeric_property("hour"), Some(12));
    }

    #[test]
    fn construct_plain_year_month() {
        let d = construct_native("PlainYearMonth", &ints(&[2024, 2])).unwrap();
        assert_eq!(d.numeric_property("month"), Some(2));
    }

    #[test]
    fn construct_plain_month_day() {
        let d = construct_native("PlainMonthDay", &ints(&[2, 29])).unwrap();
        assert_eq!(d.numeric_property("day"), Some(29));
    }

    #[test]
    fn construct_instant() {
        let d = construct_native("Instant", &ints(&[1_000_000])).unwrap();
        assert_eq!(d.numeric_property("epochNanoseconds"), Some(1_000_000));
    }

    #[test]
    fn construct_duration() {
        let d = construct_native("Duration", &ints(&[0, 0, 0, 3, 4])).unwrap();
        assert_eq!(d.numeric_property("days"), Some(3));
        assert_eq!(d.numeric_property("hours"), Some(4));
    }

    #[test]
    fn reject_invalid_range() {
        assert!(construct_native("PlainDate", &ints(&[2025, 2, 29])).is_err());
        assert!(construct_native("PlainTime", &ints(&[24])).is_err());
    }

    #[test]
    fn compare_native_dates() {
        let a = construct_native("PlainDate", &ints(&[2024, 2, 28])).unwrap();
        let b = construct_native("PlainDate", &ints(&[2024, 2, 29])).unwrap();
        assert_eq!(a.compare_iso(&b).unwrap(), Ordering::Less);
    }

    #[test]
    fn date_add_month() {
        let a = construct_native("PlainDate", &ints(&[2024, 1, 31])).unwrap();
        let duration = Duration::from_str("P1M").unwrap();
        let b = a.add_duration(&duration).unwrap();
        assert_eq!(b.numeric_property("month"), Some(2));
        assert_eq!(b.numeric_property("day"), Some(29));
    }
}

/// Shared prepared Instant formatting options. JS backends perform each
/// observable read/conversion before accepting it, then format once.
#[derive(Clone,Debug,Default)]
pub struct InstantFormat {
    precision:temporal_rs::parsers::Precision,
    rounding_mode:Option<temporal_rs::options::RoundingMode>,
    smallest_unit:Option<temporal_rs::options::Unit>,
    timezone:Option<TimeZone>,
}
impl InstantFormat {
    pub const KEYS:[&'static str;4]=["fractionalSecondDigits","roundingMode","smallestUnit","timeZone"];
    pub fn fraction(&mut self,n:f64)->Result<(),String>{
        if !n.is_finite()||n<0.0||n>=10.0{return Err("RangeError: invalid fractionalSecondDigits".into());}
        self.precision=temporal_rs::parsers::Precision::Digit(n.floor() as u8);Ok(())
    }
    pub fn text(&mut self,field:usize,s:&str)->Result<(),String>{
        match field{
            0 if s=="auto"=>self.precision=temporal_rs::parsers::Precision::Auto,
            0=>return Err("RangeError: invalid fractionalSecondDigits".into()),
            1=>self.rounding_mode=Some(s.parse().map_err(|e|format!("RangeError: {e}"))?),
            2=>self.smallest_unit=Some(external_unit(s)?),
            _=>return Err("InternalError: invalid Instant formatting option".into()),
        }
        Ok(())
    }
    pub fn zone(&mut self,z:TimeZone){self.timezone=Some(z);}
    pub fn finish(self,instant:Instant)->Result<String,String>{
        let mut options=temporal_rs::options::ToStringRoundingOptions::default();
        options.precision=self.precision;options.rounding_mode=self.rounding_mode;options.smallest_unit=self.smallest_unit;
        instant.to_ixdtf_string(self.timezone,options).map_err(|e|match e.kind(){
            temporal_rs::error::ErrorKind::Syntax=>format!("RangeError: {}",e.into_message()),_=>e.to_string()
        })
    }
}

/// Prepared options reused by both execution tiers. Field reads and
/// observable conversions remain in their respective guest-call adapters.
#[derive(Debug,Clone,Default)]
pub struct InstantRound {
    increment:Option<temporal_rs::options::RoundingIncrement>,
    mode:Option<temporal_rs::options::RoundingMode>,
    unit:Option<temporal_rs::options::Unit>,
}
impl InstantRound {
    pub const KEYS:[&'static str;3]=["roundingIncrement","roundingMode","smallestUnit"];
    pub fn increment(&mut self,n:f64)->Result<(),String>{
        let n=n.trunc();
        if !n.is_finite()||n<1.0||n>1_000_000_000.0{return Err("RangeError: invalid increment".into());}
        self.increment=Some(temporal_rs::options::RoundingIncrement::try_new(n as u32).map_err(|e|format!("RangeError: {e}"))?);Ok(())
    }
    pub fn text(&mut self,field:usize,s:&str)->Result<(),String>{
        match field{
            1=>self.mode=Some(s.parse().map_err(|e|format!("RangeError: {e}"))?),
            2=>self.unit=Some(external_unit(s)?),
            _=>return Err("InternalError: invalid Instant rounding option".into()),
        }Ok(())
    }
    pub fn finish(self,instant:Instant)->Result<Instant,String>{
        if self.unit.is_none(){return Err("RangeError: smallestUnit required".into());}
        let mut options=temporal_rs::options::RoundingOptions::default();
        options.increment=self.increment;options.rounding_mode=self.mode;options.smallest_unit=self.unit;
        instant.round(options).map_err(|e|format!("RangeError: {e}"))
    }
}

/// Prepared DifferenceSettings shared across reference and VM guest adapters.
#[derive(Debug,Clone,Default)]
pub struct PreparedDifference {
    largest:Option<temporal_rs::options::Unit>,
    rounding:InstantRound,
}
impl PreparedDifference {
    pub const KEYS:[&'static str;4]=["largestUnit","roundingIncrement","roundingMode","smallestUnit"];
    pub fn increment(&mut self,n:f64)->Result<(),String>{self.rounding.increment(n)}
    pub fn text(&mut self,field:usize,s:&str)->Result<(),String>{
        if field==0{self.largest=Some(external_unit(s)?);Ok(())}
        else{self.rounding.text(field-1,s)}
    }
    pub fn finish(self)->temporal_rs::options::DifferenceSettings{
        let mut settings=temporal_rs::options::DifferenceSettings::default();
        settings.largest_unit=self.largest;settings.smallest_unit=self.rounding.unit;
        settings.increment=self.rounding.increment;settings.rounding_mode=self.rounding.mode;
        settings
    }
}

pub const DURATION_FIELD_ORDER:[(&str,usize);10]=[("days",3),("hours",4),("microseconds",8),("milliseconds",7),("minutes",5),("months",1),("nanoseconds",9),("seconds",6),("weeks",2),("years",0)];
pub fn duration_field_integer(n:f64)->Result<i128,String>{
    if !n.is_finite()||n.fract()!=0.0||n.abs()>=i128::MAX as f64{return Err("RangeError: invalid Duration field integer".into());}
    Ok(n as i128)
}

/// Exact ECMAScript Instant.prototype.toZonedDateTimeISO semantic conversion.
/// Guest object coercion and dispatch remain with the calling backend; both
/// interpreter and VM consume this one canonical native conversion.
pub fn instant_to_zoned_iso(instant:temporal_rs::Instant,time_zone:temporal_rs::TimeZone)->Result<NativeTemporal,String>{
    instant.to_zoned_date_time_iso(time_zone)
        .map(NativeTemporal::ZonedDateTime)
        .map_err(|e|format!("RangeError: {e}"))
}

pub fn temporal_time_zone_identifier(source:&str)->Result<temporal_rs::TimeZone,String>{
    temporal_rs::TimeZone::try_from_str(source).map_err(|e|format!("RangeError: {e}"))
}
