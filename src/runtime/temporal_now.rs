//! Staged shared extraction of reference Temporal.Now, using the existing
//! native Temporal backend. Clock injection is for deterministic verification,
//! not guest-accessible state. The existing reference host zone is UTC.
use crate::runtime::temporal::{construct_native, NativeArg, NativeTemporal};
use std::time::{SystemTime, UNIX_EPOCH};

pub const METHODS: &[&str] = &[
    "instant",
    "timeZoneId",
    "zonedDateTimeISO",
    "plainDateISO",
    "plainDateTimeISO",
    "plainTimeISO",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NowMethod {
    Instant,
    TimeZoneId,
    ZonedDateTime,
    PlainDate,
    PlainDateTime,
    PlainTime,
}
impl NowMethod {
    pub fn parse(name: &str) -> Result<Self, String> {
        Ok(match name {
            "instant" => Self::Instant,
            "timeZoneId" => Self::TimeZoneId,
            "zonedDateTimeISO" => Self::ZonedDateTime,
            "plainDateISO" => Self::PlainDate,
            "plainDateTimeISO" => Self::PlainDateTime,
            "plainTimeISO" => Self::PlainTime,
            _ => return Err("TypeError: unknown Temporal.Now method".into()),
        })
    }
    pub fn takes_zone(self) -> bool {
        !matches!(self, Self::Instant | Self::TimeZoneId)
    }
}
pub enum NowResult {
    Zone(String),
    Temporal(NativeTemporal),
}

pub fn epoch_nanoseconds(now: SystemTime) -> i128 {
    // SystemTime supports instants before 1970; preserve signed precision.
    let magnitude = |d: std::time::Duration| {
        i128::from(d.as_secs()) * 1_000_000_000 + i128::from(d.subsec_nanos())
    };
    match now.duration_since(UNIX_EPOCH) {
        Ok(d) => magnitude(d),
        Err(e) => -magnitude(e.duration()),
    }
}
pub fn evaluate_at(method: NowMethod, zone: Option<&str>, ns: i128) -> Result<NowResult, String> {
    if method == NowMethod::TimeZoneId {
        return Ok(NowResult::Zone("UTC".into()));
    }
    if method == NowMethod::Instant {
        return Ok(NowResult::Temporal(construct_native(
            "Instant",
            &[NativeArg::Integer(ns)],
        )?));
    }
    let native = construct_native(
        "ZonedDateTime",
        &[
            NativeArg::Integer(ns),
            NativeArg::Text(zone.unwrap_or("UTC").into()),
            NativeArg::Text("iso8601".into()),
        ],
    )?;
    let NativeTemporal::ZonedDateTime(z) = native else {
        return Err("InternalError: unexpected Temporal backend value".into());
    };
    Ok(NowResult::Temporal(match method {
        NowMethod::ZonedDateTime => NativeTemporal::ZonedDateTime(z),
        NowMethod::PlainDate => NativeTemporal::PlainDate(z.to_plain_date()),
        NowMethod::PlainDateTime => NativeTemporal::PlainDateTime(z.to_plain_date_time()),
        NowMethod::PlainTime => NativeTemporal::PlainTime(z.to_plain_time()),
        _ => return Err("InternalError: invalid Temporal.Now operation".into()),
    }))
}
pub fn evaluate(method: NowMethod, zone: Option<&str>) -> Result<NowResult, String> {
    evaluate_at(method, zone, epoch_nanoseconds(SystemTime::now()))
}

/// ToTemporalTimeZoneIdentifier for the string-only Now APIs.
pub fn evaluate_value(
    method: &str,
    arg: Option<&crate::runtime::value::Value>,
) -> Result<NowResult, String> {
    use crate::runtime::value::Value;
    let op = NowMethod::parse(method)?;
    let zone = if !op.takes_zone() {
        None
    } else {
        match arg {
            None | Some(Value::Undefined) => None,
            Some(Value::String(s)) => Some(s.as_str()),
            Some(Value::Utf16String(_)) => {
                return Err("RangeError: invalid time zone identifier".into())
            }
            _ => return Err("TypeError: Temporal.Now time zone must be a string".into()),
        }
    };
    evaluate(op, zone)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn native(m: NowMethod, z: Option<&str>, ns: i128) -> NativeTemporal {
        match evaluate_at(m, z, ns).unwrap() {
            NowResult::Temporal(v) => v,
            _ => panic!("expected temporal"),
        }
    }
    #[test]
    fn signed_clock_precision() {
        assert_eq!(
            epoch_nanoseconds(UNIX_EPOCH - std::time::Duration::from_nanos(1)),
            -1
        );
        assert_eq!(
            epoch_nanoseconds(UNIX_EPOCH + std::time::Duration::new(1, 23)),
            1_000_000_023
        );
        let NativeTemporal::Instant(i) = native(NowMethod::Instant, Some("invalid"), -1) else {
            panic!()
        };
        assert_eq!(i.as_i128(), -1);
    }
    #[test]
    fn utc_and_zone_date_rollover() {
        for (zone, day, hour) in [
            ("UTC", 1, 0),
            ("America/New_York", 31, 19),
            ("Asia/Kolkata", 1, 5),
        ] {
            let d = native(NowMethod::PlainDateTime, Some(zone), 0);
            assert_eq!(d.numeric_property("day"), Some(day));
            assert_eq!(d.numeric_property("hour"), Some(hour));
            let date = native(NowMethod::PlainDate, Some(zone), 0);
            assert_eq!(date.numeric_property("day"), Some(day));
            let time = native(NowMethod::PlainTime, Some(zone), 0);
            assert_eq!(time.numeric_property("hour"), Some(hour));
        }
    }
    #[test]
    fn instant_and_zoned_keep_nanoseconds() {
        let ns = 1_234_567_891;
        let NativeTemporal::ZonedDateTime(z) = native(NowMethod::ZonedDateTime, Some("UTC"), ns)
        else {
            panic!()
        };
        assert_eq!(z.to_instant().as_i128(), ns);
        let t = native(NowMethod::PlainTime, None, ns);
        assert_eq!(t.numeric_property("millisecond"), Some(234));
        assert_eq!(t.numeric_property("microsecond"), Some(567));
        assert_eq!(t.numeric_property("nanosecond"), Some(891));
    }
    #[test]
    fn invalid_zone_and_no_zone_methods() {
        assert!(evaluate_at(NowMethod::PlainDate, Some("not/a/zone"), 0).is_err());
        assert!(!NowMethod::Instant.takes_zone());
        assert!(!NowMethod::TimeZoneId.takes_zone());
        assert!(
            matches!(evaluate_at(NowMethod::TimeZoneId,Some("bad"),0).unwrap(),NowResult::Zone(s) if s=="UTC")
        );
        assert!(NowMethod::parse("bogus").is_err());
    }
    #[test]
    fn guest_zone_validation() {
        use crate::runtime::value::Value;
        assert!(matches!(
            evaluate_value("instant", Some(&Value::Null)).unwrap(),
            NowResult::Temporal(_)
        ));
        assert!(matches!(
            evaluate_value("timeZoneId", Some(&Value::Bool(true))).unwrap(),
            NowResult::Zone(_)
        ));
        for v in [
            Value::Null,
            Value::Bool(true),
            Value::Number(1.0),
            Value::Symbol(2),
        ] {
            assert!(evaluate_value("plainDateISO", Some(&v))
                .err()
                .unwrap()
                .starts_with("TypeError"));
        }
        assert!(
            evaluate_value("plainDateISO", Some(&Value::Utf16String(vec![0xd800].into())))
                .err()
                .unwrap()
                .starts_with("RangeError")
        );
        assert!(
            evaluate_value("plainDateISO", Some(&Value::String("".into())))
                .err()
                .unwrap()
                .contains("RangeError")
        );
        assert!(matches!(
            evaluate_value("plainDateISO", Some(&Value::Undefined)).unwrap(),
            NowResult::Temporal(_)
        ));
    }
}
