//! Staged extraction of the existing reference Intl.Locale option algorithm.
//! NOT registered in the runtime until both call sites can migrate together.
//! Guest property access/coercion remains with the caller, at each exact read.
//! Generic errors allow VM adapters to preserve abrupt completion identity.
use jx_ir::runtime::intl;

pub trait LocaleOptionAccess {
    type Error: From<String> + From<&'static str>;
    fn text(&mut self, name: &str) -> Result<Option<String>, Self::Error>;
    fn boolean(&mut self, name: &str) -> Result<Option<bool>, Self::Error>;
}

/// Ordered request/response interface for VM continuations. No guest values
/// or heap references are retained in this pure locale operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptionRequest {
    Text(&'static str),
    Boolean(&'static str),
}
#[derive(Debug)]
pub enum OptionValue {
    Text(Option<String>),
    Boolean(Option<bool>),
}

const REQUESTS: [OptionRequest; 11] = [
    OptionRequest::Text("language"),
    OptionRequest::Text("script"),
    OptionRequest::Text("region"),
    OptionRequest::Text("variants"),
    OptionRequest::Text("calendar"),
    OptionRequest::Text("collation"),
    OptionRequest::Text("firstDayOfWeek"),
    OptionRequest::Text("hourCycle"),
    OptionRequest::Text("caseFirst"),
    OptionRequest::Boolean("numeric"),
    OptionRequest::Text("numberingSystem"),
];

/// Owned native state; a VM adapter can suspend at every request, retain
/// the options object in its own rooted continuation, and resume once.
pub struct LocaleOptions {
    locale: icu_locale::Locale,
    long: Option<String>,
    mods: Vec<(String, String)>,
    next: usize,
    failed: bool,
}
impl LocaleOptions {
    pub fn new(tag: &str) -> Result<Self, String> {
        Ok(Self {
            locale: intl::parse(tag)?,
            long: intl::long_language(tag).map(str::to_owned),
            mods: Vec::new(),
            next: 0,
            failed: false,
        })
    }
    pub fn request(&self) -> Option<OptionRequest> {
        if self.failed {
            None
        } else {
            REQUESTS.get(self.next).copied()
        }
    }
    pub fn accept(&mut self, value: OptionValue) -> Result<(), String> {
        let result = self.apply(value);
        if result.is_ok() {
            self.next += 1;
        } else {
            self.failed = true;
        }
        result
    }
    fn apply(&mut self, value: OptionValue) -> Result<(), String> {
        match (self.request(), value) {
            (Some(OptionRequest::Boolean("numeric")), OptionValue::Boolean(v)) => {
                if let Some(v) = v {
                    self.mods.push(("kn".into(), v.to_string()));
                }
                Ok(())
            }
            (Some(OptionRequest::Text(name)), OptionValue::Text(v)) => {
                if let Some(v) = v {
                    self.apply_text(name, v)?;
                }
                Ok(())
            }
            _ => Err("InternalError: unexpected Intl.Locale option response".into()),
        }
    }
    fn apply_text(&mut self, name: &str, v: String) -> Result<(), String> {
        match name {
            "language" => {
                if !(2..=8).contains(&v.len())
                    || !v.bytes().all(|x| x.is_ascii_alphabetic())
                    || v.eq_ignore_ascii_case("root")
                {
                    return Err("RangeError: invalid Intl.Locale language".into());
                }
                self.long = intl::long_language(&v).map(str::to_owned);
                self.locale.id.language = if self.long.is_some() {
                    "qaa".parse().unwrap()
                } else {
                    v.parse()
                        .map_err(|_| "RangeError: invalid language option")?
                };
            }
            "script" => {
                if v.len() != 4 || !v.bytes().all(|x| x.is_ascii_alphabetic()) {
                    return Err("RangeError: invalid Intl.Locale script".into());
                }
                self.locale.id.script =
                    Some(v.parse().map_err(|_| "RangeError: invalid script option")?);
            }
            "region" => {
                if !((v.len() == 2 && v.bytes().all(|x| x.is_ascii_alphabetic()))
                    || (v.len() == 3 && v.bytes().all(|x| x.is_ascii_digit())))
                {
                    return Err("RangeError: invalid Intl.Locale region".into());
                }
                self.locale.id.region =
                    Some(v.parse().map_err(|_| "RangeError: invalid region option")?);
            }
            "variants" => {
                let mut parsed = icu_locale::subtags::Variants::new();
                for part in v.split('-') {
                    let variant = part
                        .parse::<icu_locale::subtags::Variant>()
                        .map_err(|_| "RangeError: invalid Intl.Locale variant")?;
                    if !parsed.push(variant) {
                        return Err("RangeError: duplicate Intl.Locale variant".into());
                    }
                }
                self.locale.id.variants = parsed;
            }
            _ => {
                let key = match name {
                    "calendar" => "ca",
                    "collation" => "co",
                    "firstDayOfWeek" => "fw",
                    "hourCycle" => "hc",
                    "caseFirst" => "kf",
                    "numberingSystem" => "nu",
                    _ => return Err("InternalError: unknown Intl.Locale option".into()),
                };
                let v = if name == "firstDayOfWeek" {
                    v.to_ascii_lowercase()
                } else {
                    v
                };
                let unicode_type = || {
                    v.split('-').all(|part| {
                        (3..=8).contains(&part.len())
                            && part.bytes().all(|x| x.is_ascii_alphanumeric())
                    })
                };
                let valid = match name {
                    "firstDayOfWeek" => {
                        matches!(v.as_str(), "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7")
                            || unicode_type()
                    }
                    "hourCycle" => matches!(v.as_str(), "h11" | "h12" | "h23" | "h24"),
                    "caseFirst" => matches!(v.as_str(), "upper" | "lower" | "false"),
                    _ => unicode_type(),
                };
                if !valid {
                    return Err(format!("RangeError: invalid Intl.Locale {name} option"));
                }
                let normalized = if name == "firstDayOfWeek" {
                    match v.as_str() {
                        "1" => "mon",
                        "2" => "tue",
                        "3" => "wed",
                        "4" => "thu",
                        "5" => "fri",
                        "6" => "sat",
                        "0" | "7" => "sun",
                        _ => &v,
                    }
                    .to_owned()
                } else {
                    v.to_ascii_lowercase()
                };
                self.mods.push((key.into(), normalized));
            }
        }
        Ok(())
    }
    pub fn finish(self) -> Result<String, String> {
        if self.failed || self.next != REQUESTS.len() {
            return Err("InternalError: incomplete Intl.Locale options".into());
        }
        let tag = intl::restore_language(self.locale.to_string(), self.long.as_deref());
        intl::with_unicode_options(&tag, &self.mods)
    }
}
/// Synchronous reference adapter; the VM instead drives the same state
/// using request/accept after each observable Get and coercion completes.
pub fn build_locale_tag<A: LocaleOptionAccess>(
    tag: &str,
    access: &mut A,
) -> Result<String, A::Error> {
    let mut state = LocaleOptions::new(tag)?;
    while let Some(request) = state.request() {
        let value = match request {
            OptionRequest::Text(n) => OptionValue::Text(access.text(n)?),
            OptionRequest::Boolean(n) => OptionValue::Boolean(access.boolean(n)?),
        };
        state.accept(value)?;
    }
    Ok(state.finish()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Default)]
    struct Access {
        trace: Vec<String>,
        bad: bool,
    }
    impl LocaleOptionAccess for Access {
        type Error = String;
        fn text(&mut self, name: &str) -> Result<Option<String>, String> {
            self.trace.push(name.into());
            Ok(match name {
                "language" if self.bad => Some("!".into()),
                "region" => Some("IN".into()),
                "firstDayOfWeek" => Some("7".into()),
                "calendar" => Some("gregory".into()),
                _ => None,
            })
        }
        fn boolean(&mut self, name: &str) -> Result<Option<bool>, String> {
            self.trace.push(name.into());
            Ok(Some(true))
        }
    }
    #[test]
    fn option_order_and_unicode_keys() {
        let mut a = Access::default();
        let tag = build_locale_tag("en-US", &mut a).unwrap();
        assert_eq!(tag, "en-IN-u-ca-gregory-fw-sun-kn");
        assert_eq!(
            a.trace,
            [
                "language",
                "script",
                "region",
                "variants",
                "calendar",
                "collation",
                "firstDayOfWeek",
                "hourCycle",
                "caseFirst",
                "numeric",
                "numberingSystem"
            ]
        );
    }
    #[test]
    fn invalid_language_stops_before_script() {
        let mut a = Access {
            bad: true,
            ..Access::default()
        };
        assert!(build_locale_tag("en", &mut a).is_err());
        assert_eq!(a.trace, ["language"]);
    }
    #[test]
    fn invalid_tag_precedes_options() {
        let mut a = Access::default();
        assert!(build_locale_tag("en_US", &mut a).is_err());
        assert!(a.trace.is_empty());
    }
    #[test]
    fn resumable_matches_synchronous() {
        let mut a = Access::default();
        let expected = build_locale_tag("en-US-u-hc-h23", &mut a).unwrap();
        let mut state = LocaleOptions::new("en-US-u-hc-h23").unwrap();
        let mut b = Access::default();
        for expected_request in REQUESTS {
            assert_eq!(state.request(), Some(expected_request));
            // Repeated inspection must not consume a pending request.
            assert_eq!(state.request(), Some(expected_request));
            let value = match expected_request {
                OptionRequest::Text(n) => OptionValue::Text(b.text(n).unwrap()),
                OptionRequest::Boolean(n) => OptionValue::Boolean(b.boolean(n).unwrap()),
            };
            state.accept(value).unwrap();
        }
        assert_eq!(state.request(), None);
        assert_eq!(state.finish().unwrap(), expected);
        assert_eq!(a.trace, b.trace);
    }
    #[test]
    fn failed_and_incomplete_state_cannot_finish() {
        let mut state = LocaleOptions::new("en").unwrap();
        assert!(state.accept(OptionValue::Text(Some("!".into()))).is_err());
        assert_eq!(state.request(), None);
        assert!(state.accept(OptionValue::Text(None)).is_err());
        assert!(state.finish().is_err());
        assert!(LocaleOptions::new("en").unwrap().finish().is_err());
    }
    #[test]
    fn original_callback_error_survives() {
        #[derive(Debug, PartialEq, Eq)]
        enum E {
            Runtime(String),
            Guest(u64),
        }
        impl From<String> for E {
            fn from(s: String) -> Self {
                Self::Runtime(s)
            }
        }
        impl From<&'static str> for E {
            fn from(s: &'static str) -> Self {
                Self::Runtime(s.into())
            }
        }
        struct Thrower(Vec<String>);
        impl LocaleOptionAccess for Thrower {
            type Error = E;
            fn text(&mut self, n: &str) -> Result<Option<String>, E> {
                self.0.push(n.into());
                if n == "script" {
                    Err(E::Guest(42))
                } else {
                    Ok(None)
                }
            }
            fn boolean(&mut self, _: &str) -> Result<Option<bool>, E> {
                panic!("must not be reached")
            }
        }
        let mut t = Thrower(Vec::new());
        assert_eq!(build_locale_tag("en", &mut t), Err(E::Guest(42)));
        assert_eq!(t.0, ["language", "script"]);
    }
}
