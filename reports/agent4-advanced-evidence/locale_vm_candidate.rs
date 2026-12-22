//! Staged VM boundary adapter, not installed until dispatch/ownership handoff.
//! Uses the existing VM heap and property lookup, not an alternative interpreter.
#[path = "locale_options_candidate.rs"]
mod locale_options;
use jx_ir::ir::types::{ElemKind, Type};
use jx_ir::runtime::{
    intl,
    object::set_proto_link,
    symbol::well_known_symbol,
    value::{ObjectRef, Value},
};
use jx_ir::vm::{ops_classes::PropOutcome, Interpreter};
use locale_options::{LocaleOptions, OptionRequest, OptionValue};

pub const GETTERS: &[&str] = &[
    "baseName",
    "calendar",
    "caseFirst",
    "collation",
    "firstDayOfWeek",
    "hourCycle",
    "language",
    "numeric",
    "numberingSystem",
    "region",
    "script",
    "variants",
];
pub const METHODS: &[&str] = &[
    "maximize",
    "minimize",
    "toString",
    "getCalendars",
    "getCollations",
    "getHourCycles",
    "getNumberingSystems",
    "getTimeZones",
    "getWeekInfo",
    "getTextInfo",
];

fn native(method: &str) -> Value {
    Value::BuiltinMethod {
        receiver: Box::new(Value::Null),
        method: method.into(),
    }
}
fn alloc(
    vm: &mut Interpreter,
    name: &str,
    fields: Vec<(String, Value)>,
    parent: Option<ObjectRef>,
) -> Result<ObjectRef, String> {
    let keys: Vec<_> = fields.iter().map(|(k, _)| k.clone()).collect();
    let shape = vm.heap.create_shape(
        name.into(),
        keys,
        vec![Type::JxValue; fields.len()],
        0,
        ElemKind::PackedObject,
    );
    let obj = vm.heap.try_allocate(shape, fields.len())?;
    let h = vm.heap.get_mut(obj);
    h.fields = fields.into_iter().map(|(_, v)| v).collect();
    set_proto_link(h, parent);
    Ok(obj)
}
fn tag_key() -> String {
    format!("@@symbol:{}", well_known_symbol("toStringTag").unwrap())
}

pub fn locale_proto(vm: &mut Interpreter) -> Result<ObjectRef, String> {
    if let Some(&p) = vm.builtin_protos.get("Intl.Locale") {
        return Ok(p);
    }
    let mut fields = Vec::new();
    for &k in GETTERS {
        fields.push((format!("«get»{k}"), native(&format!("Intl.Locale.get {k}"))));
    }
    for &k in METHODS {
        fields.push((k.into(), native(&format!("Intl.Locale.{k}"))));
    }
    fields.push(("constructor".into(), native("Intl.Locale")));
    fields.push((tag_key(), Value::String("Intl.Locale".into())));
    let parent = vm.object_prototype();
    let p = alloc(vm, "Intl.LocalePrototype", fields, Some(parent))?;
    for &k in GETTERS {
        vm.property_attrs
            .insert((p.0, k.into()), (false, false, true));
    }
    for &k in METHODS {
        vm.property_attrs
            .insert((p.0, k.into()), (true, false, true));
    }
    vm.property_attrs
        .insert((p.0, "constructor".into()), (true, false, true));
    vm.property_attrs
        .insert((p.0, tag_key()), (false, false, true));
    vm.builtin_protos.insert("Intl.Locale".into(), p);
    Ok(p)
}

// Caller must not expose the instance until canonical internal-slot access
// is confirmed. Mirrors the reference layout; see integration audit.
pub fn wrap_locale(vm: &mut Interpreter, tag: String) -> Result<Value, String> {
    let p = locale_proto(vm)?;
    let obj = alloc(
        vm,
        "Intl.Locale",
        vec![("«localeTag»".into(), Value::String(tag))],
        Some(p),
    )?;
    Ok(Value::Object(obj))
}
pub fn locale_tag(vm: &Interpreter, v: &Value) -> Result<String, String> {
    let Value::Object(o) = v else {
        return Err("TypeError: incompatible Locale receiver".into());
    };
    if o.0 >= vm.heap.object_count() {
        return Err("TypeError: invalid object".into());
    }
    let h = vm.heap.get(*o);
    if vm.heap.get_shape(h.shape_id).map(|s| s.name.as_str()) != Some("Intl.Locale") {
        return Err("TypeError: incompatible Locale receiver".into());
    }
    match h.fields.first() {
        Some(Value::String(s)) => Ok(s.clone()),
        _ => Err("TypeError: invalid locale slot".into()),
    }
}
/// Operation owns native state only. The caller's existing continuation must
/// retain/root the options object. Get/ToString/ToBoolean results are delivered
/// once, and errors/throws must abandon the operation rather than replay it.
pub struct LocaleOperation {
    state: LocaleOptions,
}
impl LocaleOperation {
    pub fn new(tag: &str) -> Result<Self, String> {
        Ok(Self {
            state: LocaleOptions::new(tag)?,
        })
    }
    pub fn next(&self) -> Option<OptionRequest> {
        self.state.request()
    }
    pub fn read_ordinary(&self, vm: &mut Interpreter, opts: Value) -> Result<PropOutcome, String> {
        let key = match self.next() {
            Some(OptionRequest::Text(n) | OptionRequest::Boolean(n)) => n,
            None => return Err("InternalError: locale operation complete".into()),
        };
        // Proxy requests must go through the existing Reflect.get continuation
        // instead. This ordinary path never runs a getter itself.
        if let Value::Object(o) = &opts {
            let h = vm.heap.get(*o);
            if vm
                .heap
                .get_shape(h.shape_id)
                .is_some_and(|s| s.name == "Proxy")
            {
                return Err("InternalError: proxy option requires guest dispatch".into());
            }
        }
        if matches!(opts, Value::Undefined) {
            return Ok(PropOutcome::Value(Value::Undefined));
        }
        vm.vm_get_prop_or_accessor(opts, Value::String(key.into()))
    }
    pub fn resume(&mut self, value: OptionValue) -> Result<(), String> {
        self.state.accept(value)
    }
    pub fn finish(self, vm: &mut Interpreter) -> Result<Value, String> {
        wrap_locale(vm, self.state.finish()?)
    }
}

/// The namespace is constructed only after native callable registration is
/// complete; exposing an unimplemented constructor would be a false pass.
pub fn build_locale_namespace(vm: &mut Interpreter) -> Result<Value, String> {
    let p = vm.object_prototype();
    let o = alloc(
        vm,
        "Intl",
        vec![
            ("Locale".into(), native("Intl.Locale")),
            (tag_key(), Value::String("Intl".into())),
        ],
        Some(p),
    )?;
    vm.property_attrs
        .insert((o.0, "Locale".into()), (true, false, true));
    vm.property_attrs
        .insert((o.0, tag_key()), (false, false, true));
    Ok(Value::Object(o))
}

pub fn getter(vm: &Interpreter, name: &str, receiver: &Value) -> Result<Value, String> {
    let tag = locale_tag(vm, receiver)?;
    let v = match name {
        "baseName" => Some(intl::base_name(&tag)?),
        "language" => Some(intl::language(&tag)?),
        "script" => intl::script(&tag)?,
        "region" => intl::region(&tag)?,
        "calendar" => intl::extension(&tag, "ca")?,
        "collation" => intl::extension(&tag, "co")?,
        "firstDayOfWeek" => intl::extension(&tag, "fw")?,
        "hourCycle" => intl::extension(&tag, "hc")?,
        "caseFirst" => intl::extension(&tag, "kf")?,
        "numberingSystem" => intl::extension(&tag, "nu")?,
        "numeric" => {
            return Ok(Value::Bool(
                intl::extension(&tag, "kn")?.as_deref() == Some("true"),
            ))
        }
        "variants" => {
            let loc = intl::parse(&tag)?;
            if loc.id.variants.is_empty() {
                None
            } else {
                Some(loc.id.variants.to_string())
            }
        }
        _ => return Err("InternalError: unknown Locale getter".into()),
    };
    Ok(v.map(Value::String).unwrap_or(Value::Undefined))
}
// Backend-neutral method result: no heap identity or guest callbacks here.
// Both reference and VM adapters can materialize this result.
#[derive(Debug, PartialEq)]
pub enum LocaleResult {
    Text(String),
    Locale(String),
    Strings(Vec<String>),
    Undefined,
    TextInfo(Option<String>),
    WeekInfo { first_day: u8, weekend: Vec<u8> },
}
pub fn locale_method_result(tag: &str, name: &str) -> Result<LocaleResult, String> {
    use LocaleResult::*;
    Ok(match name {
        "toString" => Text(tag.into()),
        "maximize" => Locale(intl::maximize(tag)?),
        "minimize" => Locale(intl::minimize(tag)?),
        "getTextInfo" => TextInfo(intl::locale_direction(tag)?.map(str::to_owned)),
        "getCalendars" => Strings(intl::locale_calendars(tag)?),
        "getHourCycles" => Strings(intl::locale_hour_cycles(tag)?),
        "getNumberingSystems" => Strings(vec![match intl::extension(tag, "nu")? {
            Some(v) => v,
            None => intl::decimal_numbering_system(tag)?,
        }]),
        "getCollations" => Strings(intl::locale_collations(tag)?),
        "getTimeZones" => match intl::locale_time_zones(tag)? {
            Some(v) => Strings(v),
            None => Undefined,
        },
        "getWeekInfo" => {
            let mut loc = intl::parse(tag)?;
            let region = intl::locale_data_region(tag)?;
            loc.id.region = Some(
                region
                    .parse()
                    .map_err(|_| "RangeError: invalid locale region")?,
            );
            for key in ["rg", "sd"] {
                loc.extensions
                    .unicode
                    .keywords
                    .remove(key.parse::<icu_locale::extensions::unicode::Key>().unwrap());
            }
            let info = icu_calendar::week::WeekInformation::try_new((&loc).into())
                .map_err(|e| format!("RangeError: week data: {e}"))?;
            let mut weekend: Vec<_> = info.weekend().map(|d| d as u8).collect();
            weekend.sort_unstable();
            WeekInfo {
                first_day: info.first_weekday as u8,
                weekend,
            }
        }
        _ => return Err(format!("TypeError: invalid Intl.Locale method {name}")),
    })
}
fn array(vm: &mut Interpreter, values: Vec<Value>) -> Result<Value, String> {
    let a = vm.vm_new_array(0)?;
    vm.vm_array_push_multi(a.clone(), values)?;
    Ok(a)
}
pub fn method(vm: &mut Interpreter, name: &str, receiver: &Value) -> Result<Value, String> {
    let tag = locale_tag(vm, receiver)?;
    use LocaleResult::*;
    match locale_method_result(&tag, name)? {
        Text(s) => Ok(Value::String(s)),
        Locale(s) => wrap_locale(vm, s),
        Undefined => Ok(Value::Undefined),
        Strings(v) => array(vm, v.into_iter().map(Value::String).collect()),
        TextInfo(v) => {
            let o = vm.vm_new_object()?;
            vm.vm_set_prop(
                o.clone(),
                Value::String("direction".into()),
                v.map(Value::String).unwrap_or(Value::Undefined),
            )?;
            Ok(o)
        }
        WeekInfo { first_day, weekend } => {
            let a = array(
                vm,
                weekend
                    .into_iter()
                    .map(|x| Value::Number(x as f64))
                    .collect(),
            )?;
            let o = vm.vm_new_object()?;
            vm.vm_set_prop(
                o.clone(),
                Value::String("firstDay".into()),
                Value::Number(first_day as f64),
            )?;
            vm.vm_set_prop(o.clone(), Value::String("weekend".into()), a)?;
            Ok(o)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_vm_objects_and_brand() {
        let mut vm = Interpreter::new();
        let l = wrap_locale(&mut vm, "en-US-u-kn".into()).unwrap();
        let p = locale_proto(&mut vm).unwrap();
        assert_eq!(vm.vm_get_proto(l.clone()).unwrap(), Value::Object(p));
        assert_eq!(
            getter(&vm, "region", &l).unwrap(),
            Value::String("US".into())
        );
        assert_eq!(getter(&vm, "numeric", &l).unwrap(), Value::Bool(true));
        assert!(getter(&vm, "region", &Value::Object(p)).is_err());
        let ordinary = vm.vm_new_object().unwrap();
        vm.vm_set_proto(ordinary.clone(), Value::Object(p)).unwrap();
        assert!(getter(&vm, "region", &ordinary).is_err());
        vm.vm_set_prop(l.clone(), Value::String("extra".into()), Value::Int(1))
            .unwrap();
        assert_eq!(locale_tag(&vm, &l).unwrap(), "en-US-u-kn");
    }
    #[test]
    fn namespace_uses_canonical_descriptor() {
        let mut vm = Interpreter::new();
        let ns = build_locale_namespace(&mut vm).unwrap();
        let desc = vm
            .vm_object_get_own_property_descriptor(ns.clone(), Value::String("Locale".into()))
            .unwrap();
        for (k, v) in [
            ("writable", true),
            ("enumerable", false),
            ("configurable", true),
        ] {
            assert_eq!(
                vm.vm_get_prop(desc.clone(), Value::String(k.into()))
                    .unwrap(),
                Value::Bool(v)
            );
        }
        assert_eq!(
            vm.vm_get_prop(ns, Value::String("Locale".into())).unwrap(),
            native("Intl.Locale")
        );
    }
    #[test]
    fn ordinary_option_reads_use_existing_vm_property_lookup() {
        let mut vm = Interpreter::new();
        let opts = vm.vm_new_object().unwrap();
        vm.vm_set_prop(
            opts.clone(),
            Value::String("region".into()),
            Value::String("IN".into()),
        )
        .unwrap();
        let mut operation = LocaleOperation::new("en-US").unwrap();
        while let Some(request) = operation.next() {
            let PropOutcome::Value(v) = operation.read_ordinary(&mut vm, opts.clone()).unwrap()
            else {
                panic!("unexpected getter");
            };
            let result = match request {
                OptionRequest::Text(_) => OptionValue::Text(match v {
                    Value::Undefined => None,
                    Value::String(s) => Some(s),
                    _ => panic!("test only uses strings"),
                }),
                OptionRequest::Boolean(_) => OptionValue::Boolean(None),
            };
            operation.resume(result).unwrap();
        }
        let l = operation.finish(&mut vm).unwrap();
        assert_eq!(locale_tag(&vm, &l).unwrap(), "en-IN");
    }
    #[test]
    fn methods_share_reference_locale_algorithms() {
        let mut vm = Interpreter::new();
        let l = wrap_locale(&mut vm, "en".into()).unwrap();
        let max = method(&mut vm, "maximize", &l).unwrap();
        assert_ne!(l, max);
        assert_eq!(locale_tag(&vm, &max).unwrap(), "en-Latn-US");
        let min = method(&mut vm, "minimize", &max).unwrap();
        assert_eq!(locale_tag(&vm, &min).unwrap(), "en");
        assert_eq!(
            method(&mut vm, "getTimeZones", &l).unwrap(),
            Value::Undefined
        );
        let full = wrap_locale(&mut vm, "en-US-u-ca-buddhist-nu-arab".into()).unwrap();
        for (name, expected) in [
            ("getCalendars", "buddhist"),
            ("getNumberingSystems", "arab"),
        ] {
            let a = method(&mut vm, name, &full).unwrap();
            assert_eq!(
                vm.vm_get_prop(a, Value::Int(0)).unwrap(),
                Value::String(expected.into())
            );
        }
        let ar = wrap_locale(&mut vm, "ar".into()).unwrap();
        let info = method(&mut vm, "getTextInfo", &ar).unwrap();
        assert_eq!(
            vm.vm_get_prop(info, Value::String("direction".into()))
                .unwrap(),
            Value::String("rtl".into())
        );
        let info = method(&mut vm, "getWeekInfo", &full).unwrap();
        assert_eq!(
            vm.vm_get_prop(info.clone(), Value::String("firstDay".into()))
                .unwrap(),
            Value::Number(7.0)
        );
        let weekend = vm
            .vm_get_prop(info, Value::String("weekend".into()))
            .unwrap();
        assert_eq!(
            vm.vm_get_prop(weekend.clone(), Value::Int(0)).unwrap(),
            Value::Number(6.0)
        );
        assert_eq!(
            vm.vm_get_prop(weekend, Value::Int(1)).unwrap(),
            Value::Number(7.0)
        );
    }
    #[test]
    fn native_getter_dispatched_through_canonical_get() {
        let mut vm = Interpreter::new();
        let l = wrap_locale(&mut vm, "en-US".into()).unwrap();
        match vm
            .vm_get_prop_or_accessor(l, Value::String("region".into()))
            .unwrap()
        {
            PropOutcome::Getter(f, _) => assert_eq!(f, native("Intl.Locale.get region")),
            PropOutcome::Value(Value::String(s)) => assert_eq!(s, "US"),
            PropOutcome::Value(v) => panic!("native getter not dispatched: {v:?}"),
        }
    }
    #[test]
    fn internal_locale_slot_not_guest_visible() {
        let mut vm = Interpreter::new();
        let l = wrap_locale(&mut vm, "en-US".into()).unwrap();
        assert_eq!(
            vm.vm_get_prop(l, Value::String("«localeTag»".into()))
                .unwrap(),
            Value::Undefined
        );
    }
}
