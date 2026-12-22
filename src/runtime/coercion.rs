//! Backend-independent primitive conversion. Object conversion still requires a callback interface.
use crate::runtime::value::Value;

/// ES ToPrimitive hint and pure ordered callback plan.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum PrimitiveHint { Default, Number, String }
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum PrimitiveLookup { SymbolToPrimitive, ValueOf, ToString }

/// One plan for the VM, inline-cache misses and native helper slow paths.
#[inline]
pub fn primitive_lookup(hint:PrimitiveHint,stage:u8)->Option<PrimitiveLookup>{
    use PrimitiveLookup::*;
    match stage {
        0=>Some(SymbolToPrimitive),
        1=>Some(if hint==PrimitiveHint::String{ToString}else{ValueOf}),
        2=>Some(if hint==PrimitiveHint::String{ValueOf}else{ToString}),
        _=>None,
    }
}
#[inline]
pub fn primitive_hint_name(hint:PrimitiveHint)->&'static str{
    match hint{PrimitiveHint::Default=>"default",PrimitiveHint::Number=>"number",PrimitiveHint::String=>"string"}
}
pub fn primitive_lookup_key(kind:PrimitiveLookup)->Value{
    match kind{
        PrimitiveLookup::SymbolToPrimitive=>
            Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").expect("well-known symbol")),
        PrimitiveLookup::ValueOf=>Value::String("valueOf".into()),
        PrimitiveLookup::ToString=>Value::String("toString".into()),
    }
}
/// The canonical native host callable carries the Annex B [[IsHTMLDDA]] marker.
/// It remains an object for strict identity, property access and callability.
pub fn is_html_dda(v:&Value)->bool {
    matches!(v,Value::BuiltinMethod{method,..} if method=="$262.IsHTMLDDA")
}
pub fn to_boolean(v: &Value) -> bool {
    if is_html_dda(v) { return false; }
    match v {
        Value::Undefined | Value::Null => false,
        Value::Bool(b) => *b,
        Value::Int(i) => *i != 0,
        Value::Float(f) => *f != 0.0 && !f.is_nan(),
        Value::Number(n) => *n != 0.0 && !n.is_nan(),
        Value::String(s) => !s.is_empty(),
        Value::Utf16String(u)=>!u.is_empty(),
        Value::Object(_) | Value::Symbol(_) | Value::Closure { .. } | Value::BuiltinMethod { .. } => true,
        // Internal TDZ sentinel — unreachable in practice: every lexical read
        // is guarded by `CheckTDZ`, which throws ReferenceError first.
        Value::TdzSentinel => true,
    }
}


/// None means a backend must execute ToPrimitive, not guess a conversion.
pub fn primitive_to_number(v: &Value) -> Option<Result<f64,String>> {
    Some(match v {
        Value::Int(i)=>Ok(*i as f64),
        Value::Float(n)|Value::Number(n)=>Ok(*n),
        Value::Bool(b)=>Ok(if *b {1.0} else {0.0}),
        Value::Undefined=>Ok(f64::NAN),
        Value::Null=>Ok(0.0),
        Value::String(s)=>Ok(crate::runtime::number::string_to_number(s)),
        Value::Utf16String(_)=>Ok(f64::NAN),
        Value::Symbol(_)=>Err("TypeError: Cannot convert a Symbol value to a number".into()),
        _=>return None,
    })
}

pub fn numeric(v: &Value) -> Option<f64> {
    match v {
        Value::Int(i)=>Some(*i as f64),
        Value::Float(f)|Value::Number(f)=>Some(*f),
        _=>None,
    }
}

/// Numeric SameValue and SameValueZero; non-numeric identity remains with
/// the caller's object/function machinery.
pub fn numeric_same_value(a:&Value,b:&Value,zero_equal:bool)->Option<bool> {
    let (x,y)=(numeric(a)?,numeric(b)?);
    Some((x.is_nan()&&y.is_nan())||(x==y&&(zero_equal||x!=0.||x.to_bits()==y.to_bits())))
}
