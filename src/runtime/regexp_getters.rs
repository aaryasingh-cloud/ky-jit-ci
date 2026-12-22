//! Canonical RegExp prototype getter semantics shared by the reference
//! interpreter and the register VM. Execution tiers remain responsible only
//! for observable property reads when `flags` is borrowed onto an arbitrary
//! object.
use crate::runtime::value::Value;
use crate::runtime::regexp_protocol::{escape_regexp_source,escape_regexp_source_units};

pub const GETTERS:&[&str]=&[
    "flags","source","global","ignoreCase","multiline","dotAll",
    "unicode","unicodeSets","sticky","hasIndices",
];

/// Property-read order mandated/observed for RegExp.prototype.flags.
/// The final string order differs for unicodeSets/sticky.
pub const FLAG_READ:[(&str,char,usize);8]=[
    ("hasIndices",'d',0),("global",'g',1),("ignoreCase",'i',2),
    ("multiline",'m',3),("dotAll",'s',4),("unicode",'u',5),
    ("sticky",'y',7),("unicodeSets",'v',6),
];

pub fn to_boolean(v:&Value)->bool{
    match v{
        Value::Undefined|Value::Null=>false,
        Value::Bool(b)=>*b,
        Value::Int(i)=>*i!=0,
        Value::Float(f)|Value::Number(f)=>*f!=0.0&&!f.is_nan(),
        Value::String(s)=>!s.is_empty(),
        Value::Utf16String(s)=>!s.is_empty(),
        Value::Object(_)|Value::Symbol(_)|Value::Closure{..}|Value::BuiltinMethod{..}=>true,
        Value::TdzSentinel=>false,
    }
}

pub fn flags_from_observed(values:&[Value;8])->String{
    let mut set=[false;8];
    for (i,(_,_,slot)) in FLAG_READ.iter().enumerate(){set[*slot]=to_boolean(&values[i]);}
    let mut out=String::new();
    for (code,slot) in [('d',0),('g',1),('i',2),('m',3),('s',4),('u',5),('v',6),('y',7)]{
        if set[slot]{out.push(code);}
    }
    out
}

pub fn slot_get(name:&str,source:&Value,flags:&str)->Result<Value,String>{
    Ok(match name{
        "source"=>match source{
            Value::String(s)=>Value::String(if s.is_empty(){"(?:)".into()}else{escape_regexp_source(s).into()}),
            Value::Utf16String(u)=>Value::from_utf16_units(if u.is_empty(){"(?:)".encode_utf16().collect()}else{escape_regexp_source_units(u)}),
            _=>return Err("TypeError: invalid RegExp source slot".into()),
        },
        "flags"=>Value::String(crate::runtime::regexp_protocol::validate_flags(flags)?.into()),
        "global"=>Value::Bool(flags.contains('g')),
        "ignoreCase"=>Value::Bool(flags.contains('i')),
        "multiline"=>Value::Bool(flags.contains('m')),
        "dotAll"=>Value::Bool(flags.contains('s')),
        "unicode"=>Value::Bool(flags.contains('u')),
        "unicodeSets"=>Value::Bool(flags.contains('v')),
        "sticky"=>Value::Bool(flags.contains('y')),
        "hasIndices"=>Value::Bool(flags.contains('d')),
        _=>return Err(format!("TypeError: unknown RegExp getter {name}")),
    })
}

pub fn prototype_get(name:&str)->Result<Value,String>{
    Ok(match name{
        "source"=>Value::String("(?:)".into()),
        "flags"=>Value::String(String::new().into()),
        n if GETTERS.contains(&n)=>Value::Undefined,
        _=>return Err(format!("TypeError: unknown RegExp getter {name}")),
    })
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn slots_and_flag_order(){
        assert_eq!(slot_get("source",&Value::String("/\n".into()),"").unwrap(),Value::String("\\/\\n".into()));
        assert_eq!(slot_get("flags",&Value::String("x".into()),"ygid").unwrap(),Value::String("dgiy".into()));
        let vals=[
            Value::Bool(true),Value::Bool(true),Value::Bool(false),Value::Int(1),
            Value::String(String::new().into()),Value::String("u".into()),Value::Bool(true),Value::Bool(true)
        ];
        assert_eq!(flags_from_observed(&vals),"dgmu vy".replace(' ',""));
        assert_eq!(prototype_get("source").unwrap(),Value::String("(?:)".into()));
    }
}
