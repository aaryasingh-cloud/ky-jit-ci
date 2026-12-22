//! Shared canonical array-index parsing.
pub fn canonical_index(s: &str) -> Option<usize> {
    if s.is_empty() {
        return None;
    }
    if s == "0" {
        return Some(0);
    }
    if !s.bytes().all(|b| b.is_ascii_digit()) || s.starts_with('0') {
        return None;
    }
    match s.parse::<u64>() {
        Ok(v) if v < 4294967295 => Some(v as usize),
        _ => None,
    }
}


#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn canonical_indices() {
    assert_eq!(canonical_index("0"),Some(0));
    assert_eq!(canonical_index("4294967294"),Some(4294967294));
    for s in ["", "01", "-0", "4294967295", "1.0"] {assert_eq!(canonical_index(s),None);}
 }
}

/// Primitive ToPropertyKey for the shared semantic value representation.
/// Keep i32 indices as the VM's compact form, never truncate wider numbers.
/// Object conversion must execute the backend's observable callbacks first.
pub fn primitive_key(value: crate::runtime::value::Value) -> Result<crate::runtime::value::Value, String> {
    use crate::runtime::value::Value;
    use crate::runtime::number::js_number_to_string;
    Ok(match value {
        Value::String(_) | Value::Utf16String(_) | Value::Int(_) | Value::Symbol(_) => value,
        Value::Float(n) | Value::Number(n) if n.fract() == 0.0 &&
            n >= i32::MIN as f64 && n <= i32::MAX as f64 => Value::Int(n as i32),
        Value::Float(n) | Value::Number(n) => Value::String(js_number_to_string(n).into()),
        Value::Bool(b) => Value::String(b.to_string().into()),
        Value::Null => Value::String("null".into()),
        Value::Undefined => Value::String("undefined".into()),
        _ => return Err("TypeError: property key requires ToPrimitive".into()),
    })
}

#[cfg(test)]
mod primitive_key_tests {
    use super::*;
    use crate::runtime::value::Value;
    #[test]
    fn wide_numeric_keys_do_not_wrap() {
        for n in [2147483648.0, 4294967296.0, -4294967297.0, 9007199254740992.0] {
            assert_eq!(primitive_key(Value::Number(n)).unwrap(),
                Value::String(crate::runtime::number::js_number_to_string(n).into()));
        }
        assert_eq!(primitive_key(Value::Float(-0.0)).unwrap(), Value::Int(0));
        assert_eq!(primitive_key(Value::Number(1.0)).unwrap(), Value::Int(1));
        assert_eq!(primitive_key(Value::Symbol(9)).unwrap(), Value::Symbol(9));
    }
}

/// CanonicalNumericIndexString (including the special negative-zero key).
/// Unlike canonical_index, invalid integer indices such as "-1", "NaN",
/// and "Infinity" are still numeric keys and suppress prototype lookup.
pub fn canonical_numeric_index(s:&str)->Option<f64>{
    if s=="-0"{return Some(-0.0);}
    if s=="NaN"{return Some(f64::NAN);}
    let n=match s{"Infinity"=>f64::INFINITY,"-Infinity"=>f64::NEG_INFINITY,_=>s.parse::<f64>().ok()?};
    (crate::runtime::number::js_number_to_string(n)==s).then_some(n)
}
pub fn valid_integer_index(n:f64,len:usize)->Option<usize>{
    (n.is_finite() && n>=0.0 && !(n==0.0&&n.is_sign_negative()) && n.fract()==0.0 && n<(len as f64)).then_some(n as usize)
}
#[cfg(test)]
mod numeric_index_tests{
    use super::*;
    #[test]
    fn numeric_key_and_integer_validity(){
        assert_eq!(canonical_numeric_index("0"),Some(0.0));
        assert_eq!(valid_integer_index(canonical_numeric_index("2").unwrap(),3),Some(2));
        for k in ["-0","-1","1.5","NaN","Infinity","4294967296"]{
            assert!(canonical_numeric_index(k).is_some());
            assert_eq!(valid_integer_index(canonical_numeric_index(k).unwrap(),3),None);
        }
        for k in ["01","1.0","+1"," 1",""]{assert!(canonical_numeric_index(k).is_none());}
    }
}

/// Canonical nonnegative decimal sequence index for array-like algorithms
/// whose length can exceed the 32-bit Array index domain.
pub fn sparse_sequence_index(k:&str,len:u64)->Option<u64>{
    if k.is_empty()||(k.len()>1&&k.starts_with('0'))||!k.bytes().all(|b|b.is_ascii_digit()){return None;}
    let i=k.parse::<u64>().ok()?;
    (i<len).then_some(i)
}
