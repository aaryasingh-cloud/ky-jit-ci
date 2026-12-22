//! ECMAScript numeric conversion algorithms extracted from the reference.
pub fn string_to_number(s: &str) -> f64 {
    use num_traits::ToPrimitive;
    let t=s.trim_matches(crate::runtime::regexp::is_js_whitespace);
    if t.is_empty(){return 0.0;}
    match t{"Infinity"|"+Infinity"=>return f64::INFINITY,"-Infinity"=>return f64::NEG_INFINITY,_=>{}}
    let bytes=t.as_bytes();
    if bytes.first()==Some(&b'0')&&bytes.len()>=2{
        let radix=match bytes[1]{b'x'|b'X'=>16,b'b'|b'B'=>2,b'o'|b'O'=>8,_=>0};
        if radix!=0{
            let digits=&t[2..];
            if digits.is_empty()||!digits.chars().all(|c|c.is_ascii()&&c.is_digit(radix)){return f64::NAN;}
            if let Ok(n)=u64::from_str_radix(digits,radix){return n as f64;}
            return num_bigint::BigUint::parse_bytes(digits.as_bytes(),radix).and_then(|n|n.to_f64()).unwrap_or(f64::INFINITY);
        }
    }
    // Check the complete decimal grammar before using Rust's correctly
    // rounded parser. Rust-only spellings and signed nondecimal are invalid.
    let mut i=usize::from(matches!(bytes.first(),Some(b'+'|b'-')));
    let start=i;
    while bytes.get(i).is_some_and(u8::is_ascii_digit){i+=1;}
    let mut digits=i-start;
    if bytes.get(i)==Some(&b'.'){
        i+=1;let start=i;while bytes.get(i).is_some_and(u8::is_ascii_digit){i+=1;}digits+=i-start;
    }
    if digits==0{return f64::NAN;}
    if matches!(bytes.get(i),Some(b'e'|b'E')){
        i+=1;if matches!(bytes.get(i),Some(b'+'|b'-')){i+=1;}
        let start=i;while bytes.get(i).is_some_and(u8::is_ascii_digit){i+=1;}
        if i==start{return f64::NAN;}
    }
    if i!=bytes.len(){return f64::NAN;}
    t.parse::<f64>().unwrap_or(f64::NAN)
}

#[inline]
pub fn to_int32(n: f64) -> i32 {
    // Truncation and narrowing already implement modulo 2^32 for this
    // finite, exactly representable integer range. Preserve the old
    // conversion for NaN, infinities and all larger magnitudes.
    if n>=-4294967296.0 && n<4294967296.0 {return n as i64 as i32;}
    let n = if n.is_finite() { n.trunc() } else { 0.0 };
    let n = n.rem_euclid(4294967296.0);
    n as i64 as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parse_prefix_semantics() {
        assert_eq!(parse_int_js("0x10", 10), 0.);
        assert_eq!(parse_int_js("0x10", 16), 16.);
        assert_eq!(parse_int_js("\u{feff}-0x10", 0), -16.);
        assert_eq!(parse_int_js("101xyz", 2), 5.);
        assert!(parse_int_js("42", 1).is_nan());
        assert!(parse_int_js("42", u32::MAX).is_nan());
        assert!(parse_int_js("\u{0085}42", 10).is_nan());
        assert_eq!(parse_int_js("-0", 10).to_bits(), (-0.0f64).to_bits());
        assert_eq!(parse_int_js("100000000000000000000000000000", 10), 1e29);
        assert_eq!(parse_float_js("1e-2tail"), 0.01);
        assert_eq!(parse_float_js("1e-"), 1.);
        assert_eq!(parse_float_js(".5x"), 0.5);
        assert_eq!(parse_float_js("+Infinitytail"), f64::INFINITY);
        assert_eq!(parse_float_js("-0x1").to_bits(), (-0.0f64).to_bits());
        assert!(parse_float_js("inf").is_nan());
        assert!(parse_float_js("\u{0085}1").is_nan());
    }
    #[test]
    fn exact_numeric_grammar() {
        for s in ["+0x1", "-0b1", "infinity", "inf", "1e", "\u{0085}1"] {
            assert!(string_to_number(s).is_nan(), "{s:?}");
        }
        assert_eq!(string_to_number("\u{feff} 42 "),42.);
        assert_eq!(string_to_number("0x10000000000000000"),18446744073709551616.);
        assert_eq!(string_to_number("-0").to_bits(),(-0.0f64).to_bits());
        assert_eq!(to_int32(4294967297.),1);
    }
}

/// binary16 -> f64 (IEEE 754 half precision).
pub fn f16_to_f64(h: u16) -> f64 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1f;
    let frac = h & 0x3ff;
    let v = if exp == 0 {
        (frac as f64) * 2f64.powi(-24)
    } else if exp == 31 {
        if frac == 0 { f64::INFINITY } else { f64::NAN }
    } else {
        (1.0 + frac as f64 / 1024.0) * 2f64.powi(exp as i32 - 15)
    };
    if sign == 1 { -v } else { v }
}

/// f64 -> binary16 (round-to-nearest-even, saturating to inf on overflow).
pub fn f64_to_f16(v: f64) -> u16 {
    if v.is_nan() { return 0x7e00; }
    let sign = if v < 0.0 || (v == 0.0 && v.is_sign_negative()) { 1u16 << 15 } else { 0 };
    let a = v.abs();
    if a >= 65520.0 { return sign | 0x7c00; } // overflow -> inf
    if a <= 2f64.powi(-25) { return sign; } // nearest-even underflow
    if a < 2f64.powi(-14) {
        // subnormal
        let frac = (a / 2f64.powi(-24)).round_ties_even() as u16;
        return sign | frac;
    }
    let exp = (a.log2().floor() as i32) + 15;
    let frac = ((a / 2f64.powi(exp - 15)) - 1.0) * 1024.0;
    let frac = frac.round_ties_even() as u32;
    if frac >= 1024 { return sign | (((exp + 1) as u16) << 10); }
    sign | ((exp as u16) << 10) | (frac as u16 & 0x3ff)
}

pub fn js_number_to_string(f: f64) -> String {
    // ECMAScript Number::toString (shortest correct round trip).
    // Ryū's JS format obeys both exponent boundary rules and signed-zero
    // behavior. Stack-backed buffer; one String allocation for ownership.
    let mut buffer=ryu_js::Buffer::new();
    buffer.format(f).to_owned()
}


/// ParseInt uses ToInt32(radix) and recognizes 0x only for radix 0/16.
/// Accumulate in a native integer first; use exact BigUint for long inputs.
pub fn parse_int_js(s: &str, radix: u32) -> f64 {
    use num_traits::ToPrimitive;
    let t = s.trim_start_matches(crate::runtime::regexp::is_js_whitespace);
    let (sign, body) = match t.strip_prefix('-') {
        Some(b) => (-1.0, b),
        None => (1.0, t.strip_prefix('+').unwrap_or(t)),
    };
    if radix != 0 && !(2..=36).contains(&radix) { return f64::NAN; }
    let (radix, body) = if radix == 0 || radix == 16 {
        if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
            (16, h)
        } else { (if radix == 0 { 10 } else { radix }, body) }
    } else { (radix, body) };
    let mut end = 0;
    let mut acc = Some(0u64);
    for (i, c) in body.char_indices() {
        let Some(d) = c.to_digit(radix) else { break; };
        end = i + c.len_utf8();
        acc = acc.and_then(|v| v.checked_mul(radix as u64)?.checked_add(d as u64));
    }
    if end == 0 { return f64::NAN; }
    let n = match acc {
        Some(n) => n as f64,
        None => num_bigint::BigUint::parse_bytes(body[..end].as_bytes(), radix)
            .and_then(|n| n.to_f64()).unwrap_or(f64::INFINITY),
    };
    sign * n
}

/// ParseFloat recognizes the longest decimal grammar prefix in linear time.
pub fn parse_float_js(s: &str) -> f64 {
    let t = s.trim_start_matches(crate::runtime::regexp::is_js_whitespace);
    let b = t.as_bytes();
    let mut i = usize::from(matches!(b.first(), Some(b'+' | b'-')));
    if t[i..].starts_with("Infinity") {
        return if b.first() == Some(&b'-') { f64::NEG_INFINITY } else { f64::INFINITY };
    }
    let start = i;
    while b.get(i).is_some_and(u8::is_ascii_digit) { i += 1; }
    let mut digits = i - start;
    if b.get(i) == Some(&b'.') {
        i += 1;
        let start = i;
        while b.get(i).is_some_and(u8::is_ascii_digit) { i += 1; }
        digits += i - start;
    }
    if digits == 0 { return f64::NAN; }
    let end = i;
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(b.get(i), Some(b'+' | b'-')) { i += 1; }
        let start = i;
        while b.get(i).is_some_and(u8::is_ascii_digit) { i += 1; }
        if i == start { i = end; }
    }
    t[..i].parse().unwrap_or(f64::NAN)
}


/// ToIndex after the caller has performed observable ToNumber.
pub fn relative_clamped_index(n:f64,len:usize)->usize{
    let n=if n.is_nan(){0.0}else{n.trunc()};
    let adjusted=if n<0.0{len as f64+n}else{n};
    adjusted.max(0.0).min(len as f64) as usize
}

/// Resolve a search starting index after ToIntegerOrInfinity.
pub fn relative_search_start(n:f64,len:usize,backwards:bool)->Option<usize>{
    if len==0{return None;}
    let n=if n.is_nan(){0.0}else{n.trunc()};
    let i=if backwards{
        if n<0.0{len as f64+n}else{n.min((len-1) as f64)}
    }else if n<0.0{(len as f64+n).max(0.0)}else{n};
    if i<0.0||i>=len as f64{None}else{Some(i as usize)}
}

pub fn number_to_index(n:f64)->Result<usize,String>{
    if n.is_nan()||n==0.0{return Ok(0);}
    let i=n.trunc();
    if !i.is_finite()||i<0.0||i>9_007_199_254_740_991.0||i>usize::MAX as f64{
        return Err("RangeError: invalid index".into());
    }
    Ok(i as usize)
}

// Exact Number.prototype decimal rounding, migrated from the reference
// numeric helpers. Pure arithmetic; no reference execution, state or fallback.
/// Shortest decimal significand and exponent, derived from the shared
/// ECMAScript shortest-roundtrip formatter (including subnormal values).
fn shortest_decimal(n: f64) -> (String, i32) {
    let s = js_number_to_string(n.abs());
    let (mant, e) = s.split_once('e').map_or((s.as_str(), 0), |(m,e)| (m,e.parse::<i32>().unwrap_or(0)));
    let point = mant.find('.').unwrap_or(mant.len()) as i32;
    let raw: String = mant.bytes().filter(|b| *b != b'.').map(char::from).collect();
    let leading = raw.bytes().take_while(|b| *b == b'0').count();
    let digits = raw.trim_start_matches('0').trim_end_matches('0');
    if digits.is_empty() { return ("0".into(), 0); }
    (digits.to_owned(), e + point - leading as i32 - 1)
}

/// Round the exact binary rational to p decimal significant digits.
/// Integer arithmetic avoids double rounding and implements JS's tie rule.
fn rounded_decimal(n: f64, p: usize) -> (String, i32) {
    use num_bigint::BigUint;
    if n == 0.0 { return (format!("0{}", "0".repeat(p-1)), 0); }
    let (_, mut e) = shortest_decimal(n);
    let bits = n.abs().to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let significand = (bits & ((1u64 << 52)-1)) | if biased == 0 { 0 } else { 1u64 << 52 };
    let binary_exp = if biased == 0 { -1074 } else { biased - 1023 - 52 };
    let mut numerator = BigUint::from(significand);
    let mut denominator = BigUint::from(1u32);
    if binary_exp >= 0 { numerator <<= binary_exp as usize; } else { denominator <<= (-binary_exp) as usize; }
    // Shortest decimal can round a value just below a power of ten up to that
    // power. Establish the exact exponent before significant rounding.
    let ten = BigUint::from(10u32);
    let below = if e >= 0 { numerator < &denominator * ten.pow(e as u32) }
        else { &numerator * ten.pow((-e) as u32) < denominator };
    if below { e -= 1; }
    let scale = p as i32 - 1 - e;
    if scale >= 0 { numerator *= ten.pow(scale as u32); } else { denominator *= ten.pow((-scale) as u32); }
    let mut quotient = &numerator / &denominator;
    let remainder = numerator % &denominator;
    if (remainder << 1usize) >= denominator { quotient += 1u32; }
    let mut digits = quotient.to_str_radix(10);
    if digits.len() > p { e += 1; digits.truncate(p); }
    (digits, e)
}
fn decimal_exponential(digits: &str, e: i32) -> String {
    let point = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.to_owned() };
    format!("{}e{}{}", point, if e < 0 { "-" } else { "+" }, e.abs())
}
pub fn exponential_string(n: f64, digits: Option<usize>) -> String {
    if !n.is_finite() { return js_number_to_string(n); }
    let (d,e) = match digits { Some(p) => rounded_decimal(n,p+1), None => shortest_decimal(n) };
    format!("{}{}", if n < 0.0 { "-" } else { "" }, decimal_exponential(&d,e))
}
pub fn precision_string(n: f64, p: usize) -> String {
    let (d,e) = rounded_decimal(n,p);
    let body = if e < -6 || e >= p as i32 { decimal_exponential(&d,e) }
        else if e < 0 { format!("0.{}{}", "0".repeat((-e-1) as usize),d) }
        else {
            let pos = e as usize + 1;
            if pos == d.len() { d }
            else { format!("{}.{}", &d[..pos], &d[pos..]) }
        };
    format!("{}{}", if n < 0.0 { "-" } else { "" },body)
}

// ---------------------------------------------------------------------------
// Date arithmetic (ES §21.4): the time value is milliseconds since
// 1970-01-01T00:00:00Z. Civil conversions use Howard Hinnant's
// days_from_civil/civil_from_days. The engine runs with TZ=UTC, so the
// "local" getters answer the UTC fields.
// ---------------------------------------------------------------------------

use crate::runtime::date::{date_fields,date_parse,date_to_iso_string,date_to_string,date_to_date_string,date_to_time_string,date_to_utc_string,time_clip,days_from_civil,make_day,make_time,make_date};
