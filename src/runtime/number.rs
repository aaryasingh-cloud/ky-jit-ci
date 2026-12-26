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

// ---------------------------------------------------------------------------
// Number::toString(x, radix) for radix != 10 (ES §6.1.6.1.20 radix form).
//
// Exact by construction, so no digit string can ever lose the value:
//   * the integer digits are the exact base-r expansion of floor(|x|) computed
//     with big integers (no `as u128` saturation, no quotient shortcut), and
//   * the fraction digits are the shortest string whose value, added to that
//     exact integer part, still rounds (round-to-nearest-even) back to the
//     original binary64 — the spec's minimality requirement.
//
// The rounding interval of a binary64 is exact in integers, so the shortest
// fraction is found by scanning digit counts j = 1, 2, … and asking whether the
// interval, scaled by r^j, contains an integer with at most j base-r digits.
// The answer always exists by j = 1074 (the widest case, radix 2 subnormals).
// Radix 10 never reaches this function: the shortest-decimal path above is
// unchanged. The positional shape matches V8/node; where node's own digit loop
// is lossy (large magnitudes in non-power-of-two radixes) these digits differ
// from node on purpose, because matching a lossy string would emit a wrong
// value.
// ---------------------------------------------------------------------------

/// Exact value of a non-negative finite binary64 as `num / 2^den_exp`.
fn binary64_ratio(v: f64) -> (num_bigint::BigUint, num_bigint::BigUint) {
    use num_bigint::BigUint;
    use num_traits::One;
    if v == 0.0 { return (BigUint::from(0u8), BigUint::one()); }
    let bits = v.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (m, e2) = if biased == 0 {
        (BigUint::from(frac), -1074i32)
    } else {
        (BigUint::from(frac | (1u64 << 52)), biased - 1075)
    };
    if e2 >= 0 { (m << (e2 as usize), BigUint::one()) }
    else { (m, BigUint::one() << ((-e2) as usize)) }
}

fn ceil_div_big(a: &num_bigint::BigUint, b: &num_bigint::BigUint) -> num_bigint::BigUint {
    use num_bigint::BigUint;
    use num_traits::{One, Zero};
    let q = a / b;
    if (a % b).is_zero() { q } else { q + BigUint::one() }
}

/// Round a/b to the nearest integer, ties to even (IEEE default rounding).
fn round_half_even_big(a: &num_bigint::BigUint, b: &num_bigint::BigUint) -> num_bigint::BigUint {
    use num_bigint::BigUint;
    use num_traits::{One, Zero};
    let q = a / b;
    let twice = (a % b) << 1usize;
    match twice.cmp(b) {
        std::cmp::Ordering::Greater => q + BigUint::one(),
        std::cmp::Ordering::Equal => {
            if (&q % BigUint::from(2u8)).is_zero() { q } else { q + BigUint::one() }
        }
        std::cmp::Ordering::Less => q,
    }
}

pub fn js_number_to_string_radix(n: f64, radix: u32) -> String {
    use num_bigint::BigUint;
    use num_traits::{One, Zero};
    if n.is_nan() { return "NaN".into(); }
    if !n.is_finite() {
        return if n < 0.0 { "-Infinity".into() } else { "Infinity".into() };
    }
    if n == 0.0 { return "0".into(); }
    // Fail closed: only the integer radixes this formatter implements, and
    // radix 10 stays on the shared shortest-decimal path.
    if !(2..=36).contains(&radix) || radix == 10 { return js_number_to_string(n); }
    let neg = n.is_sign_negative();
    let a = n.abs();
    let bits = a.to_bits();
    // Exact a = m * 2^e2.
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (m, e2) = if biased == 0 {
        (BigUint::from(frac), -1074i32)
    } else {
        (BigUint::from(frac | (1u64 << 52)), biased - 1075)
    };
    let one = BigUint::one();
    // Exact a = xn / xd.
    let (xn, xd) = if e2 >= 0 {
        (m << (e2 as usize), one.clone())
    } else {
        (m, one.clone() << ((-e2) as usize))
    };
    // Rounding interval: every real in [ml, mu] round-trips to `a`. Endpoints
    // are included exactly when the significand is even (an odd significand
    // loses the midpoint tie to its even neighbour). The significand integer is
    // even iff the low bit of the encoding is clear, for normals and
    // subnormals alike.
    let closed = bits & 1 == 0;
    let (pn, pd) = if bits > 1 { binary64_ratio(f64::from_bits(bits - 1)) }
        else { (BigUint::from(0u8), one.clone()) };
    let (sn, sd) = if bits + 1 == 0x7ff0_0000_0000_0000 {
        (one.clone() << 1024usize, one.clone())
    } else {
        binary64_ratio(f64::from_bits(bits + 1))
    };
    let ml_num = &xn * &pd + &pn * &xd;
    let ml_den = (&xd * &pd) << 1usize;
    let mu_num = &xn * &sd + &sn * &xd;
    let mu_den = (&xd * &sd) << 1usize;
    // Exact integer part.
    let ip = &xn / &xd;
    let mut out = String::new();
    if neg { out.push('-'); }
    out.push_str(&ip.to_str_radix(radix));
    let xf_num = &xn - &ip * &xd;
    if xf_num.is_zero() { return out; }
    // Fraction window in units of 1/r^j: (fl, fu) offset by the exact integer
    // part. This branch only runs when a fraction exists, in which case
    // fl > 0 and fu < 1 hold for every binary64 (the fraction is a multiple of
    // the ulp), so both are non-negative big integers over 1/2^k.
    let ip_ml = &ip * &ml_den;
    let (fl_num, fl_den) = if ml_num > ip_ml { (ml_num - ip_ml, ml_den) }
        else { (BigUint::from(0u8), one.clone()) };
    let ip_mu = &ip * &mu_den;
    let (fu_num, fu_den) = if mu_num > ip_mu { (mu_num - ip_mu, mu_den) }
        else { (BigUint::from(0u8), one.clone()) };
    let base = BigUint::from(radix);
    let mut rj = one.clone();
    let mut j_done = 0usize;
    let mut s_done = BigUint::from(0u8);
    for j in 1..=1200usize {
        rj *= &base;
        // Last resort: accept the nearest j-digit value. Unreachable for
        // binary64 (radix 2 subnormals terminate at j = 1074), but the loop can
        // never fall out without producing digits.
        if j == 1200 {
            j_done = j;
            s_done = round_half_even_big(&(&xf_num * &rj), &xd);
            break;
        }
        let scaled_low = &fl_num * &rj;
        let smin = if closed { ceil_div_big(&scaled_low, &fl_den) }
            else { &scaled_low / &fl_den + &one };
        let scaled_high = &fu_num * &rj;
        let smax = if closed {
            Some(&scaled_high / &fu_den)
        } else {
            let t = ceil_div_big(&scaled_high, &fu_den);
            if t.is_zero() { None } else { Some(&t - &one) }
        };
        if let Some(mut smax) = smax {
            let top = &rj - &one;
            if smax > top { smax = top; }
            if &smin <= &smax {
                // Closest value in the window to the exact x, then even on a tie.
                let mut s = round_half_even_big(&(&xf_num * &rj), &xd);
                if s < smin { s = smin.clone(); }
                if s > smax { s = smax; }
                j_done = j;
                s_done = s;
                break;
            }
        }
    }
    let (j, s) = (j_done, s_done);
    let digits = s.to_str_radix(radix);
    out.push('.');
    if digits.len() < j {
        out.push_str(&format!("{:0>width$}", digits, width = j));
    } else {
        out.push_str(&digits);
    }
    out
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

#[cfg(test)]
mod radix_tests {
    use super::*;
    use num_bigint::BigUint;
    use num_traits::One;

    /// Exact value of a positional base-`radix` literal as num/den.
    fn exact_value(s: &str, radix: u32) -> (BigUint, BigUint) {
        let body = s.strip_prefix('-').unwrap_or(s);
        let (ip, fp) = match body.split_once('.') {
            Some((a, b)) => (a, b),
            None => (body, ""),
        };
        let base = BigUint::from(radix);
        let mut num = BigUint::from(0u8);
        for ch in ip.chars() {
            num = num * &base + BigUint::from(ch.to_digit(radix).expect("integer digit"));
        }
        let mut den = BigUint::one();
        for ch in fp.chars() {
            num = num * &base + BigUint::from(ch.to_digit(radix).expect("fraction digit"));
            den *= &base;
        }
        (num, den)
    }

    /// Independent check that the emitted string re-parses to exactly `x`:
    /// the exact value must lie in x's round-to-nearest-even interval.
    fn rounds_to(x: f64, s: &str, radix: u32) -> bool {
        assert_eq!(s.starts_with('-'), x < 0.0, "sign mismatch for {s} / {x:e}");
        let (num, den) = exact_value(s, radix);
        let a = x.abs();
        let bits = a.to_bits();
        let (xn, xd) = binary64_ratio(a);
        let (pn, pd) = if bits > 1 {
            binary64_ratio(f64::from_bits(bits - 1))
        } else {
            (BigUint::from(0u8), BigUint::one())
        };
        let (sn, sd) = if bits + 1 == 0x7ff0_0000_0000_0000 {
            (BigUint::one() << 1024usize, BigUint::one())
        } else {
            binary64_ratio(f64::from_bits(bits + 1))
        };
        let ml_num = &xn * &pd + &pn * &xd;
        let ml_den = (&xd * &pd) << 1usize;
        let mu_num = &xn * &sd + &sn * &xd;
        let mu_den = (&xd * &sd) << 1usize;
        let above_low = &num * &ml_den > &ml_num * &den;
        let below_high = &num * &mu_den < &mu_num * &den;
        if above_low && below_high {
            return true;
        }
        if bits & 1 == 0 {
            let at_low = &num * &ml_den == &ml_num * &den;
            let at_high = &num * &mu_den == &mu_num * &den;
            return at_low || at_high;
        }
        false
    }

    #[test]
    fn radix_large_magnitudes_are_exact() {
        // Exact hex expansion of 1e300: 1e300 = m * 2^944, so the low 944 bits
        // are zero and the digit string is exactly what node prints.
        let s = js_number_to_string_radix(1e300, 16);
        assert_eq!(s.len(), 250, "{s}");
        assert!(s.starts_with("17e43c8800759c"), "{s}");
        assert!(s["17e43c8800759c".len()..].bytes().all(|b| b == b'0'), "{s}");
        // 2^129 must not saturate: one digit followed by 129 zeroes.
        let s = js_number_to_string_radix(2f64.powi(129), 2);
        assert_eq!(s, format!("1{}", "0".repeat(129)));
        assert_eq!(js_number_to_string_radix(1e21, 16), "3635c9adc5dea00000");
        // Base 36 is not a power of two, so 10^21 is exact digit by digit and
        // its low digit is significant (node prints trailing zeroes here).
        let s = js_number_to_string_radix(1e21, 36);
        assert_eq!(s, "5v1j4f4ds79m9s");
        assert!(!s.ends_with('0'));
        assert!(rounds_to(1e21, &s, 36));
        let s = js_number_to_string_radix(1e300, 36);
        assert!(rounds_to(1e300, &s, 36));
        assert_eq!(s.len(), 193, "{s}");
        for (v, r) in [(1e300, 16), (1e300, 36), (2f64.powi(129), 2), (1e21, 36)] {
            assert!(rounds_to(v, &js_number_to_string_radix(v, r), r), "{v:e} r{r}");
        }
    }

    #[test]
    fn radix_fractions_round_trip() {
        // (1 + eps) in base 2 must keep the last mantissa bit.
        let s = js_number_to_string_radix(1.0 + f64::EPSILON, 2);
        assert_eq!(s, format!("1.{}1", "0".repeat(51)), "{s}");
        assert_ne!(s, "1");
        assert!(rounds_to(1.0 + f64::EPSILON, &s, 2));
        assert_eq!(js_number_to_string_radix(0.1, 16), "0.1999999999999a");
        assert_eq!(js_number_to_string_radix(0.5, 2), "0.1");
        assert_eq!(js_number_to_string_radix(0.25, 16), "0.4");
        assert_eq!(js_number_to_string_radix(0.125, 8), "0.1");
        assert_eq!(js_number_to_string_radix(255.5, 16), "ff.8");
        assert_eq!(js_number_to_string_radix(-255.5, 16), "-ff.8");
        // Subnormals: the exact expansion, not a rounded-away zero.
        let s = js_number_to_string_radix(5e-324, 16);
        assert!(s.ends_with('4'), "{s}");
        assert_eq!(s.len(), 271);
        assert!(rounds_to(5e-324, &s, 16));
        let s = js_number_to_string_radix(1e-320, 16);
        assert!(s.ends_with("1fa"), "{s}");
        assert!(rounds_to(1e-320, &s, 16));
        // 1/3 is closest to 0.c in base 36, one significant digit.
        assert_eq!(js_number_to_string_radix(1.0 / 3.0, 36), "0.c");
    }

    #[test]
    fn radix_ten_and_specials_unchanged() {
        for v in [0.0, -0.0, 1.0, 0.1, 1e21, 1e300, 5e-324, -2.5, 1.0 / 3.0] {
            assert_eq!(js_number_to_string_radix(v, 10), js_number_to_string(v));
        }
        assert_eq!(js_number_to_string_radix(f64::NAN, 16), "NaN");
        assert_eq!(js_number_to_string_radix(f64::INFINITY, 2), "Infinity");
        assert_eq!(js_number_to_string_radix(f64::NEG_INFINITY, 36), "-Infinity");
        assert_eq!(js_number_to_string_radix(-0.0, 16), "0");
        assert_eq!(js_number_to_string_radix(0.0, 36), "0");
        assert_eq!(js_number_to_string_radix(256.0, 16), "100");
        assert_eq!(js_number_to_string_radix(255.0, 16), "ff");
    }

    #[test]
    fn radix_property_round_trip() {
        let radixes = [2u32, 3, 7, 8, 16, 36];
        let mut extra: Vec<f64> = vec![
            0.1, 1.0 / 3.0, 2.0 / 3.0, 1e-7, 1e-320, 5e-324, 1e300, f64::MAX,
            1.0000000000000002, 1e21, 1e22, 1e19, 123456789012345678.0, 255.5,
            0.0625, 2.5, 4294967296.0, 1e30, 1e-30, 3.14159265358979, 1e100, 7e-45,
            -0.1, -1e300, -5e-324, -123456.789,
        ];
        for k in 0..10 {
            extra.push(2f64.powi(53 + k));
            extra.push(f64::from_bits(1u64 << k));
        }
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        for _ in 0..360 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            extra.push(f64::from_bits(state | 0x0010_0000_0000_0000));
            extra.push(f64::from_bits(state & 0x800f_ffff_ffff_ffff));
        }
        let mut checked = 0usize;
        for &v in &extra {
            if !v.is_finite() || v == 0.0 {
                continue;
            }
            for &r in &radixes {
                let s = js_number_to_string_radix(v, r);
                assert!(rounds_to(v, &s, r), "radix {r}: {v:e} -> {s}");
                assert!(!s.ends_with('.'), "{s}");
                checked += 1;
            }
        }
        assert!(checked > 2000, "only {checked} conversions checked");
    }
}

// ---------------------------------------------------------------------------
// Date arithmetic (ES §21.4): the time value is milliseconds since
// 1970-01-01T00:00:00Z. Civil conversions use Howard Hinnant's
// days_from_civil/civil_from_days. The engine runs with TZ=UTC, so the
// "local" getters answer the UTC fields.
// ---------------------------------------------------------------------------

use crate::runtime::date::{date_fields,date_parse,date_to_iso_string,date_to_string,date_to_date_string,date_to_time_string,date_to_utc_string,time_clip,days_from_civil,make_day,make_time,make_date};
