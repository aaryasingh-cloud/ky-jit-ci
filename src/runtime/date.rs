//! Canonical Date algorithms migrated from the reference interpreter.
//! Local time follows the established UTC policy.
pub fn date_is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

pub fn date_days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if date_is_leap(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Days since 1970-01-01 for a civil date (proleptic Gregorian).
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let mp = (m as i64 + 9) % 12; // Mar=0 … Feb=11
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe.wrapping_mul(365).wrapping_add(yoe / 4).wrapping_sub(yoe / 100).wrapping_add(doy);
    era.wrapping_mul(146097).wrapping_add(doe).wrapping_sub(719468)
}

/// The civil date (y, m, d) of a day count since 1970-01-01.
pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

const DAY_MS: i64 = 86_400_000;

/// Split a time value into (days, ms-of-day); NaN propagates as NaN parts.
pub fn date_split(t: f64) -> (i64, i64) {
    if !t.is_finite() {
        return (0, 0);
    }
    let days = (t / DAY_MS as f64).floor() as i64;
    let rem = t - days as f64 * DAY_MS as f64;
    let rem = if rem < 0.0 { rem + DAY_MS as f64 } else { rem };
    (days, rem as i64)
}

/// The UTC calendar fields of a time value.
pub fn date_fields(t: f64) -> (i64, u32, u32, u32, u32, u32, u32, u32) {
    let (days, rem) = date_split(t);
    let (y, mo, d) = civil_from_days(days);
    let h = (rem / 3_600_000) as u32;
    let mi = ((rem % 3_600_000) / 60_000) as u32;
    let s = ((rem % 60_000) / 1000) as u32;
    let ms = (rem % 1000) as u32;
    let dow = (days + 4).rem_euclid(7) as u32; // 1970-01-01 was a Thursday
    (y, mo, d, dow, h, mi, s, ms)
}

/// MakeTime from h/m/s/ms (ES §21.4.1.10-ish, UTC).
pub fn make_time(h: i64, mi: i64, s: i64, ms: i64) -> i64 {
    h.wrapping_mul(3_600_000)
        .wrapping_add(mi.wrapping_mul(60_000))
        .wrapping_add(s.wrapping_mul(1000))
        .wrapping_add(ms)
}

/// MakeDay from y/m/d (ES §21.4.1.11): day-of-month 1 plus (d-1) days, which
/// rolls months/years correctly for out-of-range d.
pub fn make_day(y: i64, m: i64, d: i64) -> i64 {
    // Year 0-99 maps to 1900-1999 (ES §21.4.1.12 step 5 / MakeDay).
    let y = if (0..=99).contains(&y) { y + 1900 } else { y };
    let ym = y.wrapping_add(m.div_euclid(12));
    let mn = (m.rem_euclid(12) + 1) as u32;
    days_from_civil(ym, mn, 1).wrapping_add(d.wrapping_sub(1))
}

/// MakeDate from day + time (ES §21.4.1.13).
pub fn make_date(day: i64, time: i64) -> f64 {
    day as f64 * DAY_MS as f64 + time as f64
}

/// ES §21.4.1.14 TimeClip.
pub fn time_clip(t: f64) -> f64 {
    if !t.is_finite() {
        return f64::NAN;
    }
    let t = t.trunc();
    if t.abs() > 8.64e15 {
        return f64::NAN;
    }
    if t==0.0{0.0}else{t}
}

/// ES §21.4.3.2 Date.parse: ISO 8601 first (the only specified format), then
/// a few legacy shapes V8 accepts. Returns ms since epoch or NaN.
pub fn date_parse(s: &str) -> f64 {
    let t = s.trim();
    if t.is_empty() {
        return f64::NAN;
    }
    // ISO: [+-]YYYYYY-MM-DD[THH:mm[:ss[.sss]]][Z|±HH[:]mm]
    if let Some(v) = date_parse_iso(t) {
        return v;
    }
    date_parse_legacy(t)
}

pub fn parse_num(s: &[u8], n: usize) -> Option<i64> {
    if s.len() < n || !s[..n].iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut v: i64 = 0;
    for &b in &s[..n] {
        v = v * 10 + (b - b'0') as i64;
    }
    Some(v)
}

pub fn date_parse_iso(t: &str) -> Option<f64> {
    let b = t.as_bytes();
    let mut i = 0usize;
    let neg = b.first() == Some(&b'-');
    let plus = b.first() == Some(&b'+');
    if neg || plus {
        i += 1;
    }
    let year_len = if neg || plus { 6 } else { 4 };
    let y = parse_num(&b[i..], year_len)?;
    if neg&&y==0{return Some(f64::NAN);}
    let y = if neg { -y } else { y };
    i += year_len;
    if i >= b.len() {
        // Year only: Jan 1 00:00:00 UTC.
        return Some(make_date(days_from_civil(y, 1, 1), 0));
    }
    if b[i] != b'-' {
        return None;
    }
    i += 1;
    let mo = parse_num(&b[i..], 2)?;
    if !(1..=12).contains(&mo){return Some(f64::NAN);}
    i += 2;
    if i >= b.len() {
        return Some(make_date(days_from_civil(y, mo as u32, 1), 0));
    }
    if b[i] != b'-' {
        return None;
    }
    i += 1;
    let d = parse_num(&b[i..], 2)?;
    i += 2;
    let mut h = 0i64;
    let mut mi = 0i64;
    let mut s = 0i64;
    let mut ms = 0i64;
    let mut offset = 0i64;
    if i < b.len() && (b[i] == b'T' || b[i] == b' ') {
        i += 1;
        h = parse_num(&b[i..], 2)?;
        i += 2;
        if i < b.len() && b[i] == b':' {
            i += 1;
            mi = parse_num(&b[i..], 2)?;
            i += 2;
            if i < b.len() && b[i] == b':' {
                i += 1;
                s = parse_num(&b[i..], 2)?;
                i += 2;
                if i < b.len() && b[i] == b'.' {
                    i += 1;
                    let start = i;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                    let frac = &b[start..i];
                    if frac.is_empty(){return Some(f64::NAN);}
                    let mut f: i64 = 0;
                    for (k, &fb) in frac.iter().enumerate() {
                        if k >= 3 {
                            break;
                        }
                        f = f * 10 + (fb - b'0') as i64;
                    }
                    for _ in frac.len()..3 {
                        f *= 10;
                    }
                    ms = f;
                }
            }
        }
        // Time zone: Z or ±HH[:]mm
        if i < b.len() {
            if b[i] == b'Z' {
                i += 1;
            } else if b[i] == b'+' || b[i] == b'-' {
                let sign = if b[i] == b'-' { -1 } else { 1 };
                i += 1;
                let oh = parse_num(&b[i..], 2)?;
                i += 2;
                if i < b.len() && b[i] == b':' {i+=1;}
                let om=parse_num(&b[i..],2)?;
                i+=2;
                if oh>23||om>59{return Some(f64::NAN);}
                offset = sign * (oh * 60 + om) * 60_000;
            }
        }
    }
    if i != b.len() {
        return None;
    }
    if h>24||mi>59||s>59||(h==24&&(mi!=0||s!=0||ms!=0))||mo < 1 || mo > 12 || d < 1 || d > 31 {
        return Some(f64::NAN);
    }
    let day = days_from_civil(y, mo as u32, d as u32);
    Some(time_clip(make_date(day, make_time(h, mi, s, ms)) - offset as f64))
}

const MONTH_NAMES: [&str; 12] = [
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
];

/// Legacy Date.parse shapes V8 accepts: "M/D/YYYY[ H:MM[:SS]]", "Mon D YYYY",
/// "D Mon YYYY", "YYYY/M/D". All read as UTC (TZ=UTC here).
pub fn date_parse_legacy(t:&str)->f64{
    fn parse(t:&str)->Option<f64>{
        // Parenthesized comments may nest; an open trailing comment is
        // ignored, but a stray closing parenthesis is not a date token.
        let mut clean=String::with_capacity(t.len());let mut depth=0usize;
        let mut attached_clock_comment=false;let mut after_comment=false;
        for c in t.chars(){
            if c=='('{
                if depth==0{
                    attached_clock_comment=clean.split_whitespace().last().is_some_and(|s|s.contains(':'))&&
                        clean.chars().last().is_some_and(|x|x.is_ascii_digit());
                    clean.push(' ');
                }
                depth+=1;continue;
            }
            if c==')'{
                if depth==0{return None;}
                depth-=1;if depth==0{after_comment=true;}continue;
            }
            if depth>0{continue;}
            if after_comment&&attached_clock_comment&&c.is_ascii_alphabetic(){return None;}
            after_comment=false;clean.push(c.to_ascii_lowercase());
        }
        let mut nums=Vec::new();let mut month=None;let mut clock=None;
        let mut ampm=None;let mut zone=None;
        let mut seen_date=false;
        let bytes=clean.as_bytes();let mut i=0usize;
        fn number(b:&[u8])->Option<i64>{
            if b.is_empty()||!b.iter().all(u8::is_ascii_digit){return None;}
            std::str::from_utf8(b).ok()?.parse::<i64>().ok()
        }
        while i<bytes.len(){
            let c=bytes[i];
            if c.is_ascii_whitespace()||matches!(c,b','|b'/'){i+=1;continue;}
            if c==b'-'&&clock.is_none()&&zone.is_none(){i+=1;continue;}
            if matches!(c,b'+'|b'-'){
                if clock.is_none()&&zone.is_none(){return None;}
                let sign=if c==b'-'{-1}else{1};i+=1;let start=i;
                while i<bytes.len()&&bytes[i].is_ascii_digit(){i+=1;}
                let raw=number(&bytes[start..i])?;
                let (h,m)=if bytes.get(i)==Some(&b':'){
                    i+=1;let start=i;while i<bytes.len()&&bytes[i].is_ascii_digit(){i+=1;}
                    (raw,number(&bytes[start..i])?)
                }else if i-start<=2{(raw,0)}else{(raw/100,raw%100)};
                if h>23||m>59{return None;}
                zone=Some(sign*(h*60+m));continue;
            }
            if c.is_ascii_digit(){
                let start=i;while i<bytes.len()&&bytes[i].is_ascii_digit(){i+=1;}
                let n=number(&bytes[start..i])?;
                if bytes.get(i)==Some(&b':'){
                    if clock.is_some(){return None;}
                    i+=1;let start=i;while i<bytes.len()&&bytes[i].is_ascii_digit(){i+=1;}
                    let min=number(&bytes[start..i])?;
                    let mut sec=0;let mut ms=0;
                    if bytes.get(i)==Some(&b':'){
                        i+=1;let start=i;while i<bytes.len()&&bytes[i].is_ascii_digit(){i+=1;}
                        sec=number(&bytes[start..i])?;
                        if bytes.get(i)==Some(&b'.'){
                            i+=1;let start=i;while i<bytes.len()&&bytes[i].is_ascii_digit(){i+=1;}
                            if i==start{return None;}
                            for k in 0..3{ms=ms*10+bytes.get(start+k).filter(|_|start+k<i).map_or(0,|x|(*x-b'0')as i64);}
                        }
                    }
                    if bytes.get(i).is_some_and(u8::is_ascii_alphabetic){return None;}
                    clock=Some((n,min,sec,ms));
                }else{
                    if n>1_000_000{return None;}
                    nums.push(n);if nums.len()>3{return None;}
                    seen_date=true;
                }
                continue;
            }
            if c.is_ascii_alphabetic(){
                let start=i;while i<bytes.len()&&bytes[i].is_ascii_alphabetic(){i+=1;}
                let word=std::str::from_utf8(&bytes[start..i]).ok()?;
                if let Some(m)=MONTH_NAMES.iter().position(|m|word.starts_with(m)){
                    if month.is_some(){return None;}month=Some(m as i64+1);seen_date=true;continue;
                }
                if matches!(word,"am"|"pm"){
                    if clock.is_none()||ampm.is_some(){return None;}ampm=Some(word=="pm");continue;
                }
                let tz=match word{
                    "z"|"ut"|"utc"|"gmt"=>Some(0),
                    "est"=>Some(-300),"edt"=>Some(-240),"cst"=>Some(-360),"cdt"=>Some(-300),
                    "mst"=>Some(-420),"mdt"=>Some(-360),"pst"=>Some(-480),"pdt"=>Some(-420),_=>None,
                };
                if let Some(tz)=tz{if zone.is_some(){return None;}zone=Some(tz);continue;}
                // Weekday labels are advisory. Only admit weekday prefixes
                // before the first actual calendar component.
                if !seen_date&&word.len()>=2&&["sunday","monday","tuesday","wednesday","thursday","friday","saturday"].iter().any(|day|day.starts_with(word)||word.starts_with(&day[..3])){continue;}
                return None;
            }
            if c==b'.'&&clock.is_none(){i+=1;continue;}
            return None;
        }
        let (mut y,mo,d)=if let Some(mo)=month{
            match nums.as_slice(){
                [n] if *n>31||*n==0=>(*n,mo,1),
                [n]=>(2001,mo,*n),
                [a,b] if *a>31||*a==0=>(*a,mo,*b),
                [a,b]=>(*b,mo,*a),
                _=>return None,
            }
        }else{
            match nums.as_slice(){
                [a,b,c] if *a>31||*a==0=>(*a,*b,*c),
                [a,b,c]=>(*c,*a,*b),
                _=>return None,
            }
        };
        if (0..=49).contains(&y){y+=2000;}else if (50..=99).contains(&y){y+=1900;}
        if !(1..=12).contains(&mo)||!(1..=31).contains(&d){return None;}
        let (mut h,m,s,ms)=clock.unwrap_or((0,0,0,0));
        if let Some(pm)=ampm{
            if h>12{return None;}h=h%12+if pm{12}else{0};
        }
        if h>24||m>59||s>59||(h==24&&(m!=0||s!=0||ms!=0)){return None;}
        Some(time_clip(make_date(days_from_civil(y,mo as u32,d as u32),make_time(h,m,s,ms))-zone.unwrap_or(0)as f64*60_000.))
    }
    parse(t).unwrap_or(f64::NAN)
}

const WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

/// Capitalized month name for display ("Jan"…"Dec"); MONTH_NAMES stays
/// lowercase for parsing.
pub fn month_name(m: u32) -> &'static str {
    const CAP: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    CAP[((m - 1) % 12) as usize]
}

pub fn date_year_string(y:i64)->String{
    if y<0{format!("-{:04}",y.unsigned_abs())}else{format!("{y:04}")}
}

/// V8's Date.prototype.toString at TZ=UTC.
pub fn date_to_string(t: f64) -> String {
    if !t.is_finite() {
        return "Invalid Date".to_string();
    }
    let (y, mo, d, dow, h, mi, s, _ms) = date_fields(t);
    format!(
        "{} {} {:02} {} {:02}:{:02}:{:02} GMT+0000 (Coordinated Universal Time)",
        WEEKDAYS[dow as usize],
        month_name(mo),
        d,
        date_year_string(y),
        h,
        mi,
        s
    )
}

pub fn date_to_utc_string(t: f64) -> String {
    if !t.is_finite() {
        return "Invalid Date".to_string();
    }
    let (y, mo, d, dow, h, mi, s, _ms) = date_fields(t);
    format!(
        "{}, {:02} {} {} {:02}:{:02}:{:02} GMT",
        WEEKDAYS[dow as usize],
        d,
        month_name(mo),
        date_year_string(y),
        h,
        mi,
        s
    )
}

pub fn date_to_date_string(t: f64) -> String {
    if !t.is_finite() {
        return "Invalid Date".to_string();
    }
    let (y, mo, d, dow, _h, _mi, _s, _ms) = date_fields(t);
    format!(
        "{} {} {:02} {}",
        WEEKDAYS[dow as usize],
        month_name(mo),
        d,
        date_year_string(y)
    )
}

pub fn date_to_time_string(t: f64) -> String {
    if !t.is_finite() {
        return "Invalid Date".to_string();
    }
    let (_y, _mo, _d, _dow, h, mi, s, _ms) = date_fields(t);
    format!("{:02}:{:02}:{:02} GMT+0000 (Coordinated Universal Time)", h, mi, s)
}

/// ES §21.4.4.36 Date.prototype.toISOString.
pub fn date_to_iso_string(t: f64) -> Result<String, String> {
    if !t.is_finite() {
        return Err("RangeError: Invalid time value".into());
    }
    let (y, mo, d, _dow, h, mi, s, ms) = date_fields(t);
    let ys = if (0..=9999).contains(&y) {
        format!("{:04}", y)
    } else {
        format!("{:+07}", y)
    };
    Ok(format!(
        "{}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        ys, mo, d, h, mi, s, ms
    ))
}


pub const METHODS:&[&str]=&["toString","toDateString","toTimeString","toLocaleString","toLocaleDateString","toLocaleTimeString","valueOf","getTime","getFullYear","getUTCFullYear","getMonth","getUTCMonth","getDate","getUTCDate","getDay","getUTCDay","getHours","getUTCHours","getMinutes","getUTCMinutes","getSeconds","getUTCSeconds","getMilliseconds","getUTCMilliseconds","getTimezoneOffset","setTime","setMilliseconds","setUTCMilliseconds","setSeconds","setUTCSeconds","setMinutes","setUTCMinutes","setHours","setUTCHours","setDate","setUTCDate","setMonth","setUTCMonth","setFullYear","setUTCFullYear","toUTCString","toGMTString","toISOString","toJSON","getYear","setYear","toTemporalInstant"];

pub fn now()->f64{
    use std::time::{SystemTime,UNIX_EPOCH};
    match SystemTime::now().duration_since(UNIX_EPOCH){Ok(d)=>d.as_millis() as f64,Err(e)=>-(e.duration().as_millis() as f64)}
}
// MakeDay uses normalized month and *does not* apply the constructor's
// MakeFullYear conversion. Keep intermediate arithmetic in Number space:
// huge inputs cannot wrap around into an apparently valid date.
pub fn compose(y:f64,m:f64,d:f64,h:f64,min:f64,s:f64,ms:f64)->f64{
    if [y,m,d,h,min,s,ms].iter().any(|n|!n.is_finite()){return f64::NAN;}
    let(y,m,d,h,min,s,ms)=(y.trunc(),m.trunc(),d.trunc(),h.trunc(),min.trunc(),s.trunc(),ms.trunc());
    let year=y+(m/12.).floor();
    let month=m.rem_euclid(12.) as u32+1;
    // Civil conversion uses i64. Years outside this bound cannot be
    // represented without relying on cancellation of enormous doubles.
    let day=if year.abs()<=1e12{days_from_civil(year as i64,month,1) as f64}
    else{
        let adj=year-if month<=2{1.}else{0.};
        let era=(adj/400.).floor();let yoe=adj-era*400.;
        let mp=((month+9)%12) as f64;
        era*146097.+yoe*365.+(yoe/4.).floor()-(yoe/100.).floor()+((153.*mp+2.)/5.).floor()-719468.
    };
    time_clip((day+d-1.)*86400000.+(h*3600000.+min*60000.+s*1000.+ms))
}
pub fn full_year(y:f64)->f64{let y=y.trunc();if (0. ..=99.).contains(&y){y+1900.}else{y}}

pub fn setter_arity(m:&str)->usize{match m{"setHours"|"setUTCHours"=>4,"setMinutes"|"setUTCMinutes"|"setFullYear"|"setUTCFullYear"=>3,"setSeconds"|"setUTCSeconds"|"setMonth"|"setUTCMonth"=>2,_=>1}}
// Fast, exact integer-calendar subdomain shared by both tiers. This only
// admits normal finite components; overflow and fractional values continue
// through the reference interpreter's original floating-point algorithm.
#[inline]
fn fast_components(nums:&[f64;7])->Option<f64>{
    let within=|x:f64,lo:f64,hi:f64|x>=lo&&x<=hi&&x==x.trunc();
    if !within(nums[0],-10_000.0,10_000.0)
        || !within(nums[1],0.0,11.0)
        || !within(nums[2],1.0,31.0)
        || !within(nums[3],0.0,23.0)
        || !within(nums[4],0.0,59.0)
        || !within(nums[5],0.0,59.0)
        || !within(nums[6],0.0,999.0){return None;}
    let year=if (0.0..=99.0).contains(&nums[0]){nums[0] as i64+1900}else{nums[0] as i64};
    let days=days_from_civil(year,nums[1] as u32+1,nums[2] as u32);
    let milliseconds=(nums[3] as i64)*3_600_000
        +(nums[4] as i64)*60_000+(nums[5] as i64)*1000+nums[6] as i64;
    Some(time_clip(days as f64*86_400_000.0+milliseconds as f64))
}
pub fn components(args:&[f64])->f64{
    let mut nums=[f64::NAN,0.,1.,0.,0.,0.,0.];
    for (i,&v) in args.iter().take(7).enumerate(){nums[i]=v;}
    if let Some(fast)=fast_components(&nums){return fast;}
    compose(full_year(nums[0]),nums[1],nums[2],nums[3],nums[4],nums[5],nums[6])
}
pub fn setter_result(t:f64,m:&str,a:&[f64])->Result<Option<f64>,String>{
    if a.is_empty(){return Err("missing converted Date setter argument".into());}
            // Invalid original dates return NaN without overwriting an
            // observable mutation made by an argument's valueOf.
            if t.is_nan()&&!matches!(m,"setTime"|"setYear"|"setFullYear"|"setUTCFullYear"){
                return Ok(None);
            }
            let arg=|i:usize,d:f64|a.get(i).copied().unwrap_or(d);
            let nt=if m=="setTime"{time_clip(a[0])}
            else if a.iter().any(|x|!x.is_finite())||(!t.is_finite()&&!matches!(m,"setYear"|"setFullYear"|"setUTCFullYear")){f64::NAN}
            else{
                let (y,mo,d,_,h,min,s,ms)=date_fields(if t.is_finite(){t}else{0.});
                let(y,mo,d,h,min,s,ms)=(y as f64,mo as f64-1.,d as f64,h as f64,min as f64,s as f64,ms as f64);
                match m{
                    "setMilliseconds"|"setUTCMilliseconds"=>compose(y,mo,d,h,min,s,a[0]),
                    "setSeconds"|"setUTCSeconds"=>compose(y,mo,d,h,min,a[0],arg(1,ms)),
                    "setMinutes"|"setUTCMinutes"=>compose(y,mo,d,h,a[0],arg(1,s),arg(2,ms)),
                    "setHours"|"setUTCHours"=>compose(y,mo,d,a[0],arg(1,min),arg(2,s),arg(3,ms)),
                    "setDate"|"setUTCDate"=>compose(y,mo,a[0],h,min,s,ms),
                    "setMonth"|"setUTCMonth"=>compose(y,a[0],arg(1,d),h,min,s,ms),
                    "setFullYear"|"setUTCFullYear"=>compose(a[0],arg(1,mo),arg(2,d),h,min,s,ms),
                    "setYear"=>compose(full_year(a[0]),mo,d,h,min,s,ms),
                    _=>return Err("TypeError: unknown Date setter".into())
                }
            };

    Ok(Some(nt))
}

pub fn getter(t:f64,m:&str)->Result<crate::runtime::value::Value,String>{
    use crate::runtime::value::Value;
        let (y,mo,d,dow,h,min,s,ms)=date_fields(t);
        let numeric=|n:f64|Ok(Value::Number(if t.is_finite(){n}else{f64::NAN}));
        match m{
            "toString"=>Ok(Value::String(date_to_string(t).into())),
            "toDateString"=>Ok(Value::String(date_to_date_string(t).into())),
            "toTimeString"=>Ok(Value::String(date_to_time_string(t).into())),
            "toUTCString"|"toGMTString"=>Ok(Value::String(date_to_utc_string(t).into())),
            "toISOString"=>Ok(Value::String(date_to_iso_string(t)?.into())),
            "valueOf"|"getTime"=>numeric(t),
            "getFullYear"|"getUTCFullYear"=>numeric(y as f64),
            "getMonth"|"getUTCMonth"=>numeric(mo as f64-1.),
            "getDate"|"getUTCDate"=>numeric(d as f64),
            "getDay"|"getUTCDay"=>numeric(dow as f64),
            "getHours"|"getUTCHours"=>numeric(h as f64),
            "getMinutes"|"getUTCMinutes"=>numeric(min as f64),
            "getSeconds"|"getUTCSeconds"=>numeric(s as f64),
            "getMilliseconds"|"getUTCMilliseconds"=>numeric(ms as f64),
            "getYear"=>numeric(y as f64-1900.),
            "getTimezoneOffset"=>numeric(0.),
            _=>Err("TypeError: unknown Date method".into())
        }
}
