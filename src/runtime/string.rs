//! Backend-independent UTF-16 code-unit range semantics, extracted from
//! reference/interpreter/utf16_string.rs. No AST, VM, or LLVM dependency.
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceKind { Slice, Substring, Substr }

/// Inputs are already converted to integer indices by the caller.
pub fn slice_range(length: usize, a: i64, b: i64, kind: SliceKind) -> Range<usize> {
    let len = length as i64;
    let relative = |i: i64| if i < 0 { len.saturating_add(i).max(0) } else { i.min(len) };
    let (a,b) = match kind {
        SliceKind::Slice => (relative(a), relative(b)),
        SliceKind::Substring => { let (a,b)=(a.clamp(0,len),b.clamp(0,len)); (a.min(b),a.max(b)) },
        SliceKind::Substr => { let a=relative(a); (a,a.saturating_add(b.max(0)).min(len)) },
    };
    a as usize..b.max(a) as usize
}

/// Return a borrowed UTF-8 slice when a UTF-16 code-unit range falls
/// on Unicode scalar boundaries. A cut through a surrogate pair returns
/// None so the caller can use the lossless UTF-16 path instead.
///
/// Even an empty slice *within* a surrogate pair is valid (it produces "").
/// This helper never allocates, never decodes replacement characters and
/// never invokes guest code.
pub fn utf8_slice_units(s: &str, range: Range<usize>) -> Option<&str> {
    if range.start > range.end {
        return None;
    }
    if range.is_empty() {
        return (range.start <= s.encode_utf16().count()).then_some("");
    }
    let mut units = 0;
    let mut byte_start = None;
    for (byte, c) in s.char_indices() {
        if units == range.start {
            byte_start = Some(byte);
        }
        if units == range.end {
            return byte_start.map(|start| &s[start..byte]);
        }
        units += c.len_utf16();
        // A split surrogate pair cannot be represented as a Rust &str.
        if units > range.start && byte_start.is_none() || units > range.end {
            return None;
        }
    }
    if units == range.end {
        return byte_start.map(|start| &s[start..]);
    }
    None
}


/// Search well-formed UTF-8 with ECMAScript UTF-16 code-unit offsets.
/// An unpaired-surrogate needle or haystack must use the generic UTF-16 path.
pub fn utf8_search_units(haystack: &str, needle: &str, from: usize, reverse: bool) -> Option<usize> {
    if needle.is_empty() {
        // Stop as soon as the requested code-unit position is reached.
        let mut len=0usize;
        for ch in haystack.chars() {
            len+=ch.len_utf16();
            if len>=from {return Some(from);}
        }
        return Some(len);
    }
    if haystack.is_empty() { return None; }
    if reverse {
        // Every UTF-16 position is within the byte range, so no
        // UTF-16 position scan is required for an unrestricted search.
        if from>=haystack.len() {
            let byte=haystack.rfind(needle)?;
            return Some(haystack[..byte].encode_utf16().count());
        }
        // The candidate must START at or before from. A code-unit position
        // inside a surrogate pair admits its scalar start for lastIndexOf.
        let mut units=0usize;
        let mut eligible_byte=0usize;
        for (byte,ch) in haystack.char_indices() {
            if units>from { break; }
            eligible_byte=byte;
            units+=ch.len_utf16();
        }
        // Bound the prefix, not an iterator of nonoverlapping matches:
        // rfind must still find overlapping candidates (aaa, aa, from 0).
        let mut end=eligible_byte.saturating_add(needle.len()).min(haystack.len());
        while !haystack.is_char_boundary(end) { end-=1; }
        let byte=haystack[..end].rfind(needle)?;
        Some(haystack[..byte].encode_utf16().count())
    } else {
        // If from is the low surrogate, start after that whole scalar.
        let mut units=0usize;
        let mut start_byte=haystack.len();
        for (byte,ch) in haystack.char_indices() {
            if units>=from { start_byte=byte; break; }
            units+=ch.len_utf16();
        }
        let byte=start_byte+haystack[start_byte..].find(needle)?;
        Some(haystack[..byte].encode_utf16().count())
    }
}

/// Boolean-only fast search for well-formed String.prototype.includes.
/// Positions are UTF-16 code units; never start within a surrogate pair.
pub fn utf8_contains_units(haystack:&str, needle:&str, from:usize)->bool {
    if needle.is_empty() {return true;}
    let mut units=0usize;
    for (byte,ch) in haystack.char_indices() {
        if units>=from {return haystack[byte..].contains(needle);}
        units+=ch.len_utf16();
    }
    false
}

/// UTF-16-positioned String.prototype.startsWith over well-formed UTF-8.
pub fn utf8_starts_with_units(haystack:&str,needle:&str,from:usize)->bool {
    if needle.is_empty(){return true;}
    if from==0{return haystack.starts_with(needle);}
    let mut units=0usize;
    for (byte,ch) in haystack.char_indices(){
        if units==from{return haystack[byte..].starts_with(needle);}
        if units>from{return false;}
        units+=ch.len_utf16();
    }
    false
}

/// UTF-16-positioned String.prototype.endsWith over well-formed UTF-8.
pub fn utf8_ends_with_units(haystack:&str,needle:&str,end:usize)->bool {
    if needle.is_empty(){return true;}
    if end>=haystack.len(){return haystack.ends_with(needle);}
    let mut units=0usize;
    for (byte,ch) in haystack.char_indices(){
        if units==end{return haystack[..byte].ends_with(needle);}
        if units>end{return false;}
        units+=ch.len_utf16();
    }
    if end>=units{haystack.ends_with(needle)}else{false}
}

/// Maximum String length accepted by the current runtime. This is a
/// resource limit, not ToLength's ECMAScript 2**53-1 conversion ceiling.
pub const MAX_STRING_CODE_UNITS: usize = 536_870_911;

/// ECMAScript StringPad after all observable coercions have completed.
/// Input and output are lossless UTF-16; truncation may produce a lone
/// surrogate. May allocate, but calls no guest code and has no heap pointers.
pub fn pad_units(source: &[u16], target: usize, fill: &[u16], start: bool)
    -> Result<Vec<u16>, String>
{
    if target <= source.len() || fill.is_empty() {
        return Ok(source.to_vec());
    }
    if target > MAX_STRING_CODE_UNITS {
        return Err("RangeError: Invalid string length".into());
    }
    let need = target - source.len();
    let mut result = Vec::new();
    result.try_reserve_exact(target)
        .map_err(|_| "RangeError: Invalid string length".to_string())?;
    if !start {
        result.extend_from_slice(source);
    }
    // Copy repeated UTF-16 slices rather than decoding Unicode scalars or
    // repeatedly allocating intermediate string representations.
    let mut left = need;
    while left != 0 {
        let take = left.min(fill.len());
        result.extend_from_slice(&fill[..take]);
        left -= take;
    }
    if start {
        result.extend_from_slice(source);
    }
    Ok(result)
}

/// Return the Unicode code point beginning at an ECMAScript code-unit index.
pub fn code_point_at(units:&[u16],i:usize)->Option<u32>{
    let x=*units.get(i)?;
    Some(if (0xd800..=0xdbff).contains(&x) {
        match units.get(i+1){
            Some(y) if (0xdc00..=0xdfff).contains(y)=>0x10000+((x as u32-0xd800)<<10)+(*y as u32-0xdc00),
            _=>x as u32,
        }
    }else{x as u32})
}
pub fn matches_at(units:&[u16],needle:&[u16],i:usize)->bool{
    units.get(i..i.saturating_add(needle.len())).is_some_and(|s|s==needle)
}
pub fn search(units:&[u16],needle:&[u16],from:usize,reverse:bool)->Option<usize>{
    let from=from.min(units.len());
    if needle.is_empty() { return Some(from); }
    if needle.len()>units.len() { return None; }
    // Small patterns and small strings avoid constructing a prefix table.
    if needle.len()<8 || units.len()<128 {
        return if reverse{(0..=from).rev().find(|i|matches_at(units,needle,*i))}
        else{(from..=units.len()).find(|i|matches_at(units,needle,*i))};
    }

    // For lastIndexOf, check the latest 32 *valid* start positions first.
    // Positive searches near the end then retain the old short-circuit
    // behavior instead of scanning the entire prefix with KMP.
    let reverse_cutoff=if reverse {
        let latest=from.min(units.len()-needle.len());
        let first=latest.saturating_sub(31);
        for at in (first..=latest).rev() {
            if matches_at(units,needle,at) {return Some(at);}
        }
        if first==0 {return None;}
        first-1
    }else{from};

    // KMP over UTF-16 *code units*: O(haystack + needle), including repeated
    // prefixes such as "aaaa...ab". No conversion to UTF-8, so lone
    // surrogates and reverse-search start-index semantics remain intact.
    // A short prefix table fits on the stack; the common 8..32-unit
    // search must not allocate merely to run KMP.
    let mut inline_prefix=[0usize;32];
    let mut heap_prefix=Vec::new();
    let prefix:&mut [usize]=if needle.len()<=inline_prefix.len(){
        &mut inline_prefix[..needle.len()]
    }else{
        heap_prefix.resize(needle.len(),0);
        &mut heap_prefix
    };
    let mut matched=0usize;
    for i in 1..needle.len() {
        while matched>0 && needle[i]!=needle[matched] { matched=prefix[matched-1]; }
        if needle[i]==needle[matched] { matched+=1; }
        prefix[i]=matched;
    }
    // lastIndexOf(from) allows a match STARTING at from even if it ends
    // beyond from. Search the extra needle.len()-1 code units as well.
    let end=if reverse { reverse_cutoff.saturating_add(needle.len()).min(units.len()) }
        else { units.len() };
    let start=if reverse { 0 } else { from };
    let mut matched=0usize;
    let mut last=None;
    for (offset,&unit) in units[start..end].iter().enumerate() {
        while matched>0 && unit!=needle[matched] { matched=prefix[matched-1]; }
        if unit==needle[matched] { matched+=1; }
        if matched==needle.len() {
            let at=start+offset+1-needle.len();
            if !reverse { return Some(at); }
            if at<=reverse_cutoff { last=Some(at); }
            matched=prefix[matched-1];
        }
    }
    last
}


// Fixed-width hexadecimal escapes write directly into the destination.
// format! on each escaped byte/surrogate used to allocate a temporary String.
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_hex_byte(out: &mut String, b: u8, hex: &[u8; 16]) {
    out.push(hex[(b >> 4) as usize] as char);
    out.push(hex[(b & 0xf) as usize] as char);
}

#[inline]
fn push_hex_u16(out: &mut String, u: u16, hex: &[u8; 16]) {
    out.push(hex[((u >> 12) & 0xf) as usize] as char);
    out.push(hex[((u >> 8) & 0xf) as usize] as char);
    out.push(hex[((u >> 4) & 0xf) as usize] as char);
    out.push(hex[(u & 0xf) as usize] as char);
}

/// encodeURIComponent/encodeURI.
pub fn uri_encode(s: &str, is_uri: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')' => {
                out.push(b as char)
            }
            b if is_uri && matches!(b, b';' | b'/' | b'?' | b':' | b'@' | b'&' | b'=' | b'+' | b'$' | b',' | b'#') => {
                out.push(b as char)
            }
            _ => { out.push('%'); push_hex_byte(&mut out,b,HEX_UPPER); },
        }
    }
    out
}

/// decodeURIComponent/decodeURI (percent-decoding, UTF-8 aware).
pub fn uri_decode(s:&str,is_uri:bool)->Result<String,String>{
    fn hex(b:u8)->Option<u8>{match b{b'0'..=b'9'=>Some(b-b'0'),b'a'..=b'f'=>Some(b-b'a'+10),b'A'..=b'F'=>Some(b-b'A'+10),_=>None}}
    fn octet(b:&[u8],i:usize)->Option<u8>{
        if b.get(i)!=Some(&b'%'){return None;}
        Some(hex(*b.get(i+1)?)?*16+hex(*b.get(i+2)?)?)
    }
    let b=s.as_bytes();let mut i=0;let mut out=Vec::with_capacity(b.len());
    let err=||"URIError: URI malformed".to_owned();
    while i<b.len(){
        if b[i]!=b'%' {out.push(b[i]);i+=1;continue;}
        let first=octet(b,i).ok_or_else(err)?;
        if first<128{
            if is_uri&&b";/?:@&=+$,#".contains(&first){out.extend_from_slice(&b[i..i+3]);}else{out.push(first);}
            i+=3;continue;
        }
        let n=match first{0xc2..=0xdf=>2,0xe0..=0xef=>3,0xf0..=0xf4=>4,_=>return Err(err())};
        let mut seq=[0u8;4];seq[0]=first;
        for j in 1..n{seq[j]=octet(b,i+j*3).ok_or_else(err)?;}
        std::str::from_utf8(&seq[..n]).map_err(|_|err())?;
        out.extend_from_slice(&seq[..n]);i+=n*3;
    }
    String::from_utf8(out).map_err(|_|err())
}

// The percent sequences are UTF-8, but unescaped input units are copied
// verbatim, including isolated surrogates.
pub fn uri_decode_units(s:&[u16],is_uri:bool)->Result<Vec<u16>,String>{
    let mut out=Vec::with_capacity(s.len());
    let mut i=0usize;
    while i<s.len(){
        if s[i]!=37 {out.push(s[i]);i+=1;continue;}
        let start=i;
        while i<s.len()&&s[i]==37{
            if i+2>=s.len()||s[i+1]>127||s[i+2]>127{return Err("URIError: URI malformed".into());}
            i+=3;
        }
        let segment=String::from_utf16(&s[start..i]).map_err(|_|"URIError: URI malformed")?;
        out.extend(uri_decode(&segment,is_uri)?.encode_utf16());
    }
    Ok(out)
}

/// Annex B escape operates on UTF-16 code units, not Unicode scalars.
pub fn legacy_escape(units: &[u16]) -> String {
    let mut out=String::with_capacity(units.len());
    for &u in units{
        if u<128&&((u as u8).is_ascii_alphanumeric()||b"@*_+-./".contains(&(u as u8))){out.push(u as u8 as char);}
        else if u<256{out.push('%');push_hex_byte(&mut out,u as u8,HEX_UPPER);}
        else{out.push_str("%u");push_hex_u16(&mut out,u,HEX_UPPER);}
    }
    out
}
/// Annex B unescape leaves malformed escapes and literal units unchanged.
pub fn legacy_unescape(input: &[u16]) -> Vec<u16> {
    let mut out=Vec::with_capacity(input.len());let mut i=0;
    while i<input.len(){
        if input[i]==37{
            let (start,n)=if input.get(i+1)==Some(&117){(i+2,4)}else{(i+1,2)};
            if let Some(slice)=input.get(start..start+n){
                let v=slice.iter().try_fold(0u16,|a,&u|char::from_u32(u as u32).and_then(|c|c.to_digit(16)).map(|d|a*16+d as u16));
                if let Some(v)=v{out.push(v);i=start+n;continue;}
            }
        }
        out.push(input[i]);i+=1;
    }
    out
}

pub fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        push_json_char(&mut out, c);
    }
    out.push('"');
    out
}

fn push_json_char(out: &mut String, c: char) {
    match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => { out.push_str("\\u00"); push_hex_byte(out,c as u8,HEX_LOWER); },
            c => out.push(c),
        }
}

/// Well-formed JSON.stringify escapes each isolated surrogate.
pub fn json_quote_units(units: &[u16]) -> String {
    let mut out=String::with_capacity(units.len().saturating_add(2));
    out.push('"');
    for c in char::decode_utf16(units.iter().copied()) {
        match c {
            Ok(c)=>push_json_char(&mut out,c),
            Err(e)=>{out.push_str("\\u");push_hex_u16(&mut out,e.unpaired_surrogate(),HEX_LOWER);},
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_width_hex_digits_match_original_formatting() {
        for b in 0..=u8::MAX {
            let mut upper=String::new();
            push_hex_byte(&mut upper,b,HEX_UPPER);
            assert_eq!(upper,format!("{b:02X}"));
            let mut lower=String::new();
            push_hex_byte(&mut lower,b,HEX_LOWER);
            assert_eq!(lower,format!("{b:02x}"));
        }
        for u in 0..=u16::MAX {
            let mut upper=String::new();
            push_hex_u16(&mut upper,u,HEX_UPPER);
            assert_eq!(upper,format!("{u:04X}"));
            let mut lower=String::new();
            push_hex_u16(&mut lower,u,HEX_LOWER);
            assert_eq!(lower,format!("{u:04x}"));
        }
    }
    #[test]
    fn well_formed_json_quoting() {
        assert_eq!(json_quote("a\"\\\n\u{1}"),r#""a\"\\\n\u0001""#);
        assert_eq!(json_quote_units(&[0xd800,0x61,0xdc00]),r#""\ud800a\udc00""#);
        assert_eq!(json_quote_units(&[0xd83d,0xde00]),"\"😀\"");
        let s="a😀\u{2028}\0";
        assert_eq!(json_quote_units(&s.encode_utf16().collect::<Vec<_>>()),json_quote(s));
    }
    #[test]
    fn legacy_escape_code_units() {
        assert_eq!(legacy_escape(&[0xd83d,0xde00]),"%uD83D%uDE00");
        assert_eq!(legacy_escape(&[0xd800]),"%uD800");
        assert_eq!(legacy_escape(&[65,32,0xe9,0x100]),"A%20%E9%u0100");
        assert_eq!(legacy_unescape(&"%uD800%uDC00".encode_utf16().collect::<Vec<_>>()),vec![0xd800,0xdc00]);
        assert_eq!(legacy_unescape(&[0xd800,37,52,49]),vec![0xd800,65]);
        let invalid="%u12%GG%";
        assert_eq!(legacy_unescape(&invalid.encode_utf16().collect::<Vec<_>>()),invalid.encode_utf16().collect::<Vec<_>>());
    }
    #[test]
    fn shared_uri_semantics() {
        assert_eq!(uri_encode("a/😀?#",true),"a/%F0%9F%98%80?#");
        assert_eq!(uri_encode("a/😀?#",false),"a%2F%F0%9F%98%80%3F%23");
        assert_eq!(uri_decode("%2f%3F%23%41",true).unwrap(),"%2f%3F%23A");
        assert_eq!(uri_decode("%2f%3F%23%41",false).unwrap(),"/?#A");
        assert_eq!(uri_decode("%F0%9F%98%80",false).unwrap(),"😀");
        for malformed in ["%", "%A", "%GG", "%é", "%C0%80", "%ED%A0%80", "%F4%90%80%80", "%E2%82"] {
            assert!(uri_decode(malformed,false).is_err(), "{malformed:?}");
        }
        assert_eq!(uri_decode_units(&[0xd800,37,52,49,0xdc00],false).unwrap(),vec![0xd800,65,0xdc00]);
    }
    #[test]
    fn long_utf16_search_matches_original_reference() {
        fn reference(h:&[u16],n:&[u16],from:usize,reverse:bool)->Option<usize> {
            let from=from.min(h.len());
            if reverse {(0..=from).rev().find(|&i|matches_at(h,n,i))}
            else {(from..=h.len()).find(|&i|matches_at(h,n,i))}
        }
        // Exercise long repeating prefixes, overlaps, lone surrogates,
        // absent needles, empty needles, reverse matches beyond the from
        // position, and both fast/short and KMP/long boundaries.
        let mut seed=0x3f4a_5b6cu32;
        for length in [0,1,7,8,32,127,128,129,256,513] {
            for mode in 0..4 {
                let mut hay=vec![0u16;length];
                for x in &mut hay {
                    seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *x=match mode {
                        0=>0x61+(seed%2) as u16,
                        1=>0xd800+(seed%24) as u16,
                        2=>0x100+(seed%150) as u16,
                        _=>0x61+(seed%4) as u16,
                    };
                }
                for n_len in [0,1,2,7,8,9,17,48,256] {
                    let mut needle=vec![0x61;n_len];
                    if n_len<=hay.len() && n_len>0 && mode%2==0 {
                        needle.copy_from_slice(&hay[hay.len()-n_len..]);
                    }
                    for from in [0,1,length/2,length,length+5] {
                        for reverse in [false,true] {
                            assert_eq!(
                                search(&hay,&needle,from,reverse),
                                reference(&hay,&needle,from,reverse),
                                "length={length} mode={mode} needle={n_len} from={from} reverse={reverse}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn utf8_match_boolean_helpers_follow_utf16_reference() {
        let sources=["","a","aaa","ababa","a😀b😀a","é中 café",
                     "😀😀😀","αβ😀 café 東京 ñΩ🚀 zk ","🏵️x🏵️"];
        let needles=["","a","aa","aba","é","😀","β","café","東京","🚀","🏵️","none"];
        for source in sources {
            let h:Vec<u16>=source.encode_utf16().collect();
            for needle in needles {
                let n:Vec<u16>=needle.encode_utf16().collect();
                for from in (0..=h.len()+5).chain([usize::MAX]) {
                    let p=from.min(h.len());
                    let inc=search(&h,&n,p,false).is_some();
                    let start=h[p..].starts_with(&n);
                    let end=p>=n.len() && h[p-n.len()..p]==n;
                    assert_eq!(utf8_contains_units(source,needle,from),inc,
                        "contains {source:?} {needle:?} {from}");
                    assert_eq!(utf8_starts_with_units(source,needle,from),start,
                        "starts {source:?} {needle:?} {from}");
                    assert_eq!(utf8_ends_with_units(source,needle,from),end,
                        "ends {source:?} {needle:?} {from}");
                }
            }
        }
    }

    #[test]
    fn utf8_search_units_matches_utf16_reference() {
        let sources=["","aaa","ababa","a😀b😀a","é中 café","😀😀😀",
                     "αβ😀 café 東京 ñΩ🚀 zk ","🏵️x🏵️"];
        let basic=["","a","aa","aba","é","😀","β","café","東京","🚀","🏵️","none"];
        for hay in sources {
            let hu:Vec<u16>=hay.encode_utf16().collect();
            let mut needles=basic.iter().map(|s|s.to_string()).collect::<Vec<_>>();
            let mut boundaries=hay.char_indices().map(|(i,_)|i).collect::<Vec<_>>();
            boundaries.push(hay.len());
            for &start in &boundaries {
                for &end in &boundaries {
                    if end>=start {needles.push(hay[start..end].into());}
                }
            }
            for needle in needles {
                let nu:Vec<u16>=needle.encode_utf16().collect();
                for from in 0..=hu.len()+3 {
                    for reverse in [false,true] {
                        assert_eq!(utf8_search_units(hay,&needle,from,reverse),
                            search(&hu,&nu,from,reverse),
                            "hay={hay:?} needle={needle:?} from={from} reverse={reverse}");
                    }
                }
            }
        }
        assert_eq!(utf8_search_units("aaa","aa",0,true),Some(0));
        assert_eq!(utf8_search_units("aaa","aa",1,true),Some(1));
        assert_eq!(utf8_search_units("a😀😀","😀",2,true),Some(1));
        assert_eq!(utf8_search_units("a😀😀","😀",2,false),Some(3));
    }

    #[test]
    fn utf8_slice_units_covers_all_utf16_boundaries() {
        use crate::runtime::value::Value;
        for s in ["", "ASCII", "é中", "A😀B", "🪷😀café🥀", "\u{00a0} x"] {
            let units: Vec<u16> = s.encode_utf16().collect();
            for start in 0..=units.len() {
                for end in start..=units.len() {
                    let part = utf8_slice_units(s, start..end)
                        .map(|part| Value::String(part.to_owned().into()))
                        .unwrap_or_else(|| Value::from_utf16_units(units[start..end].to_vec()));
                    let expected = Value::from_utf16_units(units[start..end].to_vec());
                    assert_eq!(format!("{part:?}"), format!("{expected:?}"),
                        "s={s:?} range={start}..{end}");
                    if let Some(part) = utf8_slice_units(s, start..end) {
                        // The borrowed fast path may only return a complete
                        // Unicode string, never a lossy surrogate conversion.
                        assert_eq!(part.encode_utf16().collect::<Vec<_>>(),
                            units[start..end]);
                    }
                }
            }
            assert!(utf8_slice_units(s, units.len()+1..units.len()+2).is_none());
            assert!(utf8_slice_units(s, 3..2).is_none());
        }
        assert_eq!(utf8_slice_units("😀", 1..1), Some(""));
        assert_eq!(utf8_slice_units("😀", 0..1), None);
        assert_eq!(utf8_slice_units("😀", 1..2), None);
        assert_eq!(utf8_slice_units("😀", 0..2), Some("😀"));
    }

    #[test]
    fn shared_code_unit_ranges() {
        let u: Vec<u16> = "A😀B".encode_utf16().collect();
        assert_eq!(&u[slice_range(u.len(),1,2,SliceKind::Slice)], &[0xd83d]);
        assert_eq!(&u[slice_range(u.len(),2,3,SliceKind::Substring)], &[0xde00]);
        assert_eq!(slice_range(4,3,1,SliceKind::Slice),3..3);
        assert_eq!(slice_range(4,3,1,SliceKind::Substring),1..3);
        assert_eq!(slice_range(4,i64::MIN,i64::MAX,SliceKind::Slice),0..4);
        assert_eq!(slice_range(4,-2,1,SliceKind::Substr),2..3);
        assert_eq!(code_point_at(&u,1),Some(0x1f600));
        assert_eq!(code_point_at(&u,2),Some(0xde00));
        assert_eq!(code_point_at(&u,4),None);
        assert_eq!(search(&u,&[0xde00],0,false),Some(2));
        assert_eq!(search(&u,&[],4,true),Some(4));
    }
}

/// ECMAScript WhiteSpace and LineTerminator as UTF-16 code units.
/// Rust char::is_whitespace is not a valid substitute: it includes U+0085,
/// which ECMAScript deliberately does not trim.
pub fn js_trim_whitespace(unit:u16)->bool{
    matches!(unit,0x0009..=0x000D|0x0020|0x00A0|0x1680|0x2000..=0x200A|
             0x2028|0x2029|0x202F|0x205F|0x3000|0xFEFF)
}

/// Pure code-unit selection. Backend adapters perform observable ToString
/// before calling; callers preserve unpaired surrogates losslessly.
pub fn trim_units_range(units:&[u16],start:bool,end:bool)->Range<usize>{
    let mut begin=0usize;
    let mut limit=units.len();
    if start{
        while begin<limit && js_trim_whitespace(units[begin]){begin+=1;}
    }
    if end{
        while begin<limit && js_trim_whitespace(units[limit-1]){limit-=1;}
    }
    begin..limit
}

/// Virtual own properties of a String exotic object, shared with the
/// reference interpreter. No per-character storage on the wrapper.
pub fn string_exotic_len(v:&crate::runtime::value::Value)->Option<usize>{
    use crate::runtime::value::Value;
    match v{Value::String(s)=>Some(s.encode_utf16().count()),Value::Utf16String(u)=>Some(u.len()),_=>None}
}
pub fn string_exotic_descriptor(v:&crate::runtime::value::Value,key:&str)->Option<crate::runtime::object::PropertyDesc>{
    use crate::runtime::value::Value;
    let (value,enumerable)=if key=="length"{(Value::Number(string_exotic_len(v)? as f64),false)}
        else{
            let i=crate::runtime::property_key::canonical_index(key)?;
            let u=match v{Value::String(s)=>s.encode_utf16().nth(i),Value::Utf16String(u)=>u.get(i).copied(),_=>None}?;
            (Value::from_utf16_units(vec![u]),true)
        };
    Some(crate::runtime::object::PropertyDesc{value:Some(value),writable:Some(false),enumerable:Some(enumerable),configurable:Some(false),..Default::default()})
}

#[cfg(test)]
mod trim_semantic_tests{
    use super::*;
    #[test]
    fn ecmascript_whitespace_not_rust_whitespace(){
        for u in [0x0009,0x000A,0x000B,0x000C,0x000D,0x0020,0x00A0,0x1680,
            0x2000,0x2001,0x2002,0x2003,0x2004,0x2005,0x2006,0x2007,0x2008,
            0x2009,0x200A,0x2028,0x2029,0x202F,0x205F,0x3000,0xFEFF]{
            assert!(js_trim_whitespace(u),"missing U+{u:04X}");
        }
        for u in [0x0000,0x001C,0x001D,0x001E,0x001F,0x0085,0x180E,
            0x200B,0x2060,0xD800,0xDC00]{
            assert!(!js_trim_whitespace(u),"extra U+{u:04X}");
        }
    }
    #[test]
    fn trim_is_lossless_for_lone_surrogates(){
        let a=[0x0020,0x00A0,0xD800,0x0020,0xDC00,0x2028,0xFEFF];
        assert_eq!(&a[trim_units_range(&a,true,true)],&[0xD800,0x0020,0xDC00]);
        assert_eq!(&a[trim_units_range(&a,true,false)],
            &[0xD800,0x0020,0xDC00,0x2028,0xFEFF]);
        assert_eq!(&a[trim_units_range(&a,false,true)],
            &[0x0020,0x00A0,0xD800,0x0020,0xDC00]);
        assert_eq!(trim_units_range(&[],true,true),0..0);
        assert_eq!(trim_units_range(&[0x2028,0xFEFF],true,true),2..2);
    }
}

#[cfg(test)]
mod agent2_padding_tests {
    use super::*;
    #[test]
    fn preserves_utf16_partial_pairs_and_direction() {
        assert_eq!(pad_units(&[65],3,&[0xd83d,0xde00],true).unwrap(),vec![0xd83d,0xde00,65]);
        assert_eq!(pad_units(&[65],2,&[0xd83d,0xde00],false).unwrap(),vec![65,0xd83d]);
        assert_eq!(pad_units(&[65],5,&[66,67],true).unwrap(),vec![66,67,66,67,65]);
        assert_eq!(pad_units(&[65],5,&[],true).unwrap(),vec![65]);
        assert_eq!(pad_units(&[65],1,&[32],true).unwrap(),vec![65]);
        assert!(pad_units(&[65],MAX_STRING_CODE_UNITS+1,&[32],true).is_err());
    }
}
