//! ECMA-402 locale identifier canonicalization using ICU4X CLDR data.
//!
//! JS-observable property access/coercion lives in the reference interpreter;
//! this file handles pure locale normalization, likely subtags, and tag parsing.
//! Do not accept host-locale defaults or silently accept malformed BCP47 tags.
use icu_locale::{Locale,LocaleCanonicalizer,LocaleExpander};
use std::cell::RefCell;
use std::str::FromStr;
// ICU4X provider payloads are not Sync in this release. Keep the heavy
// CLDR tables once per JS worker thread rather than locking/global leaking.
thread_local! {
    static CANONICALIZER:LocaleCanonicalizer=LocaleCanonicalizer::new_extended();
    static EXPANDER:LocaleExpander=LocaleExpander::new_extended();
}
pub fn long_language(tag:&str)->Option<&str>{
    let lang=tag.split('-').next()?;
    ((5..=8).contains(&lang.len())&&lang.bytes().all(|b|b.is_ascii_alphabetic())).then_some(lang)
}
pub fn restore_language(mut canonical:String,long:Option<&str>)->String{
    if let Some(lang)=long{
        let end=canonical.find('-').unwrap_or(canonical.len());
        canonical.replace_range(..end,&lang.to_ascii_lowercase());
    }
    canonical
}
pub fn parse(tag:&str)->Result<Locale,String> {
    if tag.trim()!=tag || tag.is_empty() || tag.contains('_') || tag.contains('\0') {
        return Err("RangeError: invalid language tag".into());
    }
    // ECMA-402 accepts Unicode locale identifiers, not every BCP47
    // grandfathered tag. Validate the latter before alias conversion.
    let alias=match tag.to_ascii_lowercase().as_str(){
        "i-klingon"|"no-bok"|"no-nyn"|"zh-min-nan"|"zh-min"|"en-gb-oed"=>
            return Err("RangeError: invalid Unicode locale identifier".into()),
        "art-lojban"=>"jbo",
        "cel-gaulish"=>"xtg",
        "zh-guoyu"=>"zh",
        "zh-hakka"=>"hak",
        "zh-xiang"=>"hsn",
        _=>tag,
    };
    let data_tag;
    let alias=if let Some(lang)=long_language(alias){
        data_tag=format!("qaa{}",&alias[lang.len()..]);data_tag.as_str()
    }else{alias};
    let mut locale=Locale::from_str(alias)
        .map_err(|_|"RangeError: invalid language tag".to_string())?;
    canonicalize_locale(&mut locale);
    Ok(locale)
}
// ICU4X 2.4 documents missing BCP47 extension aliases. Apply the
// CLDR preferred calendar identifiers in addition to its canonicalizer.
fn canonicalize_locale(locale:&mut Locale){
    use icu_locale::extensions::unicode::{Key,Value};
    #[cfg(test)]
    CANONICALIZE_CALLS.with(|c|c.set(c.get()+1));
    CANONICALIZER.with(|c|{c.canonicalize(locale);});
    // CLDR BCP47 preferred values not canonicalized by ICU4X 2.4.
    for (key,aliases) in [
        ("ca",&[("islamicc","islamic-civil"),("ethiopic-amete-alem","ethioaa")][..]),
        ("kb",&[("yes","true")][..]),("kc",&[("yes","true")][..]),
        ("kh",&[("yes","true")][..]),("kk",&[("yes","true")][..]),("kn",&[("yes","true")][..]),
        ("ks",&[("primary","level1"),("tertiary","level3")][..]),
        ("ms",&[("imperial","uksystem")][..]),
        ("tz",&[("cnckg","cnsha"),("eire","iedub"),("est","papty"),("gmt0","gmt"),("uct","utc"),("zulu","utc")][..]),
    ]{
        let key:Key=key.parse().expect("valid Unicode locale key");
        let alias=locale.extensions.unicode.keywords.get(&key).map(|v|v.to_string());
        if let Some((_,preferred))=aliases.iter().find(|(old,_)|Some(*old)==alias.as_deref()){
            locale.extensions.unicode.keywords.set(key,Value::try_from_str(preferred).expect("valid preferred locale type"));
        }
    }
}
fn maximize_id(id:&mut icu_locale::LanguageIdentifier){
    EXPANDER.with(|e|{e.maximize(id);});
    // UTS 35's final likely-subtag fallback uses the CLDR root triple.
    // ICU4X intentionally leaves bare und unchanged instead.
    if id.language.is_unknown(){
        let root:icu_locale::LanguageIdentifier="en-Latn-US".parse().expect("valid root likely subtags");
        id.language=root.language;
        if id.script.is_none(){id.script=root.script;}
        if id.region.is_none(){id.region=root.region;}
    }
}
pub fn canonical(tag:&str)->Result<String,String> {Ok(restore_language(parse(tag)?.to_string(),long_language(tag)))}
pub fn maximize(tag:&str)->Result<String,String> {
    if long_language(tag).is_some(){return canonical(tag);}
    let mut loc=parse(tag)?;
    maximize_id(&mut loc.id);
    Ok(loc.to_string())
}
pub fn minimize(tag:&str)->Result<String,String> {
    if long_language(tag).is_some(){return canonical(tag);}
    let mut loc=parse(tag)?;
    maximize_id(&mut loc.id);
    EXPANDER.with(|e|{e.minimize(&mut loc.id);});
    Ok(loc.to_string())
}
pub fn base_name(tag:&str)->Result<String,String> {Ok(restore_language(parse(tag)?.id.to_string(),long_language(tag)))}
pub fn language(tag:&str)->Result<String,String>{let loc=parse(tag)?;Ok(long_language(tag).map(str::to_ascii_lowercase).unwrap_or_else(||loc.id.language.as_str().to_string()))}
pub fn script(tag:&str)->Result<Option<String>,String>{
    Ok(parse(tag)?.id.script.map(|s|s.as_str().to_string()))
}
pub fn region(tag:&str)->Result<Option<String>,String>{
    Ok(parse(tag)?.id.region.map(|r|r.as_str().to_string()))
}
/// Unicode extension options, normalized to the BCP47 key/type vocabulary.
/// ECMA-402 options must be validated *before* this pure helper is called.
pub fn extension(tag:&str,key:&str)->Result<Option<String>,String>{
    use icu_locale::extensions::unicode::Key;
    let locale=parse(tag)?;
    let key:Key=key.parse().map_err(|_|"RangeError: invalid Unicode locale key".to_string())?;
    Ok(locale.extensions.unicode.keywords.get(&key).map(|v|{
        let s=v.to_string();if s.is_empty()&&key.as_str()=="kn"{"true".to_owned()}else{s}
    }))
}
// Supplemental CLDR 49 tables are compiled into the engine; they do not
// depend on the host's locale or on runtime network access.
mod locale_tables { include!("intl_data/locale_tables.rs"); }
fn region_prefix(value:&str)->Option<String>{
    let n=if value.as_bytes().first().is_some_and(u8::is_ascii_digit){3}else{2};
    let region=value.get(..n)?;
    if (n==3&&region.bytes().all(|b|b.is_ascii_digit()))||
        (n==2&&region.bytes().all(|b|b.is_ascii_alphabetic())){
        Some(region.to_ascii_uppercase())
    }else{None}
}
pub fn locale_data_region(tag:&str)->Result<String,String>{
    if let Some(r)=extension(tag,"rg")?.and_then(|v|v.strip_suffix("zzzz").and_then(|x|region_prefix(x).filter(|r|r.len()==x.len()))){return Ok(r);}
    if let Some(r)=region(tag)?{return Ok(r);}
    if let Some(r)=extension(tag,"sd")?.and_then(|v|region_prefix(&v)){return Ok(r);}
    Ok(region(&maximize(tag)?)?.unwrap_or("001".into()))
}
fn data_lookup<'a>(table:&'a [(&str,&[&'a str])],key:&str)->Option<&'a [&'a str]>{
    table.binary_search_by_key(&key,|(k,_)|*k).ok().map(|i|table[i].1)
}
pub fn locale_calendars(tag:&str)->Result<Vec<String>,String>{
    if let Some(c)=extension(tag,"ca")?{return Ok(vec![c]);}
    let region=locale_data_region(tag)?;
    Ok(data_lookup(locale_tables::CALENDARS,&region).unwrap_or(&["gregory"]).iter().map(|s|(*s).into()).collect())
}
pub fn locale_hour_cycles(tag:&str)->Result<Vec<String>,String>{
    if let Some(c)=extension(tag,"hc")?{return Ok(vec![c]);}
    let loc=parse(tag)?;
    let region=locale_data_region(tag)?;
    let lang=loc.id.language.as_str();
    let key=format!("{lang}-{region}");
    let specific=loc.id.script.map(|script|format!("{lang}-{script}-{region}"));
    let vals=specific.as_deref().and_then(|s|data_lookup(locale_tables::HOURS,s))
        .or_else(||data_lookup(locale_tables::HOURS,&key))
        .or_else(||data_lookup(locale_tables::HOURS,&region))
        .or_else(||data_lookup(locale_tables::HOURS,"001")).unwrap_or(&["h23"]);
    Ok(vals.iter().map(|s|(*s).into()).collect())
}
pub fn supported_collations()->Vec<String>{
    let mut vals:Vec<String>=locale_tables::COLLATIONS.iter().flat_map(|(_,v)|v.iter().map(|x|(*x).into())).collect();
    vals.sort();vals.dedup();vals
}
pub fn locale_collations(tag:&str)->Result<Vec<String>,String>{
    if let Some(c)=extension(tag,"co")?{return Ok(vec![c]);}
    let loc=parse(tag)?;
    let lang=loc.id.language.as_str();
    let mut vals=data_lookup(locale_tables::COLLATIONS,"und").unwrap_or(&[]).to_vec();
    if long_language(tag).is_some(){return Ok(vec!["emoji".into(),"eor".into()]);}
    if let Some(v)=data_lookup(locale_tables::COLLATIONS,lang){vals.extend_from_slice(v);}
    // Shared Han tailoring is used by Chinese collations, with the
    // ICU4X language-specific Japanese and Korean inventories separately.
    if lang=="zh"||matches!(loc.id.script.map(|s|s.to_string()).as_deref(),Some("Hani"|"Hans"|"Hant")){
        if let Some(v)=data_lookup(locale_tables::COLLATIONS,"und-hani"){vals.extend_from_slice(v);}
    }
    vals.sort_unstable();vals.dedup();
    Ok(vals.into_iter().map(str::to_owned).collect())
}
pub fn locale_time_zones(tag:&str)->Result<Option<Vec<String>>,String>{
    let Some(region)=region(tag)?else{return Ok(None);};
    let mut values:Vec<String>=include_str!("intl_data/zone.tab").lines()
        .filter(|line|!line.starts_with('#'))
        .filter_map(|line|{
            let mut fields=line.split_whitespace();
            (fields.next()?==region).then_some(())?;
            fields.next()?;Some(fields.next()?.to_owned())
        }).collect();
    values.sort();values.dedup();Ok(Some(values))
}
pub fn locale_direction(tag:&str)->Result<Option<&'static str>,String>{
    let loc=parse(tag)?;
    let explicit=loc.id.script;
    if explicit.is_none()&&long_language(tag).is_some(){return Ok(None);}
    let id=if let Some(script)=explicit{
        if script.as_str()=="Zzzz"{return Ok(None);}
        icu_locale::LanguageIdentifier::from(Some(script))
    }else{parse(&maximize(tag)?)?.id};
    Ok(match icu_locale::LocaleDirectionality::new_common().get(&id){
        Some(icu_locale::Direction::RightToLeft)=>Some("rtl"),
        Some(icu_locale::Direction::LeftToRight)=>Some("ltr"),
        _=>None,
    })
}
/// Rebuild Unicode extensions with sorted key order while preserving other
/// language/script/region/variant subtags. Canonicalization is delegated to ICU.
pub fn with_unicode_options(
    tag:&str,
    modifications:&[(String,String)],
)->Result<String,String>{
    use icu_locale::extensions::unicode::{Key,Value};
    let mut locale=parse(tag)?;
    for (key,value) in modifications {
        let key=key.parse::<Key>().map_err(|_|"RangeError: invalid Unicode locale key".to_string())?;
        let value=Value::try_from_str(value).map_err(|_|"RangeError: invalid Unicode locale value".to_string())?;
        locale.extensions.unicode.keywords.set(key,value);
    }
    canonicalize_locale(&mut locale);
    Ok(restore_language(locale.to_string(),long_language(tag)))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn locale_case_aliases(){
        assert_eq!(canonical("EN-us").unwrap(),"en-US");
        assert_eq!(canonical("iw").unwrap(),"he");
        assert!(canonical("i-klingon").is_err());
        assert!(canonical("no-nyn").is_err());
        assert_eq!(canonical("cel-gaulish").unwrap(),"xtg");
        assert_eq!(maximize("und").unwrap(),"en-Latn-US");
        assert_eq!(minimize("und").unwrap(),"en");
        assert_eq!(canonical("en-u-ca-islamicc").unwrap(),"en-u-ca-islamic-civil");
        assert_eq!(maximize("en").unwrap(),"en-Latn-US");
    }
    #[test] fn unicode_calendar(){
        assert_eq!(extension("en-US-u-ca-gregory-nu-latn","ca").unwrap().as_deref(),Some("gregory"));
        assert_eq!(with_unicode_options("en-US-u-nu-latn",&[("ca".into(),"gregory".into())]).unwrap(),"en-US-u-ca-gregory-nu-latn");
    }
    /// Every ordering a caller can observe must be identical with and without
    /// the collator cache, for every option tuple the interpreter can build.
    #[test] fn collate_cache_is_transparent(){
        let pairs=[("a","b"),("b","a"),("a","a"),("",""),("","a"),("a",""),
            ("A","a"),("a","A"),("ä","a"),("a","ä"),("é","e"),("e","é"),
            ("file10","file9"),("file9","file10"),("co-op","coop"),("z","Z"),("ß","ss")];
        for locale in ["en-US","de-DE","fr","ja"]{
            for sensitivity in ["base","accent","case","variant"]{
                for ignore_punctuation in [false,true]{
                    for numeric in [false,true]{
                        for case_first in ["false","upper","lower"]{
                            for (left,right) in pairs{
                                let cached=collate(locale,left,right,sensitivity,
                                    ignore_punctuation,numeric,case_first).unwrap();
                                let fresh=collate_uncached(locale,left,right,sensitivity,
                                    ignore_punctuation,numeric,case_first).unwrap();
                                assert_eq!(cached,fresh,
                                    "cache changed the ordering for {locale}/{sensitivity}/{ignore_punctuation}/{numeric}/{case_first} {left:?} {right:?}");
                            }
                        }
                    }
                }
            }
        }
    }
    /// A second call with the same key must reuse the entry; any change to any
    /// component of the tuple must be a distinct entry (a wrong key would mean
    /// a wrong collator, i.e. a wrong ordering).
    #[test] fn collate_cache_key_is_the_whole_option_tuple(){
        clear_collator_cache();
        let base=("en-US","a","b","variant",false,false,"false");
        let probe=|t:(&str,&str,&str,&str,bool,bool,&str)|{
            collate(t.0,t.1,t.2,t.3,t.4,t.5,t.6).unwrap();
        };
        probe(base);
        assert_eq!(collator_cache_len(),1);
        probe(base);
        assert_eq!(collator_cache_len(),1,"a repeated key must reuse its collator");
        for changed in [
            ("de-DE","a","b","variant",false,false,"false"),
            ("en-US","a","b","accent",false,false,"false"),
            ("en-US","a","b","variant",true,false,"false"),
            ("en-US","a","b","variant",false,true,"false"),
            ("en-US","a","b","variant",false,false,"upper"),
        ]{
            probe(changed);
        }
        assert_eq!(collator_cache_len(),6,
            "every component of the option tuple must be part of the key");
        clear_collator_cache();
    }
    #[test] fn collate_cache_is_bounded(){
        clear_collator_cache();
        for i in 0..40{
            let locale=match i%4{0=>"en-US",1=>"de-DE",2=>"fr",_=>"ja"};
            let sensitivity=match i%4{0=>"variant",1=>"base",2=>"accent",_=>"case"};
            collate(locale,"a","b",sensitivity,i%2==1,i%3==0,if i%2==0{"false"}else{"upper"}).unwrap();
            assert!(collator_cache_len()<=COLLATOR_CACHE_CAP,
                "collator cache must stay bounded");
        }
        clear_collator_cache();
    }
    /// The single-slot default collator must be the exact collator the general
    /// `COLLATOR_CACHE` builds for the same option tuple — anything else would
    /// be a different ordering — and it must not insert into that general
    /// cache.
    #[test] fn default_collation_is_the_general_cache_tuple(){
        let (locale,case_first,ignore_punctuation)=
            default_collation_tuple().expect("the default collation tuple resolves");
        let pairs=[("a","b"),("b","a"),("a","a"),("",""),("A","a"),
            ("ä","a"),("a","ä"),("ß","ss"),("file10","file9"),("co-op","coop")];
        // Warm the general cache for exactly this tuple first, so the length
        // snapshot below isolates what the *default* path adds (nothing).
        collate(&locale,"x","y","variant",ignore_punctuation,false,case_first).unwrap();
        let before=collator_cache_len();
        for (left,right) in pairs{
            let fast=collate_default(left,right).unwrap();
            let general=collate(&locale,left,right,"variant",
                ignore_punctuation,false,case_first).unwrap();
            let fresh=collate_uncached(&locale,left,right,"variant",
                ignore_punctuation,false,case_first).unwrap();
            assert_eq!(fast,general,
                "default collation differs from the general cache for {left:?} vs {right:?}");
            assert_eq!(fast,fresh,
                "default collation differs from an uncached build for {left:?} vs {right:?}");
        }
        assert_eq!(collator_cache_len(),before,
            "the default path must not insert into the general collator cache");
    }
    /// The default tuple is resolved once per thread: after the first
    /// comparison, no locale canonicalization runs at all.
    #[test] fn default_collation_does_no_locale_work_after_the_first_call(){
        clear_default_collator();
        collate_default("a","b").unwrap();
        let after_first=canonicalize_calls();
        for _ in 0..64{
            collate_default("a","b").unwrap();
            collate_default("b","a").unwrap();
        }
        assert_eq!(canonicalize_calls(),after_first,
            "the default comparison must not canonicalize a locale per call");
    }
    /// Clearing the slot (a fresh thread, or a test) must reproduce exactly the
    /// same ordering: the slot only changes the cost.
    #[test] fn default_collation_slot_is_transparent(){
        let pairs=[("a","ä"),("ä","a"),("a","a"),("B","a"),("ß","ss"),("xx","xy")];
        let first:Vec<_>=pairs.iter().map(|(l,r)|collate_default(l,r).unwrap()).collect();
        clear_default_collator();
        let again:Vec<_>=pairs.iter().map(|(l,r)|collate_default(l,r).unwrap()).collect();
        assert_eq!(first,again,"the default collator slot changed an ordering");
        for (i,(left,right)) in pairs.iter().enumerate(){
            assert_eq!(first[i],collate_default(right,left).unwrap().reverse(),
                "default ordering not antisymmetric for {left:?} vs {right:?}");
        }
    }
    /// `collation_defaults` is a pure function of the locale's CLDR data; the
    /// cache must return exactly what the uncached resolution produced.
    #[test] fn collation_defaults_cache_is_transparent(){
        for tag in ["en-US","de-DE","fr","ja","sv","en-US-u-co-emoji","zh-Hant"]{
            let cached=collation_defaults(tag).unwrap();
            let fresh=collation_defaults_uncached(tag).unwrap();
            assert_eq!(cached,fresh,"collation defaults changed for {tag}");
        }
        assert!(collation_defaults_cache_len()<=COLLATION_DEFAULTS_CACHE_CAP);
    }
}

/// Observe the numbering system actually selected by the compiled CLDR provider.
/// Language availability: use CLDR's likely-subtag inventory with
/// the same language fallback used by ICU's formatters. The decimal
/// provider alone cannot distinguish data deduplicated into the root.
/// CLDR supplemental number/unit pattern lookup. The table is sorted
/// and prefix-deduplicated; search the embedded byte slice without
/// deserializing megabytes of locale data into every interpreter.
fn pattern_record(key:&str)->Option<String>{
    sorted_locale_record(include_str!("intl_data/number_unit_patterns.tsv"),key)
}
fn sorted_locale_record(data:&str,key:&str)->Option<String>{
    let b=data.as_bytes();
    let (mut lo,mut hi)=(0,b.len());
    while lo<hi{
        let mid=lo+(hi-lo)/2;
        let start=if mid==0{0}else{b[..mid].iter().rposition(|c|*c==b'\n').map(|n|n+1).unwrap_or(0)};
        let end=start+b[start..].iter().position(|c|*c==b'\n').unwrap_or(b.len()-start);
        let (k,v)=data[start..end].split_once('\t')?;
        match k.cmp(key){
            std::cmp::Ordering::Less=>lo=end+1,
            std::cmp::Ordering::Greater=>hi=start,
            std::cmp::Ordering::Equal=>return serde_json::from_str(v).ok(),
        }
    }
    None
}
pub fn number_unit_pattern(locale:&Locale,key:&str)->Option<String>{
    let mut candidates=vec![locale.id.to_string()];
    let mut max=locale.id.clone();maximize_id(&mut max);
    if let Some(script)=max.script{
        let l=max.language.to_string();
        if let Some(r)=max.region{candidates.push(format!("{l}-{script}-{r}"));}
        candidates.push(format!("{l}-{script}"));
    }
    if let Some(r)=locale.id.region{candidates.push(format!("{}-{r}",locale.id.language));}
    candidates.push(locale.id.language.to_string());
    let mut seen=std::collections::HashSet::new();
    for candidate in candidates{
        if seen.insert(candidate.clone()){
            if let Some(v)=pattern_record(&format!("{candidate}|{key}")){return Some(v);}
        }
    }
    pattern_record(&format!("und|{key}")).or_else(||pattern_record(&format!("en|{key}")))
}
/// Supplemental CLDR date names and patterns, with locale fallback.
pub fn date_pattern(locale:&Locale,key:&str)->Option<String>{
    let data=include_str!("intl_data/date_patterns.tsv");
    let mut ids=vec![locale.id.to_string()];
    let mut max=locale.id.clone();maximize_id(&mut max);
    ids.push(max.to_string());
    if let Some(s)=max.script{ids.push(format!("{}-{s}",max.language));}
    if let Some(r)=locale.id.region{ids.push(format!("{}-{r}",locale.id.language));}
    ids.push(locale.id.language.to_string());
    ids.push("und".into());
    for id in ids{
        if let Some(v)=sorted_locale_record(data,&format!("{id}|{key}")){return Some(v);}
    }
    None
}
pub fn flexible_day_period(locale:&Locale,width:&str,h:u8,m:u8,s:u8,ns:u32)->Option<String>{
    let time=h as u32*3600+m as u32*60+s as u32;
    let sec=|x:&str|->Option<u32>{let(a,b)=x.split_once(':')?;Some(a.parse::<u32>().ok()?*3600+b.parse::<u32>().ok()?*60)};
    let get=|k:&str|date_pattern(locale,&format!("rule|{k}")).and_then(|v|serde_json::from_str::<serde_json::Value>(&v).ok());
    // The flexible B field uses noon at the exact instant, but midnight
    // belongs to its surrounding flexible period (unlike the b field).
    let noon=get("noon").and_then(|v|v.get("_at").and_then(|x|x.as_str()).and_then(sec));
    if ns==0&&noon==Some(time){
        if let Some(v)=date_pattern(locale,&format!("period|{width}|noon")){return Some(v);}
    }
    for k in ["morning1","morning2","afternoon1","afternoon2","evening1","evening2","night1","night2"]{
        if let Some(v)=get(k){
            let a=v.get("_from").and_then(|x|x.as_str()).and_then(sec);
            let b=v.get("_before").and_then(|x|x.as_str()).and_then(sec);
            if let (Some(a),Some(b))=(a,b){
                if if a<=b{time>=a&&time<b}else{time>=a||time<b}{
                    if let Some(name)=date_pattern(locale,&format!("period|{width}|{k}")){return Some(name);}
                }
            }
        }
    }
    date_pattern(locale,&format!("period|{width}|{}",if h<12{"am"}else{"pm"}))
}
pub fn number_pattern(locale:&Locale,ns:&str,kind:&str,field:&str)->Option<String>{
    number_unit_pattern(locale,&format!("{ns}|{kind}|{field}"))
        .or_else(||number_unit_pattern(locale,&format!("latn|{kind}|{field}")))
}
pub fn supported_locale(tag:&str)->bool{
    if long_language(tag).is_some(){return false;}
    let Ok(loc)=parse(tag) else{return false};
    let mut id=icu_locale::LanguageIdentifier::from(loc.id.language);
    if id.language.is_unknown(){return false;}
    EXPANDER.with(|e|{e.maximize(&mut id);});
    id.script.is_some()&&id.region.is_some()
}
mod digit_inventory{
    mod icu{pub use icu_decimal as decimal;}
    struct Digits;
    icu_decimal_data::make_provider!(Digits);
    use icu_decimal_data::__impl_decimal_digits_v1;
    icu_decimal_data::impl_decimal_digits_v1!(Digits, ITER);
    pub(super) fn keys()->Vec<String>{
        use icu_provider::IterableDataProvider;
        let Ok(ids)=<Digits as IterableDataProvider<icu_decimal::provider::DecimalDigitsV1>>::iter_ids(&Digits)else{return Vec::new()};
        let mut out:Vec<_>=ids.iter().map(|id|id.as_borrowed().marker_attributes.as_str().to_owned()).collect();
        out.retain(|x|!x.is_empty());out.sort();out.dedup();out
    }
}
// Supplemental CLDR decimal digit inventories. ICU4X ships a reduced
// baked digit set; retain its fast path for systems it already supports.
const SIMPLE_DIGITS:&[(&str,&str)]=&[
    ("adlm","𞥐𞥑𞥒𞥓𞥔𞥕𞥖𞥗𞥘𞥙"),
    ("ahom","𑜰𑜱𑜲𑜳𑜴𑜵𑜶𑜷𑜸𑜹"),
    ("arab","٠١٢٣٤٥٦٧٨٩"),
    ("arabext","۰۱۲۳۴۵۶۷۸۹"),
    ("bali","᭐᭑᭒᭓᭔᭕᭖᭗᭘᭙"),
    ("beng","০১২৩৪৫৬৭৮৯"),
    ("bhks","𑱐𑱑𑱒𑱓𑱔𑱕𑱖𑱗𑱘𑱙"),
    ("brah","𑁦𑁧𑁨𑁩𑁪𑁫𑁬𑁭𑁮𑁯"),
    ("cakm","𑄶𑄷𑄸𑄹𑄺𑄻𑄼𑄽𑄾𑄿"),
    ("cham","꩐꩑꩒꩓꩔꩕꩖꩗꩘꩙"),
    ("deva","०१२३४५६७८९"),
    ("diak","𑥐𑥑𑥒𑥓𑥔𑥕𑥖𑥗𑥘𑥙"),
    ("fullwide","０１２３４５６７８９"),
    ("gara","𐵀𐵁𐵂𐵃𐵄𐵅𐵆𐵇𐵈𐵉"),
    ("gong","𑶠𑶡𑶢𑶣𑶤𑶥𑶦𑶧𑶨𑶩"),
    ("gonm","𑵐𑵑𑵒𑵓𑵔𑵕𑵖𑵗𑵘𑵙"),
    ("gujr","૦૧૨૩૪૫૬૭૮૯"),
    ("gukh","𖄰𖄱𖄲𖄳𖄴𖄵𖄶𖄷𖄸𖄹"),
    ("guru","੦੧੨੩੪੫੬੭੮੯"),
    ("hanidec","〇一二三四五六七八九"),
    ("hmng","𖭐𖭑𖭒𖭓𖭔𖭕𖭖𖭗𖭘𖭙"),
    ("hmnp","𞅀𞅁𞅂𞅃𞅄𞅅𞅆𞅇𞅈𞅉"),
    ("java","꧐꧑꧒꧓꧔꧕꧖꧗꧘꧙"),
    ("kali","꤀꤁꤂꤃꤄꤅꤆꤇꤈꤉"),
    ("kawi","𑽐𑽑𑽒𑽓𑽔𑽕𑽖𑽗𑽘𑽙"),
    ("khmr","០១២៣៤៥៦៧៨៩"),
    ("knda","೦೧೨೩೪೫೬೭೮೯"),
    ("krai","𖵰𖵱𖵲𖵳𖵴𖵵𖵶𖵷𖵸𖵹"),
    ("lana","᪀᪁᪂᪃᪄᪅᪆᪇᪈᪉"),
    ("lanatham","᪐᪑᪒᪓᪔᪕᪖᪗᪘᪙"),
    ("laoo","໐໑໒໓໔໕໖໗໘໙"),
    ("latn","0123456789"),
    ("lepc","᱀᱁᱂᱃᱄᱅᱆᱇᱈᱉"),
    ("limb","᥆᥇᥈᥉᥊᥋᥌᥍᥎᥏"),
    ("mathbold","𝟎𝟏𝟐𝟑𝟒𝟓𝟔𝟕𝟖𝟗"),
    ("mathdbl","𝟘𝟙𝟚𝟛𝟜𝟝𝟞𝟟𝟠𝟡"),
    ("mathmono","𝟶𝟷𝟸𝟹𝟺𝟻𝟼𝟽𝟾𝟿"),
    ("mathsanb","𝟬𝟭𝟮𝟯𝟰𝟱𝟲𝟳𝟴𝟵"),
    ("mathsans","𝟢𝟣𝟤𝟥𝟦𝟧𝟨𝟩𝟪𝟫"),
    ("mlym","൦൧൨൩൪൫൬൭൮൯"),
    ("modi","𑙐𑙑𑙒𑙓𑙔𑙕𑙖𑙗𑙘𑙙"),
    ("mong","᠐᠑᠒᠓᠔᠕᠖᠗᠘᠙"),
    ("mroo","𖩠𖩡𖩢𖩣𖩤𖩥𖩦𖩧𖩨𖩩"),
    ("mtei","꯰꯱꯲꯳꯴꯵꯶꯷꯸꯹"),
    ("mymr","၀၁၂၃၄၅၆၇၈၉"),
    ("mymrepka","𑛚𑛛𑛜𑛝𑛞𑛟𑛠𑛡𑛢𑛣"),
    ("mymrpao","𑛐𑛑𑛒𑛓𑛔𑛕𑛖𑛗𑛘𑛙"),
    ("mymrshan","႐႑႒႓႔႕႖႗႘႙"),
    ("mymrtlng","꧰꧱꧲꧳꧴꧵꧶꧷꧸꧹"),
    ("nagm","𞓰𞓱𞓲𞓳𞓴𞓵𞓶𞓷𞓸𞓹"),
    ("newa","𑑐𑑑𑑒𑑓𑑔𑑕𑑖𑑗𑑘𑑙"),
    ("nkoo","߀߁߂߃߄߅߆߇߈߉"),
    ("olck","᱐᱑᱒᱓᱔᱕᱖᱗᱘᱙"),
    ("onao","𞗱𞗲𞗳𞗴𞗵𞗶𞗷𞗸𞗹𞗺"),
    ("orya","୦୧୨୩୪୫୬୭୮୯"),
    ("osma","𐒠𐒡𐒢𐒣𐒤𐒥𐒦𐒧𐒨𐒩"),
    ("outlined","𜳰𜳱𜳲𜳳𜳴𜳵𜳶𜳷𜳸𜳹"),
    ("rohg","𐴰𐴱𐴲𐴳𐴴𐴵𐴶𐴷𐴸𐴹"),
    ("saur","꣐꣑꣒꣓꣔꣕꣖꣗꣘꣙"),
    ("segment","🯰🯱🯲🯳🯴🯵🯶🯷🯸🯹"),
    ("shrd","𑇐𑇑𑇒𑇓𑇔𑇕𑇖𑇗𑇘𑇙"),
    ("sind","𑋰𑋱𑋲𑋳𑋴𑋵𑋶𑋷𑋸𑋹"),
    ("sinh","෦෧෨෩෪෫෬෭෮෯"),
    ("sora","𑃰𑃱𑃲𑃳𑃴𑃵𑃶𑃷𑃸𑃹"),
    ("sund","᮰᮱᮲᮳᮴᮵᮶᮷᮸᮹"),
    ("sunu","𑯰𑯱𑯲𑯳𑯴𑯵𑯶𑯷𑯸𑯹"),
    ("takr","𑛀𑛁𑛂𑛃𑛄𑛅𑛆𑛇𑛈𑛉"),
    ("talu","᧐᧑᧒᧓᧔᧕᧖᧗᧘᧙"),
    ("tamldec","௦௧௨௩௪௫௬௭௮௯"),
    ("telu","౦౧౨౩౪౫౬౭౮౯"),
    ("thai","๐๑๒๓๔๕๖๗๘๙"),
    ("tibt","༠༡༢༣༤༥༦༧༨༩"),
    ("tirh","𑓐𑓑𑓒𑓓𑓔𑓕𑓖𑓗𑓘𑓙"),
    ("tnsa","𖫀𖫁𖫂𖫃𖫄𖫅𖫆𖫇𖫈𖫉"),
    ("tols","𑷠𑷡𑷢𑷣𑷤𑷥𑷦𑷧𑷨𑷩"),
    ("vaii","꘠꘡꘢꘣꘤꘥꘦꘧꘨꘩"),
    ("wara","𑣠𑣡𑣢𑣣𑣤𑣥𑣦𑣧𑣨𑣩"),
    ("wcho","𞋰𞋱𞋲𞋳𞋴𞋵𞋶𞋷𞋸𞋹"),
];
pub fn simple_digits(id:&str)->Option<&'static str>{
    SIMPLE_DIGITS.binary_search_by_key(&id,|(k,_)|*k).ok().map(|i|SIMPLE_DIGITS[i].1)
}
fn baked_numbering_system_ids()->&'static [String]{
    static IDS:std::sync::OnceLock<Vec<String>>=std::sync::OnceLock::new();
    IDS.get_or_init(digit_inventory::keys)
}
pub fn numbering_system_ids()->Vec<String>{
    let mut ids=baked_numbering_system_ids().to_vec();
    ids.extend(SIMPLE_DIGITS.iter().map(|(k,_)|k.to_string()));
    ids.sort();ids.dedup();ids
}
// Map the numeric spans only, preserving text, punctuation, CLDR patterns
// and signs. Return no mapping when the baked provider has native digits.
pub fn supplemental_digit_map(locale:&Locale)->Option<([char;10],[char;10])>{
    let tag=locale.to_string();
    let target=extension(&tag,"nu").ok().flatten()?;
    let target_digits=simple_digits(&target)?;
    if baked_numbering_system_ids().binary_search(&target).is_ok(){return None;}
    let actual=icu_decimal_numbering_system(&tag).ok()?;
    if target==actual{return None;}
    let source=simple_digits(&actual)?;
    let a:Vec<char>=source.chars().collect();let b:Vec<char>=target_digits.chars().collect();
    Some((a.try_into().ok()?,b.try_into().ok()?))
}
pub fn remap_digits(text:&str,map:&([char;10],[char;10]))->String{
    text.chars().map(|c|map.0.iter().position(|x|*x==c).map(|i|map.1[i]).unwrap_or(c)).collect()
}
pub fn time_zone_ids()->Vec<String>{
    let mut ids:Vec<_>=icu_time::zone::iana::IanaParserExtendedBorrowed::new().iter()
        .map(|z|z.canonical.to_string())
        .filter(|z|!z.is_empty()&&z!="Etc/Unknown")
        .map(|z|if matches!(z.as_str(),"Etc/UTC"|"Etc/GMT"){"UTC".into()}else{z})
        .collect();
    ids.sort();ids.dedup();ids
}
pub fn decimal_numbering_system(tag:&str)->Result<String,String>{
    if let Some(ns)=extension(tag,"nu")?{
        if simple_digits(&ns).is_some(){return Ok(ns);}
    }
    if long_language(tag).is_some(){return Ok("latn".into());}
    icu_decimal_numbering_system(tag)
}
fn icu_decimal_numbering_system(tag:&str)->Result<String,String>{
    use icu_provider::prelude::*;
    use icu_decimal::provider::{Baked,DecimalDigitsV1};
    use std::{any::TypeId,cell::RefCell};
    struct Inspector(RefCell<Option<String>>);
    impl<M:DataMarker> DataProvider<M> for Inspector where Baked:DataProvider<M>{
        fn load(&self,req:DataRequest)->Result<DataResponse<M>,DataError>{
            let result=<Baked as DataProvider<M>>::load(&Baked,req);
            if result.is_ok() && TypeId::of::<M>()==TypeId::of::<DecimalDigitsV1>(){
                *self.0.borrow_mut()=Some(req.id.marker_attributes.as_str().to_owned());
            }
            result
        }
    }
    let inspector=Inspector(RefCell::new(None));
    let loc=parse(tag)?;
    let _fmt=icu_decimal::DecimalFormatter::try_new_unstable(&inspector,(&loc).into(),Default::default())
        .map_err(|e|format!("RangeError: decimal locale data: {e}"))?;
    inspector.0.into_inner().ok_or_else(||"RangeError: missing decimal digit data".into())
}

/// Resolve the locale extension before applying a supported explicit override.
pub fn resolve_numbering_system(locale:&str, option:Option<&str>)->Result<(String,String,String),String>{
    let base=base_name(locale)?;
    let ext=extension(locale,"nu")?;
    let mut format_locale=base.clone();
    let mut resolved=decimal_numbering_system(&base)?;
    for requested in ext.as_deref().into_iter().chain(option.into_iter()){
        let requested=requested.to_ascii_lowercase();
        let trial=with_unicode_options(&base,&[("nu".into(),requested.clone())])?;
        if decimal_numbering_system(&trial)?==requested{
            resolved=requested;
            format_locale=trial;
        }
    }
    let resolved_locale=if ext.as_deref()==Some(resolved.as_str()){
        with_unicode_options(&base,&[("nu".into(),resolved.clone())])?
    }else{base};
    Ok((resolved_locale,resolved,format_locale))
}

// Locale-aware numeric glyphs, decimal separators and grouping all come
// from ICU4X CLDR data rather than hardcoded language-specific substitutions.
pub fn decimal_format(
    locale:&str,n:f64,min_fraction:u8,max_fraction:u8,grouping:bool,
)->Result<String,String>{
    use fixed_decimal::{Decimal,FloatPrecision,SignedRoundingMode,UnsignedRoundingMode};
    use icu_decimal::{DecimalFormatter,options::{DecimalFormatterOptions,GroupingStrategy}};
    if n.is_nan(){return Ok("NaN".into());}
    if n==f64::INFINITY {return Ok("∞".into())}
    if n==f64::NEG_INFINITY {return Ok("-∞".into())}
    let loc=parse(locale)?;
    let mut fmt_options=DecimalFormatterOptions::default();
    fmt_options.grouping_strategy=Some(if grouping{GroupingStrategy::Auto}else{GroupingStrategy::Never});
    let fmt=DecimalFormatter::try_new((&loc).into(),fmt_options)
        .map_err(|e|format!("RangeError: Intl.NumberFormat locale: {e}"))?;
    let mut value=Decimal::try_from_f64(n,FloatPrecision::RoundTrip)
        .map_err(|_|"RangeError: decimal quantity not representable".to_string())?;
    value.round_with_mode(-(max_fraction as i16),
        SignedRoundingMode::Unsigned(UnsignedRoundingMode::HalfExpand));
    value.trim_end();
    if min_fraction>0{value.pad_end(-(min_fraction as i16));}
    let text=fmt.format(&value).to_string();
    Ok(if let Some(map)=supplemental_digit_map(&loc){remap_digits(&text,&map)}else{text})
}

// CLDR cardinal/ordinal rule evaluation: language-specific morphology stays in
// ICU4X. JS selects precision/rounding before constructing plural operands.
pub(crate) fn plural_rules(locale:&str,kind:&str)->Result<icu_plurals::PluralRules,String>{
    let loc=parse(locale)?;
    match kind {
        "ordinal"=>icu_plurals::PluralRules::try_new_ordinal((&loc).into()),
        "cardinal"=>icu_plurals::PluralRules::try_new_cardinal((&loc).into()),
        _=>return Err("RangeError: invalid plural rule type".into()),
    }.map_err(|e|format!("RangeError: invalid plural rules locale: {e}"))
}
pub(crate) fn plural_category_name(cat:icu_plurals::PluralCategory)->&'static str {
    use icu_plurals::PluralCategory as C;
    match cat{
        C::Zero=>"zero",C::One=>"one",C::Two=>"two",C::Few=>"few",
        C::Many=>"many",C::Other=>"other",
    }
}
pub fn plural_categories(locale:&str,kind:&str)->Result<Vec<String>,String>{
    let rules=plural_rules(locale,kind)?;
    let mut categories=rules.categories().map(|c|plural_category_name(c).to_string())
        .collect::<Vec<_>>();
    categories.sort_by_key(|c|["zero","one","two","few","many","other"].iter().position(|n|*n==c).unwrap_or(6));
    Ok(categories)
}
pub fn select_plural(
    locale:&str,kind:&str,value:f64,min_frac:u8,max_frac:u8,
)->Result<String,String>{
    use fixed_decimal::{Decimal,FloatPrecision,SignedRoundingMode,UnsignedRoundingMode};
    if !value.is_finite(){return Ok("other".into());}
    let mut d=Decimal::try_from_f64(value,FloatPrecision::RoundTrip)
        .map_err(|_|"RangeError: invalid plural quantity".to_string())?;
    d.round_with_mode(-(max_frac as i16),
        SignedRoundingMode::Unsigned(UnsignedRoundingMode::HalfExpand));
    d.trim_end();
    if min_frac>0 {d.pad_end(-(min_frac as i16));}
    let operands=icu_plurals::PluralOperands::from(&d);
    let rules=plural_rules(locale,kind)?;
    Ok(plural_category_name(rules.category_for(operands)).into())
}

/// Identity of a constructed ICU4X collator.
///
/// A `Collator` is a pure function of exactly these five inputs: ICU4X
/// resolves the locale, its tailorings and the strength/case/punctuation
/// behaviour from them, and `compare` keeps no other state. Keying the cache
/// on the whole tuple means two different option sets can never observe each
/// other's collator, so caching cannot change an ordering — only its cost.
#[derive(Clone,PartialEq,Eq)]
struct CollatorKey{
    locale:String,
    sensitivity:String,
    ignore_punctuation:bool,
    numeric:bool,
    case_first:String,
}
/// Deliberately small: `String.prototype.localeCompare` needs one key (two at
/// most) per program. FIFO eviction keeps the retained tailoring data bounded
/// no matter which option tuples guest code invents.
const COLLATOR_CACHE_CAP:usize=16;
const COLLATION_DEFAULTS_CACHE_CAP:usize=16;
thread_local!{
    static COLLATOR_CACHE:RefCell<Vec<(CollatorKey,icu_collator::CollatorBorrowed<'static>)>>=RefCell::new(Vec::new());
    static COLLATION_DEFAULTS_CACHE:RefCell<Vec<(String,(&'static str,bool))>>=RefCell::new(Vec::new());
}
/// Build the collator the ECMA-402 option resolution selected. This is the
/// only place that pays ICU4X's canonicalization and tailoring cost.
fn build_collator(
    locale:&str,sensitivity:&str,ignore_punctuation:bool,numeric:bool,case_first:&str,
)->Result<icu_collator::CollatorBorrowed<'static>,String>{
    use icu_collator::{Collator,options::{
        CollatorOptions,Strength,CaseLevel,AlternateHandling,MaxVariable,
    },preferences::{CollationCaseFirst,CollationNumericOrdering}};
    let loc=parse(locale)?;
    let mut preferences:icu_collator::CollatorPreferences=(&loc).into();
    preferences.case_first=Some(match case_first{
        "upper"=>CollationCaseFirst::Upper,
        "lower"=>CollationCaseFirst::Lower,
        _=>CollationCaseFirst::False,
    });
    preferences.numeric_ordering=Some(if numeric{
        CollationNumericOrdering::True
    }else{CollationNumericOrdering::False});
    let mut options=CollatorOptions::default();
    options.strength=Some(match sensitivity{
        "base"|"case"=>Strength::Primary,
        "accent"=>Strength::Secondary,
        _=>Strength::Tertiary,
    });
    if sensitivity=="case" {options.case_level=Some(CaseLevel::On);}
    options.alternate_handling=Some(if ignore_punctuation{AlternateHandling::Shifted}else{AlternateHandling::NonIgnorable});
    if ignore_punctuation{options.max_variable=Some(MaxVariable::Punctuation);}
    Collator::try_new(preferences,options)
        .map_err(|e|format!("RangeError: unsupported ICU collation locale: {e}"))
}
/// Compare through the per-thread collator cache. `compare` runs while the
/// cache is borrowed; it never re-enters this module.
fn compare_cached(
    locale:&str,left:&str,right:&str,sensitivity:&str,
    ignore_punctuation:bool,numeric:bool,case_first:&str,
)->Result<std::cmp::Ordering,String>{
    let key=CollatorKey{
        locale:locale.to_string(),sensitivity:sensitivity.to_string(),
        ignore_punctuation,numeric,case_first:case_first.to_string(),
    };
    COLLATOR_CACHE.with(|cache|{
        let mut cache=cache.borrow_mut();
        // Bind first: the `iter()` temporary must not outlive the match, or
        // the insert below would need a second mutable borrow.
        let existing=cache.iter().position(|(k,_)|k==&key);
        let index=match existing{
            Some(i)=>i,
            None=>{
                let collator=build_collator(locale,sensitivity,ignore_punctuation,numeric,case_first)?;
                if cache.len()>=COLLATOR_CACHE_CAP{cache.remove(0);}
                cache.push((key,collator));
                cache.len()-1
            }
        };
        Ok(cache[index].1.compare(left,right))
    })
}
/// The option tuple `String.prototype.localeCompare` uses when guest code
/// supplies neither a locale list nor an options object.
///
/// It is a pure function of the compile-time constant below (there is no
/// host-locale dependence: `Intl` construction falls back to `en-US`), so it
/// is resolved **once per thread** and never re-derived on the comparison
/// path. That removes the three `canonicalize_locale` passes, the two tag
/// `parse` calls and the two `to_string` calls a per-call resolution paid on a
/// compile-time constant.
const DEFAULT_COLLATION_LOCALE:&str="en-US";
#[derive(Clone)]
struct DefaultCollation{
    locale:String,
    case_first:&'static str,
    ignore_punctuation:bool,
}
impl DefaultCollation{
    /// `None` means "the default tuple could not be resolved": the caller must
    /// take the unchanged `Intl.Collator` object path (slow but exact).
    fn resolve()->Option<Self>{
        let base=base_name(DEFAULT_COLLATION_LOCALE).ok()?;
        let locale=with_unicode_options(&base,&[]).ok()?;
        let (case_first,ignore_punctuation)=collation_defaults(&locale).ok()?;
        Some(Self{locale,case_first,ignore_punctuation})
    }
}
thread_local!{
    static DEFAULT_COLLATION:std::cell::OnceCell<Option<DefaultCollation>>=std::cell::OnceCell::new();
    /// One slot is exact, never a keyed cache: the default tuple is a
    /// thread-constant, so every default comparison resolves to the same
    /// collator. A wrong entry is impossible, so a wrong ordering is
    /// impossible.
    static DEFAULT_COLLATOR:RefCell<Option<icu_collator::CollatorBorrowed<'static>>>=RefCell::new(None);
}
/// Compare with the ECMA-402 default collation.
///
/// Byte-identical to `collate(&tuple.locale, .., "variant", tuple.ignore_punctuation,
/// false, tuple.case_first)` — the same `build_collator` inputs — but with no
/// `CollatorKey` allocation, no 16-entry linear scan, no `parse` and no
/// `canonicalize_locale` per call. Every other option tuple keeps using
/// [`collate`]/`compare_cached`.
pub fn collate_default(left:&str,right:&str)->Result<std::cmp::Ordering,String>{
    DEFAULT_COLLATION.with(|cell|{
        let resolved=cell.get_or_init(DefaultCollation::resolve);
        let tuple=resolved.as_ref().ok_or_else(||"RangeError: default collation locale unsupported".to_string())?;
        DEFAULT_COLLATOR.with(|slot|{
            let mut slot=slot.borrow_mut();
            if slot.is_none(){
                *slot=Some(build_collator(
                    &tuple.locale,"variant",tuple.ignore_punctuation,false,tuple.case_first)?);
            }
            match slot.as_ref(){
                Some(collator)=>Ok(collator.compare(left,right)),
                None=>Err("InternalError: default collator not initialised".to_string()),
            }
        })
    })
}
pub fn collation_defaults(tag:&str)->Result<(&'static str,bool),String>{
    COLLATION_DEFAULTS_CACHE.with(|cache|{
        let mut cache=cache.borrow_mut();
        let found=cache.iter().find(|(k,_)|k==tag).map(|(_,v)|*v);
        if let Some(value)=found{return Ok(value);}
        let value=collation_defaults_uncached(tag)?;
        if cache.len()>=COLLATION_DEFAULTS_CACHE_CAP{cache.remove(0);}
        cache.push((tag.to_string(),value));
        Ok(value)
    })
}
fn collation_defaults_uncached(tag:&str)->Result<(&'static str,bool),String>{
    use icu_collator::{Collator,options::{CollatorOptions,AlternateHandling},preferences::CollationCaseFirst};
    let loc=parse(tag)?;
    let c=Collator::try_new((&loc).into(),CollatorOptions::default())
        .map_err(|e|format!("RangeError: collation locale data: {e}"))?;
    let r=c.resolved_options();
    let case=match r.case_first{CollationCaseFirst::Upper=>"upper",CollationCaseFirst::Lower=>"lower",_=>"false"};
    Ok((case,r.alternate_handling==AlternateHandling::Shifted))
}
// ICU4X collation implements UCA and tailored language order; resolving the
// ECMA-402 options happens in the interpreter, never in the hot comparison loop.
// The resolved options are cached per thread because `Collator::try_new`
// canonicalizes the locale and rebuilds tailorings on every call, which
// dominated the comparison itself for repeated single-locale comparisons.
pub fn collate(
    locale:&str,left:&str,right:&str,sensitivity:&str,
    ignore_punctuation:bool,numeric:bool,case_first:&str,
)->Result<std::cmp::Ordering,String>{
    compare_cached(locale,left,right,sensitivity,ignore_punctuation,numeric,case_first)
}
/// Reference implementation used by the tests to prove the cache is
/// transparent: identical construction, no cache.
#[cfg(test)]
fn collate_uncached(
    locale:&str,left:&str,right:&str,sensitivity:&str,
    ignore_punctuation:bool,numeric:bool,case_first:&str,
)->Result<std::cmp::Ordering,String>{
    Ok(build_collator(locale,sensitivity,ignore_punctuation,numeric,case_first)?.compare(left,right))
}
#[cfg(test)]
pub(crate) fn collator_cache_len()->usize{COLLATOR_CACHE.with(|c|c.borrow().len())}
#[cfg(test)]
fn clear_collator_cache(){COLLATOR_CACHE.with(|c|c.borrow_mut().clear());}
#[cfg(test)]
fn collation_defaults_cache_len()->usize{COLLATION_DEFAULTS_CACHE.with(|c|c.borrow().len())}
/// The resolved default tuple `(locale, case_first, ignore_punctuation)`, so a
/// test can prove the single-slot default collator is the collator the general
/// cache would build for exactly that key.
#[cfg(test)]
pub(crate) fn default_collation_tuple()->Option<(String,&'static str,bool)>{
    DEFAULT_COLLATION.with(|c|c.get_or_init(DefaultCollation::resolve)
        .as_ref().map(|t|(t.locale.clone(),t.case_first,t.ignore_punctuation)))
}
/// Drop the single-slot default collator so the next call rebuilds it. The
/// resolved tuple is a thread-constant and is deliberately kept.
#[cfg(test)]
fn clear_default_collator(){DEFAULT_COLLATOR.with(|c|*c.borrow_mut()=None);}
// Test-only count of `canonicalize_locale` invocations, so "the default
// comparison does no locale work per call" is measured, not assumed.
#[cfg(test)]
thread_local!{ static CANONICALIZE_CALLS:std::cell::Cell<usize>=std::cell::Cell::new(0); }
#[cfg(test)]
fn canonicalize_calls()->usize{CANONICALIZE_CALLS.with(|c|c.get())}

// ICU4X list patterns supply language-sensitive conjunction morphology.
pub fn list_format(locale:&str,kind:&str,style:&str,items:&[String])->Result<String,String>{
    Ok(list_format_parts(locale,kind,style,items)?.into_iter().map(|(_,v)|v).collect())
}
pub fn list_format_parts(locale:&str,kind:&str,style:&str,items:&[String])
    ->Result<Vec<(String,String)>,String>
{
    use writeable::{Writeable,PartsWrite,Part};
    struct Sink{parts:Vec<(String,String)>,current:String}
    impl std::fmt::Write for Sink{
        fn write_str(&mut self,s:&str)->std::fmt::Result{
            self.current.push_str(s);Ok(())
        }
    }
    impl PartsWrite for Sink{
        type SubPartsWrite=Self;
        fn with_part(&mut self,p:Part,mut f:impl FnMut(&mut Self)->std::fmt::Result)->std::fmt::Result{
            if p.category!="list"{return f(self);}
            let old=std::mem::take(&mut self.current);
            let r=f(self);
            let text=std::mem::replace(&mut self.current,old);
            if p.value=="element"||!text.is_empty(){self.parts.push((p.value.into(),text));}
            r
        }
    }
    use icu_list::{ListFormatter,options::{ListFormatterOptions,ListLength}};
    let loc=parse(locale)?;
    let length=match style{
        "long"=>ListLength::Wide,
        "short"=>ListLength::Short,
        "narrow"=>ListLength::Narrow,
        _=>return Err("RangeError: invalid list formatter style".into()),
    };
    let opts=ListFormatterOptions::default().with_length(length);
    let formatter=match kind{
        "conjunction"=>ListFormatter::try_new_and((&loc).into(),opts),
        "disjunction"=>ListFormatter::try_new_or((&loc).into(),opts),
        "unit"=>ListFormatter::try_new_unit((&loc).into(),opts),
        _=>return Err("RangeError: invalid list formatter type".into()),
    }.map_err(|e|format!("RangeError: unsupported ICU list locale: {e}"))?;
    let mut sink=Sink{parts:vec![],current:String::new()};
    formatter.format(items.iter()).write_to_parts(&mut sink).map_err(|_|"RangeError: list formatting failed")?;
    Ok(sink.parts)
}

// UAX #29 boundaries from ICU4X, converted from UTF-8 byte positions to
// observable ECMAScript UTF-16 code-unit indexes.
pub fn segment_text(text:&str,granularity:&str)
    ->Result<Vec<(String,usize,bool)>,String>
{
    use icu_segmenter::{
        GraphemeClusterSegmenter,WordSegmenter,SentenceSegmenter,
        options::{WordBreakInvariantOptions,SentenceBreakInvariantOptions}
    };
    let mut out=Vec::new();
    // Incremental UTF-16 offset tracking is O(n), unlike repeatedly
    // counting each prefix (quadratic for grapheme-heavy input).
    let mut last_byte=0usize;
    let mut utf16_cursor=0usize;
    let mut push=|start:usize,end:usize,word_like:bool|{
        utf16_cursor+=text[last_byte..start].encode_utf16().count();
        let utf16_index=utf16_cursor;
        utf16_cursor+=text[start..end].encode_utf16().count();
        last_byte=end;
        out.push((text[start..end].to_string(),utf16_index,word_like));
    };
    match granularity{
        "word"=>{
            let segmenter=WordSegmenter::new_auto(WordBreakInvariantOptions::default());
            let mut iter=segmenter.segment_str(text);
            let mut start=iter.next().unwrap_or(0);
            while let Some(end)=iter.next(){
                if end>start{push(start,end,iter.is_word_like());}
                start=end;
            }
        },
        "sentence"=>{
            let segmenter=SentenceSegmenter::new(SentenceBreakInvariantOptions::default());
            let mut iter=segmenter.segment_str(text);
            let mut start=iter.next().unwrap_or(0);
            for end in iter{
                if end>start{push(start,end,false);}
                start=end;
            }
        },
        "grapheme"=>{
            let segmenter=GraphemeClusterSegmenter::new();
            let mut iter=segmenter.segment_str(text);
            let mut start=iter.next().unwrap_or(0);
            for end in iter{
                if end>start{push(start,end,false);}
                start=end;
            }
        },
        _=>return Err("RangeError: invalid segmenter granularity".into()),
    }
    Ok(out)
}

// Preserve ill-formed UTF-16 directly. ICU exposes code-unit segmentation;
// replacement characters must never leak into JS-visible segment strings.
pub fn segment_units(text:&[u16],granularity:&str)->Result<Vec<(usize,usize,bool)>,String>{
    use icu_segmenter::{GraphemeClusterSegmenter,WordSegmenter,SentenceSegmenter,
        options::{WordBreakInvariantOptions,SentenceBreakInvariantOptions}};
    let mut out=Vec::new();
    match granularity{
        "word"=>{
            let seg=WordSegmenter::new_auto(WordBreakInvariantOptions::default());
            let mut it=seg.segment_utf16(text);
            let mut start=it.next().unwrap_or(0);
            while let Some(end)=it.next(){if end>start{out.push((start,end,it.is_word_like()));}start=end;}
        }
        "sentence"=>{
            let seg=SentenceSegmenter::new(SentenceBreakInvariantOptions::default());
            let mut it=seg.segment_utf16(text);let mut start=it.next().unwrap_or(0);
            for end in it{if end>start{out.push((start,end,false));}start=end;}
        }
        "grapheme"=>{
            let seg=GraphemeClusterSegmenter::new();
            let mut it=seg.segment_utf16(text);let mut start=it.next().unwrap_or(0);
            for end in it{if end>start{out.push((start,end,false));}start=end;}
        }
        _=>return Err("RangeError: invalid segmenter granularity".into()),
    }
    Ok(out)
}

// Plural range categories are CLDR data, not the category of the endpoint.
// Unlike scalar select, "1–1" in English is "other" under CLDR plural ranges.
pub fn select_plural_range(
    locale:&str,kind:&str,start:f64,end:f64,min_frac:u8,max_frac:u8,
)->Result<String,String>{
    use fixed_decimal::{Decimal,FloatPrecision,SignedRoundingMode,UnsignedRoundingMode};
    use icu_plurals::{PluralOperands,PluralRulesWithRanges};
    if !start.is_finite() || !end.is_finite(){
        return Ok("other".into());
    }
    let fmt=|value:f64|->Result<PluralOperands,String>{
        let mut d=Decimal::try_from_f64(value,FloatPrecision::RoundTrip)
            .map_err(|_|"RangeError: invalid plural range operand".to_string())?;
        d.round_with_mode(-(max_frac as i16),
            SignedRoundingMode::Unsigned(UnsignedRoundingMode::HalfExpand));
        d.trim_end();
        if min_frac>0 {d.pad_end(-(min_frac as i16));}
        Ok(PluralOperands::from(&d))
    };
    let a=fmt(start)?;
    let b=fmt(end)?;
    let loc=parse(locale)?;
    let rules=match kind{
        "ordinal"=>PluralRulesWithRanges::try_new_ordinal((&loc).into()),
        "cardinal"=>PluralRulesWithRanges::try_new_cardinal((&loc).into()),
        _=>return Err("RangeError: invalid plural rule type".into()),
    }.map_err(|e|format!("RangeError: plural ranges unavailable: {e}"))?;
    Ok(plural_category_name(rules.category_for_range(a,b)).into())
}
