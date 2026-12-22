//! Shared prepared ECMA-402 date formatter, migrated from the reference interpreter.
use crate::runtime::value::Value;
use icu_datetime::{DateTimeFormatter,fieldbag::DateTimeFieldBag,fieldsets::enums::CompositeFieldSet};
use icu_time::{Time,TimeZone as IcuZone,ZonedDateTime as IcuDateTime,zone::{UtcOffset,ZoneNameTimestamp,models::AtTime,TimeZoneInfo,iana::IanaParserExtendedBorrowed}};
use icu_calendar::{Date,Iso,AnyCalendarKind};
use writeable::{Writeable,PartsWrite,Part};
pub(crate) const FIELDS:[(&str,&[&str],&[&str]);10]=[
 ("weekday",&["narrow","short","long"],&["EEEEE","EEE","EEEE"]),
 ("era",&["narrow","short","long"],&["GGGGG","GGG","GGGG"]),
 ("year",&["2-digit","numeric"],&["yy","y"]),
 ("month",&["2-digit","numeric","narrow","short","long"],&["MM","M","MMMMM","MMM","MMMM"]),
 ("day",&["2-digit","numeric"],&["dd","d"]),
 ("dayPeriod",&["narrow","short","long"],&["BBBBB","B","BBBB"]),
 ("hour",&["2-digit","numeric"],&["jj","j"]),
 ("minute",&["2-digit","numeric"],&["mm","m"]),
 ("second",&["2-digit","numeric"],&["ss","s"]),
 ("timeZoneName",&["short","long","shortOffset","longOffset","shortGeneric","longGeneric"],&["z","zzzz","O","OOOO","v","vvvv"]),
];
pub(crate) fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let mp = (m as i64 + 9) % 12; // Mar=0 … Feb=11
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe.wrapping_mul(365).wrapping_add(yoe / 4).wrapping_sub(yoe / 100).wrapping_add(doy);
    era.wrapping_mul(146097).wrapping_add(doe).wrapping_sub(719468)
}

pub(crate) fn timezone(s:&str)->Result<String,String>{
    let b=s.as_bytes();
    if matches!(b.first(),Some(b'+'|b'-')){
        let (h,m)=match b.len(){3 if b[1..].iter().all(u8::is_ascii_digit)=>(&s[1..3],"00"),5 if b[1..].iter().all(u8::is_ascii_digit)=>(&s[1..3],&s[3..5]),6 if b.get(3)==Some(&b':')&&b[1..3].iter().chain(&b[4..]).all(u8::is_ascii_digit)=>(&s[1..3],&s[4..6]),_=>return Err("RangeError: invalid offset time zone".into())};
        let h=h.parse::<u8>().map_err(|_|"RangeError: invalid offset")?;let m=m.parse::<u8>().map_err(|_|"RangeError: invalid offset")?;
        if h>23||m>59{return Err("RangeError: invalid offset time zone".into());}
        return Ok(format!("{}{:02}:{:02}",if b[0]==b'-'&&(h!=0||m!=0){"-"}else{"+"},h,m));
    }
    let p=IanaParserExtendedBorrowed::new().parse(s);
    if p.time_zone==IcuZone::UNKNOWN{return Err("RangeError: invalid time zone".into());}
    Ok(p.normalized.to_string())
}
// Rata Die 719163 is 1970-01-01. Both inputs are validated calendar
// dates, and the ECMA-262/Temporal year limits are inside ICU's RD range.
pub(crate) fn iso_date(y:i64,m:u32,d:u32)->Date<Iso>{
    Date::from_rata_die(icu_calendar::types::RataDie::new(days_from_civil(y,m,d)+719163),Iso)
}
pub(crate) fn input(ms:f64,tz:&str)->Result<IcuDateTime<Iso,TimeZoneInfo<AtTime>>,String>{
    if !ms.is_finite()||ms.abs()>8.64e15{return Err("RangeError: invalid date time".into());}
    input_ns(ms.trunc() as i128*1_000_000,tz)
}
pub(crate) fn input_ns(ns:i128,tz:&str)->Result<IcuDateTime<Iso,TimeZoneInfo<AtTime>>,String>{
    let zone=temporal_rs::TimeZone::try_from_str(tz).map_err(|e|format!("RangeError: {e}"))?;
    let cal=temporal_rs::Calendar::try_from_utf8(b"iso8601").map_err(|e|format!("RangeError: {e}"))?;
    let z=temporal_rs::ZonedDateTime::try_new(ns,zone,cal).map_err(|e|format!("RangeError: {e}"))?;
    let date=iso_date(z.year() as i64,z.month() as u32,z.day() as u32);
    let time=Time::try_new(z.hour(),z.minute(),z.second(),z.millisecond() as u32*1_000_000+z.microsecond() as u32*1000+z.nanosecond() as u32).map_err(|e|format!("RangeError: {e}"))?;
    let id=IcuZone::from_iana_id(tz);
    let zone=id.with_offset(UtcOffset::try_from_seconds((z.offset_nanoseconds()/1_000_000_000) as i32).ok()).with_zone_name_timestamp(ZoneNameTimestamp::from_epoch_seconds(ns.div_euclid(1_000_000_000) as i64));
    Ok(IcuDateTime{date,time,zone})
}
pub(crate) fn calendar_name(k:AnyCalendarKind)->&'static str{
    use AnyCalendarKind::*;
    match k{Buddhist=>"buddhist",Chinese=>"chinese",Coptic=>"coptic",Dangi=>"dangi",Ethiopian=>"ethiopic",EthiopianAmeteAlem=>"ethioaa",Gregorian=>"gregory",Hebrew=>"hebrew",Indian=>"indian",HijriTabularTypeIIFriday=>"islamic-civil",HijriTabularTypeIIThursday=>"islamic-tbla",HijriUmmAlQura|HijriSimulatedMecca=>"islamic-umalqura",Iso=>"iso8601",Japanese=>"japanese",Persian=>"persian",Roc=>"roc",_=>"gregory"}
}
pub(crate) type DateParts=Vec<(String,String,String)>;
// ICU field-set conversion promotes a bare minute/second or day period
// to a complete time. Use CLDR patterns directly for these subsets.
pub(crate) fn time_subset(loc:&icu_locale::Locale,bag:&DateTimeFieldBag,time:Time,hc:&str)->Option<DateParts>{
    use icu_datetime::fieldbag::field::{DayPeriod,Hour,Minute,Second};
    if bag.era.is_some()||bag.year.is_some()||bag.month.is_some()||bag.day.is_some()||bag.weekday.is_some()||bag.time_zone_name.is_some(){return None;}
    let h=time.hour.number();let m=time.minute.number();let s=time.second.number();let ns=time.subsecond.number();
    let digits=|n:u32,min:usize|->Option<String>{
        use icu_decimal::{DecimalFormatter,options::{DecimalFormatterOptions,GroupingStrategy}};
        let mut opts=DecimalFormatterOptions::default();opts.grouping_strategy=Some(GroupingStrategy::Never);
        let fmt=DecimalFormatter::try_new(loc.into(),opts).ok()?;
        let mut val=fixed_decimal::Decimal::from(n);val.pad_start(min as i16);
        Some(fmt.format(&val).to_string())
    };
    let day=bag.day_period.and_then(|p|crate::runtime::intl::flexible_day_period(loc,match p{
        DayPeriod::FlexibleLong=>"wide",DayPeriod::FlexibleNarrow=>"narrow",_=>"abbreviated"
    },h,m,s,ns));
    let pattern=if bag.hour.is_none()&&bag.minute.is_none()&&bag.second.is_none()&&day.is_some()&&bag.fractional_second_digits.is_none(){"B".to_owned()}
        else if bag.hour.is_none()&&bag.day_period.is_none(){
            match (bag.minute,bag.second){
                (Some(_),Some(_))=>crate::runtime::intl::date_pattern(loc,"pattern|ms")?,
                (Some(_),None)=>if matches!(bag.minute,Some(Minute::TwoDigit)){"mm".into()}else{"m".into()},
                (None,Some(_))=>if matches!(bag.second,Some(Second::TwoDigit)){"ss".into()}else{"s".into()},
                _=>return None,
            }
        }else if day.is_some()&&bag.hour.is_some()&&bag.second.is_none()&&bag.fractional_second_digits.is_none()&&matches!(hc,"h11"|"h12"){
            crate::runtime::intl::date_pattern(loc,if bag.minute.is_some(){"pattern|Bhm"}else{"pattern|Bh"})?
        }else{return None};
    let mut out=vec![];let mut chars=pattern.chars().peekable();let mut quoted=false;
    let mut literal=String::new();
    let push=|out:&mut DateParts,k:&str,v:String|{if !v.is_empty(){out.push((k.into(),v,"shared".into()));}};
    while let Some(c)=chars.next(){
        if c==char::from(39u8){
            if chars.peek()==Some(&char::from(39u8)){chars.next();literal.push(char::from(39u8));}
            else{quoted=!quoted;}
            continue;
        }
        if quoted||!matches!(c,'B'|'h'|'K'|'H'|'k'|'m'|'s'){literal.push(c);continue;}
        push(&mut out,"literal",std::mem::take(&mut literal));
        let mut count=1;while chars.peek()==Some(&c){chars.next();count+=1;}
        match c{
            'B'=>push(&mut out,"dayPeriod",day.clone()?),
            'h'|'K'|'H'|'k'=>{
                let hour=match hc{"h11"=>h%12,"h12"=>if h%12==0{12}else{h%12},"h24"=>if h==0{24}else{h},_=>h};
                push(&mut out,"hour",digits(hour as u32,if matches!(bag.hour,Some(Hour::TwoDigit)){2}else{count})?);
            },
            'm'=>push(&mut out,"minute",digits(m as u32,count)?),
            's'=>{
                push(&mut out,"second",digits(s as u32,count)?);
                if let Some(f)=bag.fractional_second_digits{
                    let width=match f{icu_datetime::fieldbag::field::FractionalSecondDigits::F1=>1,icu_datetime::fieldbag::field::FractionalSecondDigits::F2=>2,icu_datetime::fieldbag::field::FractionalSecondDigits::F3=>3,_=>return None};
                    // FractionalSecondDigits is a 1-9-valued enum.
                    if !(1..=9).contains(&width){return None;}
                    let numbering=crate::runtime::intl::decimal_numbering_system(&loc.to_string()).ok()?;
                    let separator=crate::runtime::intl::number_pattern(loc,&numbering,"symbols","decimal").unwrap_or_else(||".".into());
                    push(&mut out,"literal",separator);
                    push(&mut out,"fractionalSecond",digits(ns/10u32.pow(9-width as u32),width as usize)?);
                }
            },
            _=>unreachable!()
        }
    }
    push(&mut out,"literal",literal);
    Some(out)
}
// Respect explicit ECMA-402 widths and selected numbering system even
// where ICU's field-set model uses an approximate skeleton.
pub(crate) fn normalize_date_parts(loc:&icu_locale::Locale,bag:&DateTimeFieldBag,rows:&mut DateParts){
    use icu_datetime::fieldbag::field::{Year,Hour};
    let ns=crate::runtime::intl::decimal_numbering_system(&loc.to_string()).unwrap_or_else(|_|"latn".into());
    let map=crate::runtime::intl::supplemental_digit_map(loc);
    let zero=crate::runtime::intl::simple_digits(&ns).and_then(|s|s.chars().next()).unwrap_or('0');
    for(k,v,_)in rows.iter_mut(){
        if matches!(k.as_str(),"year"|"month"|"day"|"hour"|"minute"|"second"|"fractionalSecond"|"relatedYear"){
            if let Some(map)=&map{*v=crate::runtime::intl::remap_digits(v,map);}
        }
        if k=="year"&&matches!(bag.year,Some(Year::TwoDigit)){
            let ds:Vec<char>=v.chars().collect();
            if ds.iter().all(|c|crate::runtime::intl::simple_digits(&ns).is_some_and(|x|x.contains(*c))){
                let mut result:String=ds.iter().skip(ds.len().saturating_sub(2)).collect();
                if result.chars().count()==1{result.insert(0,zero);}
                *v=result;
            }
        }
        if k=="hour"&&matches!(bag.hour,Some(Hour::TwoDigit))&&v.chars().count()==1{v.insert(0,zero);}
    }
    let sep=if matches!(ns.as_str(),"arab"|"arabext"){Some("٫".into())}
        else{crate::runtime::intl::number_pattern(loc,&ns,"symbols","decimal")};
    if let Some(sep)=sep{
        for i in 1..rows.len().saturating_sub(1){
            if rows[i-1].0=="second"&&rows[i].0=="literal"&&rows[i+1].0=="fractionalSecond"{
                rows[i].1=sep.clone();
            }
        }
    }
}
pub(crate) fn fix_hour_cycle(loc:&icu_locale::Locale,hc:&str,time:Time,rows:&mut DateParts){
    let h=time.hour.number();
    if hc!="h24"||h!=0{return;}
    if let Ok(v)=crate::runtime::intl::decimal_format(&loc.to_string(),24.,0,0,false){
        for(k,s,_)in rows{if k=="hour"{*s=v.clone();}}
    }
}
pub(crate) struct Sink{pub(crate) rows:Vec<(String,String,String)>,pub(crate) kind:String,pub(crate) source:String}
impl std::fmt::Write for Sink{
    fn write_str(&mut self,s:&str)->std::fmt::Result{
        if s.is_empty(){return Ok(());}
        if let Some((k,v,r))=self.rows.last_mut(){if k==&self.kind&&r==&self.source{v.push_str(s);return Ok(());}}
        self.rows.push((self.kind.clone(),s.into(),self.source.clone()));Ok(())
    }
}
impl PartsWrite for Sink{
    type SubPartsWrite=Self;
    fn with_part(&mut self,p:Part,mut f:impl FnMut(&mut Self)->std::fmt::Result)->std::fmt::Result{
        let (k,r)=(self.kind.clone(),self.source.clone());
        if p.category=="datetime"{
            if matches!(p.value,"startRange"|"endRange"){self.source=p.value.into();}
            else{self.kind=p.value.into();}
        }else if p.category=="decimal"&&self.kind=="second"{
            if p.value=="fraction"{self.kind="fractionalSecond".into();}
            else if p.value=="decimal"{self.kind="literal".into();}
        }
        let result=f(self);self.kind=k;self.source=r;result
    }
}

#[derive(Debug,Clone,Default)]
pub(crate) struct DateTimeOptions{values:Vec<(String,Value)>}
impl DateTimeOptions{
    pub(crate) const KEYS:[&'static str;20]=["localeMatcher","calendar","numberingSystem","hour12","hourCycle","timeZone","weekday","era","year","month","day","dayPeriod","hour","minute","second","fractionalSecondDigits","timeZoneName","formatMatcher","dateStyle","timeStyle"];
    pub(crate) fn text(&mut self,key:&str,s:String)->Result<(),String>{
        let allowed:&[&str]=match key{
            "localeMatcher"=>&["lookup","best fit"],
            "calendar"|"numberingSystem"=>{
                if !s.split('-').all(|v|(3..=8).contains(&v.len())&&v.bytes().all(|b|b.is_ascii_alphanumeric())){return Err("RangeError: invalid Unicode locale option".into());}
                self.values.push((key.into(),Value::String(s.to_ascii_lowercase().into())));return Ok(());
            },
            "hourCycle"=>&["h11","h12","h23","h24"],
            "timeZone"=>{self.values.push((key.into(),Value::String(timezone(&s)?.into())));return Ok(());},
            "formatMatcher"=>&["basic","best fit"],
            "dateStyle"|"timeStyle"=>&["full","long","medium","short"],
            _=>FIELDS.iter().find(|(k,_,_)|*k==key).map(|(_,a,_)|*a).ok_or("InternalError: invalid DateTime option")?,
        };
        if !allowed.contains(&s.as_str()){return Err(format!("RangeError: invalid DateTimeFormat {key} option"));}
        self.values.push((key.into(),Value::String(s.into())));Ok(())
    }
    pub(crate) fn boolean(&mut self,v:bool){self.values.push(("hour12".into(),Value::Bool(v)));}
    pub(crate) fn fraction(&mut self,n:f64)->Result<(),String>{
        if !n.is_finite()||!(1.0..=3.0).contains(&n){return Err("RangeError: invalid fractionalSecondDigits".into());}
        self.values.push(("fractionalSecondDigits".into(),Value::Number(n.trunc())));Ok(())
    }
    pub(crate) fn finish(self,locale:&str,defaults:&str,required:&str)->Result<Vec<(String,Value)>,String>{
        let get=|k:&str|self.values.iter().find(|(n,_)|n==k).map(|(_,v)|v.clone()).unwrap_or(Value::Undefined);
        let string=|k:&str|match get(k){Value::String(s)=>s.to_string(),_=>String::new()};
        let ca=string("calendar");let nu=string("numberingSystem");
        let hour12=if let Value::Bool(b)=get("hour12"){Some(b)}else{None};
        let hc=string("hourCycle");
        let tz_explicit=!matches!(get("timeZone"),Value::Undefined);
        let tz=if tz_explicit{string("timeZone")}else{"UTC".into()};
        let mut fields:Vec<(String,Value)>=vec![];let mut skeleton=String::new();let mut hour=false;
        for(k,allowed,patterns)in FIELDS{
            if k=="timeZoneName"{if let Value::Number(n)=get("fractionalSecondDigits"){
                fields.push(("fractionalSecondDigits".into(),Value::Number(n)));skeleton.push_str(&"S".repeat(n as usize));
            }}
            let v=string(k);
            if !v.is_empty(){if k=="hour"{hour=true;}skeleton.push_str(patterns[allowed.iter().position(|s|s==&v).unwrap()]);fields.push((k.into(),Value::String(v.into())));}
        }
        let ds=string("dateStyle");let ts=string("timeStyle");
        if (!ds.is_empty()||!ts.is_empty())&&!fields.is_empty(){return Err("TypeError: dateStyle/timeStyle conflict with component options".into());}
        if (required=="date"&&!ts.is_empty())||(required=="time"&&!ds.is_empty()){
            return Err("TypeError: incompatible Date locale style".into());
        }
        if !ds.is_empty(){
            skeleton.push_str(match ds.as_str(){"full"=>"yMMMMdEEEE","long"=>"yMMMMd","medium"=>"yMMMd",_=>"yyMd"});
            fields.push(("dateStyle".into(),Value::String(ds.into())));
        }
        if !ts.is_empty(){
            skeleton.push_str(match ts.as_str(){"full"=>"jmmsszzzz","long"=>"jmmssz","medium"=>"jmmss",_=>"jmm"});
            hour=true;fields.push(("timeStyle".into(),Value::String(ts.into())));
        }
        let date_fields=fields.iter().any(|(k,_)|matches!(k.as_str(),"weekday"|"year"|"month"|"day"));
        let time_fields=fields.iter().any(|(k,_)|matches!(k.as_str(),"dayPeriod"|"hour"|"minute"|"second"|"fractionalSecondDigits"));
        let styles=fields.iter().any(|(k,_)|matches!(k.as_str(),"dateStyle"|"timeStyle"));
        let need_defaults=!styles && match required{"date"=>!date_fields,"time"=>!time_fields,_=>!date_fields&&!time_fields};
        if need_defaults{
            if matches!(defaults,"date"|"all"){
                skeleton.push_str("yMd");
                for k in ["year","month","day"]{fields.push((k.into(),Value::String("numeric".into())));}
            }
            if matches!(defaults,"time"|"all"){
                skeleton.push_str("jms");hour=true;
                for k in ["hour","minute","second"]{fields.push((k.into(),Value::String("numeric".into())));}
            }
        }
        let loc=crate::runtime::intl::parse(&locale)?;
        let base=loc.id.to_string();
        let ext_ca=crate::runtime::intl::extension(&locale,"ca")?;
        let ext_nu=crate::runtime::intl::extension(&locale,"nu")?;
        let ext_hc=crate::runtime::intl::extension(&locale,"hc")?;
        let lang=loc.id.language.to_string();
        let default_hc=if lang=="ja"{"h11".into()}else{crate::runtime::intl::locale_hour_cycles(&base)?.into_iter().next().unwrap_or("h23".into())};
        let ext_hc=ext_hc.filter(|v|matches!(v.as_str(),"h11"|"h12"|"h23"|"h24"));
        let hc=if let Some(v)=hour12{
            if v{if default_hc=="h11"{"h11".into()}else{"h12".into()}}
            else{if default_hc=="h24"{"h24".into()}else{"h23".into()}}
        }else if !hc.is_empty(){hc}else{ext_hc.clone().unwrap_or(default_hc)};
        let mut prefs=vec![("hc".into(),hc.clone())];
        // Resolve a supported explicit option over a supported extension;
        // unsupported explicit values must not erase valid extensions.
        let supported=|v:&str|matches!(v,"buddhist"|"chinese"|"coptic"|"dangi"|"ethioaa"|"ethiopic"|"gregory"|"hebrew"|"indian"|"islamic-civil"|"islamic-tbla"|"islamic-umalqura"|"iso8601"|"japanese"|"persian"|"roc");
        // Canonicalize an explicit Unicode calendar type before testing support.
        // This uses the same alias table as the locale's -u-ca- extension.
        let ca=if ca.is_empty(){ca}else{crate::runtime::intl::extension(&format!("und-u-ca-{ca}"),"ca")?.unwrap_or(ca.to_string())};
        let ca=if supported(&ca){ca}else{ext_ca.clone().filter(|v|supported(v)).unwrap_or_default()};
        let (_,nu,_)=crate::runtime::intl::resolve_numbering_system(&locale,if nu.is_empty(){None}else{Some(nu.as_str())})?;
        if !ca.is_empty(){prefs.push(("ca".into(),ca.clone()));}
        if !nu.is_empty(){prefs.push(("nu".into(),nu.clone()));}
        let format_locale=crate::runtime::intl::with_unicode_options(&base,&prefs)?;
        let format_loc=crate::runtime::intl::parse(&format_locale)?;
        let bag=DateTimeFieldBag::from_skeleton(&skeleton);
        let formatter=DateTimeFormatter::try_new((&format_loc).into(),bag.to_composite_field_set()).map_err(|e|format!("RangeError: date format data: {e}"))?;
        let calendar=if ca=="iso8601" && formatter.calendar().kind()==AnyCalendarKind::Gregorian{"iso8601".to_owned()}else{calendar_name(formatter.calendar().kind()).to_owned()};
        let nu=crate::runtime::intl::decimal_numbering_system(&format_locale)?;
        let mut retain=vec![];
        if ext_ca.as_ref()==Some(&calendar){retain.push(("ca".into(),calendar.clone()));}
        if ext_nu.as_ref()==Some(&nu){retain.push(("nu".into(),nu.clone()));}
        if hour12.is_none()&&ext_hc.as_ref()==Some(&hc){retain.push(("hc".into(),hc.clone()));}
        let resolved=crate::runtime::intl::with_unicode_options(&base,&retain)?;
        let mut slots:Vec<(String,Value)>=vec![("locale".into(),Value::String(resolved.into())),("calendar".into(),Value::String(calendar.into())),("numberingSystem".into(),Value::String(nu.into())),("timeZone".into(),Value::String(tz.into()))];
        if hour{slots.push(("hourCycle".into(),Value::String(hc.clone().into())));slots.push(("hour12".into(),Value::Bool(matches!(hc.as_str(),"h11"|"h12"))));}
        slots.extend(fields);
        slots.push(("«defaulted»".into(),Value::Bool(need_defaults)));
        slots.push(("«tzExplicit»".into(),Value::Bool(tz_explicit)));
        slots.push(("«skeleton»".into(),Value::String(skeleton.into())));slots.push(("«formatLocale»".into(),Value::String(format_locale.into())));
        Ok(slots)
    }
}
pub(crate) fn temporal_skeleton(kind:&str,slot:impl Fn(&str)->Value)->Result<String,String>{
        let string=|k:&str|match slot(k){Value::String(s)=>s.to_string(),_=>String::new()};
        let date=matches!(kind,"PlainDate"|"PlainDateTime"|"PlainYearMonth"|"PlainMonthDay"|"Instant"|"ZonedDateTime");
        let time=matches!(kind,"PlainTime"|"PlainDateTime"|"Instant"|"ZonedDateTime");
        let zone=matches!(kind,"Instant"|"ZonedDateTime");
        let allowed=|k:&str|match k{
            "weekday"=>date&&!matches!(kind,"PlainYearMonth"|"PlainMonthDay"),
            "year"|"era"=>date&&kind!="PlainMonthDay",
            "month"=>date,
            "day"=>date&&kind!="PlainYearMonth",
            "timeZoneName"=>zone,
            _=>time,
        };
        let defaulted=slot("«defaulted»")==Value::Bool(true);
        let ds=string("dateStyle");let ts=string("timeStyle");
        let mut skeleton=String::new();
        if defaulted{
            if date{
                if allowed("year"){skeleton.push('y');}
                if allowed("era"){let era=string("era");if let Some(i)=["narrow","short","long"].iter().position(|v|*v==era){skeleton.push_str(["GGGGG","GGG","GGGG"][i]);}}
                skeleton.push('M');
                if allowed("day"){skeleton.push('d');}
            }
            if time{skeleton.push_str("jms");}
            if zone{
                let zone_name=string("timeZoneName");
                if let Some(i)=["short","long","shortOffset","longOffset","shortGeneric","longGeneric"].iter().position(|v|*v==zone_name){
                    skeleton.push_str(["z","zzzz","O","OOOO","v","vvvv"][i]);
                }else if kind=="ZonedDateTime"{skeleton.push('z');}
            }
        }else if !ds.is_empty()||!ts.is_empty(){
            if date&&!ds.is_empty(){
                if allowed("year"){skeleton.push_str(if ds=="short"{"yy"}else{"y"});}
                skeleton.push_str(match ds.as_str(){"full"|"long"=>"MMMM","medium"=>"MMM",_=>"M"});
                if allowed("day"){skeleton.push('d');}
                if ds=="full"&&allowed("weekday"){skeleton.push_str("EEEE");}
            }
            if time&&!ts.is_empty(){
                skeleton.push_str(match ts.as_str(){"short"=>"jmm",_=>"jmmss"});
                if zone{if ts=="full"{skeleton.push_str("zzzz");}else if ts=="long"{skeleton.push('z');}}
            }
        }else{
            for (k,values,patterns) in FIELDS{
                if !allowed(k){continue;}
                let v=string(k);
                if let Some(i)=values.iter().position(|s|s==&v){skeleton.push_str(patterns[i]);}
            }
            if time{if let Value::Number(n)=slot("fractionalSecondDigits"){skeleton.push_str(&"S".repeat(n as usize));}}
        }
        if skeleton.is_empty(){return Err("TypeError: no matching Temporal format components".into());}
        Ok(skeleton)
    }

pub(crate) fn format_temporal_parts(start:IcuDateTime<Iso,TimeZoneInfo<AtTime>>,skeleton:&str,locale:&str,hc:&str)->Result<String,String>{
        let loc=crate::runtime::intl::parse(locale)?;
        let fmt=DateTimeFormatter::<CompositeFieldSet>::try_new((&loc).into(),DateTimeFieldBag::from_skeleton(&skeleton).to_composite_field_set()).map_err(|e|format!("RangeError: {e}"))?;
        let bag=DateTimeFieldBag::from_skeleton(&skeleton);
        
        let mut sink=Sink{rows:vec![],kind:"literal".into(),source:"shared".into()};
        if let Some(rows)=time_subset(&loc,&bag,start.time,hc){sink.rows=rows;}
        else{fmt.format(&start).write_to_parts(&mut sink).map_err(|_|"RangeError: date formatting failed")?;}
        fix_hour_cycle(&loc,hc,start.time,&mut sink.rows);
        normalize_date_parts(&loc,&bag,&mut sink.rows);
        Ok(sink.rows.into_iter().map(|(_,v,_)|v).collect())
    }

pub(crate) fn format_instant(ns:i128,slots:&[(String,Value)])->Result<String,String>{
    let slot=|k:&str|slots.iter().find(|(n,_)|n==k).map(|(_,v)|v.clone()).unwrap_or(Value::Undefined);
    let string=|k:&str|match slot(k){Value::String(s)=>s.to_string(),_=>String::new()};
    let start=input_ns(ns,&string("timeZone"))?;
    let skeleton=temporal_skeleton("Instant",slot)?;
    format_temporal_parts(start,&skeleton,&string("«formatLocale»"),&string("hourCycle"))
}
