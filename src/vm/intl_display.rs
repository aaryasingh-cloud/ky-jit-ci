//! Intl.DisplayNames, using ICU4X's locale display-name data.
use crate::vm::interpreter::Interpreter;
use crate::runtime::value::{ObjectRef,Value};
use crate::vm::intl_support::symbol_key;
use crate::runtime::symbol::well_known_symbol;
use crate::ir::types::ElemKind;
use icu_experimental::displaynames::{DisplayNamesOptions,Style,Fallback,LanguageDisplay,multi::{RegionDisplayNames,ScriptDisplayNames,LocaleDisplayNamesFormatter,LanguageDisplayNames}};
// CLDR 49 currency names, sorted for binary lookup on the embedded data.
const CURRENCY_NAMES:&str=include_str!("../runtime/intl_data/currency_display_names.tsv");
const CURRENCY_IDS:&str=include_str!("../runtime/intl_data/currency_display_ids.txt");
fn currency_record(key:&str)->Option<String>{
    let b=CURRENCY_NAMES.as_bytes();
    let(mut lo,mut hi)=(0,b.len());
    while lo<hi{
        let mid=lo+(hi-lo)/2;
        let start=if mid==0{0}else{b[..mid].iter().rposition(|c|*c==b'\n').map(|n|n+1).unwrap_or(0)};
        let end=start+b[start..].iter().position(|c|*c==b'\n').unwrap_or(b.len()-start);
        let(k,v)=CURRENCY_NAMES[start..end].split_once('\t')?;
        match k.cmp(key){
            std::cmp::Ordering::Less=>lo=end+1,
            std::cmp::Ordering::Greater=>hi=start,
            std::cmp::Ordering::Equal=>return serde_json::from_str(v).ok(),
        }
    }
    None
}
fn currency_display_name(locale:&icu_locale::Locale,code:&str)->Option<String>{
    let id=&locale.id;
    let mut candidates=vec![id.to_string()];
    // Full CLDR locale JSON contains inherited values. Prefer explicit
    // script/region, then likely script, before the base language.
    let mut maximal=id.clone();
    icu_locale::LocaleExpander::new_extended().maximize(&mut maximal);
    candidates.push(maximal.to_string());
    if let Some(script)=id.script.or(maximal.script){
        candidates.push(format!("{}-{script}",id.language));
    }
    if let Some(region)=id.region{candidates.push(format!("{}-{region}",id.language));}
    candidates.push(id.language.to_string());
    candidates.push("und".into());
    for candidate in candidates{
        if let Some(name)=currency_record(&format!("{candidate}|{code}")){return Some(name);}
    }
    None
}
const SLOTS:[&str;5]=["locale","style","type","fallback","languageDisplay"];
impl Interpreter{
    pub(super) fn intl_supported_currencies(&mut self)->Value{
        self.make_array_value(CURRENCY_IDS.lines().map(|s|Value::String(s.to_owned().into())).collect())
    }

    pub(super) fn intl_display_proto(&mut self)->ObjectRef{
        if let Some(p)=self.builtin_protos.get("Intl.DisplayNames"){return *p;}
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap());
        let shape=self.heap.create_shape("Intl.DisplayNamesPrototype".into(),vec!["constructor".into(),"of".into(),"resolvedOptions".into(),tag.clone()],vec![],0,ElemKind::PackedObject);
        let p=self.heap.allocate(shape,4);
        for (i,n) in ["constructor","of","resolvedOptions"].iter().enumerate(){
            self.heap.get_mut(p).fields[i]=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:if i==0{"Intl.DisplayNames".into()}else{format!("Intl.DisplayNames.{n}")}};
            self.property_attrs.insert((p.0,n.to_string()),(true,false,true));
        }
        self.heap.get_mut(p).fields[3]=Value::String("Intl.DisplayNames".into());
        self.property_attrs.insert((p.0,tag),(false,false,true));
        let parent=self.object_prototype();crate::vm::helpers::set_proto_link(self.heap.get_mut(p),Some(parent));
        self.builtin_protos.insert("Intl.DisplayNames".into(),p);p
    }
    pub(super) fn intl_display_construct(&mut self,args:&[Value])->Result<Value,String>{
        let locale=self.numberformat_locales(args.first().unwrap_or(&Value::Undefined))?;
        let opts=args.get(1).cloned().unwrap_or(Value::Undefined);
        if !self.intl_is_object(&opts){return Err("TypeError: DisplayNames requires an options object".into());}
        self.numberformat_string(&opts,"localeMatcher",&["lookup","best fit"],"best fit")?;
        let style=self.numberformat_string(&opts,"style",&["long","short","narrow"],"long")?;
        let kind=self.numberformat_string(&opts,"type",&["language","region","script","currency","calendar","dateTimeField"],"")?;
        if kind.is_empty(){return Err("TypeError: DisplayNames type is required".into());}
        let fallback=self.numberformat_string(&opts,"fallback",&["code","none"],"code")?;
        let display=self.numberformat_string(&opts,"languageDisplay",&["dialect","standard"],"dialect")?;
        let shape=self.heap.create_shape("Intl.DisplayNames".into(),SLOTS.iter().map(|s|format!("«dn»{s}")).collect(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,5);
        self.heap.get_mut(o).fields=[locale,style,kind,fallback,display].into_iter().map(|s| Value::String(s.into())).collect();
        let p=self.intl_display_proto();crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));Ok(Value::Object(o))
    }
    pub(super) fn intl_display_method(&mut self,method:&str,recv:Value,args:&[Value])->Result<Value,String>{
        if method=="Intl.DisplayNames"{return Err("TypeError: DisplayNames requires new".into());}
        if method=="Intl.DisplayNames.supportedLocalesOf"{return self.intl_supported_locale_list(args);}
        let Value::Object(o)=recv else{return Err("TypeError: invalid DisplayNames receiver".into());};
        if self.intl_shape_name(o).as_deref()!=Some("Intl.DisplayNames"){return Err("TypeError: invalid DisplayNames receiver".into());}
        let fields=self.heap.get(o).fields.clone();
        let get=|i:usize|if let Value::String(s)=&fields[i]{s.to_string()}else{String::new()};
        let (locale,style,kind,fallback,display)=(get(0),get(1),get(2),get(3),get(4));
        if method=="Intl.DisplayNames.resolvedOptions"{
            let rows=SLOTS.iter().enumerate().filter(|(i,_)|*i!=4||kind=="language").map(|(i,k)|(k.to_string(),fields[i].clone())).collect();
            return Ok(self.intl_make_object(rows));
        }
        if method!="Intl.DisplayNames.of"{return Err("TypeError: unknown DisplayNames method".into());}
        let code=self.intl_to_string(args.first().unwrap_or(&Value::Undefined))?;
        let loc=crate::runtime::intl::parse(&locale)?;
        let mut opts=DisplayNamesOptions::default();
        opts.style=Some(match style.as_str(){"short"=>Style::Short,"narrow"=>Style::Narrow,_=>Style::Long});
        opts.fallback=if fallback=="none"{Fallback::None}else{Fallback::Code};
        opts.language_display=if display=="standard"{LanguageDisplay::Standard}else{LanguageDisplay::Dialect};
        let err=|e|format!("RangeError: display name data: {e}");
        let (canonical,result)=match kind.as_str(){
            "region"=>{
                let r=code.parse::<icu_locale::subtags::Region>().map_err(|_|"RangeError: invalid region code")?;
                let canonical=r.to_string();
                let f=RegionDisplayNames::try_new((&loc).into(),opts).map_err(err)?;
                (canonical,f.of(r).map(str::to_owned))
            },
            "script"=>{
                let r=code.parse::<icu_locale::subtags::Script>().map_err(|_|"RangeError: invalid script code")?;
                let canonical=r.to_string();
                let f=ScriptDisplayNames::try_new((&loc).into(),opts).map_err(err)?;
                (canonical,f.of(r).map(str::to_owned))
            },
            "language"=>{
                let r=crate::runtime::intl::parse(&code)?;
                if !r.extensions.is_empty(){return Err("RangeError: invalid language display code".into());}
                let canonical=r.id.to_string();
                let result=if r.id.script.is_none()&&r.id.region.is_none()&&r.id.variants.is_empty(){
                    let f=LanguageDisplayNames::try_new((&loc).into(),opts).map_err(err)?;
                    f.of(r.id.language).map(str::to_owned)
                }else{
                    let f=LocaleDisplayNamesFormatter::try_new((&loc).into(),opts).map_err(err)?;
                    let text=f.of(&r).into_owned();if text==canonical{None}else{Some(text)}
                };
                (canonical,result)
            },
            "currency"=>{
                if code.len()!=3||!code.bytes().all(|b|b.is_ascii_alphabetic()){return Err("RangeError: invalid currency code".into());}
                let canonical=code.to_ascii_uppercase();
                let name=currency_display_name(&loc,&canonical);
                (canonical,name)
            },
            "calendar"=>{
                if !code.split('-').all(|s|(3..=8).contains(&s.len())&&s.bytes().all(|b|b.is_ascii_alphanumeric())){return Err("RangeError: invalid calendar code".into());}
                let canonical=crate::runtime::intl::extension(&format!("und-u-ca-{code}"),"ca")?.unwrap_or(code.to_ascii_lowercase());
                let name=crate::runtime::intl::date_pattern(&loc,&format!("calendar|{canonical}"));
                (canonical,name)
            },
            "dateTimeField"=>{
                if !matches!(code.as_str(),"era"|"year"|"quarter"|"month"|"weekOfYear"|"weekday"|"day"|"dayPeriod"|"hour"|"minute"|"second"|"timeZoneName"){return Err("RangeError: invalid dateTimeField code".into());}
                let key=match code.as_str(){"weekOfYear"=>"week","dayPeriod"=>"dayperiod","timeZoneName"=>"zone",_=>&code};
                let name=crate::runtime::intl::date_pattern(&loc,&format!("datefield|{key}|{style}"))
                    .or_else(||crate::runtime::intl::date_pattern(&loc,&format!("datefield|{key}|long")));
                (code,name)
            },
            _=>return Err("TypeError: invalid DisplayNames type".into())
        };
        Ok(result.map(|s| Value::String(s.into())).unwrap_or_else(||if fallback=="code"{Value::String(canonical.into())}else{Value::Undefined}))
    }
}
