//! Intl.PluralRules with ICU4X CLDR cardinal/ordinal rules.
//! JS option evaluation, receiver branding and resolvedOptions descriptors
//! are deliberately separate from locale-data selection.
use crate::vm::interpreter::Interpreter;
use crate::runtime::value::{ObjectRef,Value};
use crate::vm::intl_support::symbol_key;
use crate::runtime::symbol::well_known_symbol;
use crate::ir::types::ElemKind;

const FIELDS:&[&str]=&[
    "locale","type","notation","compactDisplay","minimumIntegerDigits","minimumFractionDigits",
    "maximumFractionDigits","minimumSignificantDigits","maximumSignificantDigits",
    "pluralCategories","roundingIncrement","roundingMode","roundingPriority",
    "trailingZeroDisplay",
];

impl Interpreter {
    pub(super) fn intl_plural_proto(&mut self)->ObjectRef{
        if let Some(o)=self.builtin_protos.get("Intl.PluralRules"){return *o;}
        let names=["resolvedOptions","select","selectRange","constructor"];
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        let mut fields=names.iter().map(|n|n.to_string()).collect::<Vec<_>>();
        fields.push(tag.clone());
        let shape=self.heap.create_shape("Intl.PluralRulesPrototype".into(),fields,vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,names.len()+1);
        for (i,n) in names.iter().enumerate(){
            self.heap.get_mut(o).fields[i]=Value::BuiltinMethod{
                receiver:Box::new(Value::Null),
                method:if *n=="constructor"{"Intl.PluralRules".into()}else{format!("Intl.PluralRules.{n}")},
            };
            self.property_attrs.insert((o.0,(*n).to_owned()),(true,false,true));
        }
        self.heap.get_mut(o).fields[names.len()]=Value::String("Intl.PluralRules".into());
        self.property_attrs.insert((o.0,tag),(false,false,true));
        let parent=self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(parent));
        self.builtin_protos.insert("Intl.PluralRules".into(),o);
        o
    }
    fn intl_plural_this(&self,recv:&Value)->Result<ObjectRef,String>{
        if let Value::Object(o)=recv {
            if self.intl_shape_name(*o).as_deref()==Some("Intl.PluralRules"){return Ok(*o);}
        }
        Err("TypeError: Intl.PluralRules incompatible receiver".into())
    }
    fn intl_plural_prop(&self,o:ObjectRef,key:&str)->Value{
        let shape=self.heap.get_shape(self.heap.get(o).shape_id);
        let Some(shape)=shape else{return Value::Undefined};
        let k=format!("«pr»{key}");
        let Some(i)=shape.field_names.iter().position(|f|f==&k) else {return Value::Undefined};
        self.heap.get(o).fields.get(i).cloned().unwrap_or(Value::Undefined)
    }
    fn intl_plural_str(&self,o:ObjectRef,key:&str)->String {
        if let Value::String(s)=self.intl_plural_prop(o,key){s.to_string()}else{String::new()}
    }
    fn intl_plural_int(&self,o:ObjectRef,key:&str,default:u8)->u8 {
        match self.intl_plural_prop(o,key){Value::Number(n)=>n as u8,_=>default}
    }
    pub(super) fn intl_plural_construct(&mut self,args:&[Value])->Result<Value,String>{
        let locale=self.numberformat_locales(args.first().unwrap_or(&Value::Undefined))?;
        let opts=args.get(1).cloned().unwrap_or(Value::Undefined);
        if matches!(opts,Value::Null){
            return Err("TypeError: Intl.PluralRules options cannot be null".into())
        }
        let opts=if matches!(opts,Value::Undefined){opts}else{self.intl_to_object(opts)?};
        self.numberformat_string(&opts,"localeMatcher",&["lookup","best fit"],"best fit")?;
        let typ=self.numberformat_string(&opts,"type",&["cardinal","ordinal"],"cardinal")?;
        let notation=self.numberformat_string(&opts,"notation",
            &["standard","scientific","engineering","compact"],"standard")?;
        let compact=self.numberformat_string(&opts,"compactDisplay",&["short","long"],"short")?;
        let min_int=self.numberformat_int(&opts,"minimumIntegerDigits",1,21,1)?;
        let min_frac=self.numberformat_option(&opts,"minimumFractionDigits")?;
        let max_frac=self.numberformat_option(&opts,"maximumFractionDigits")?;
        let min_sig=self.numberformat_option(&opts,"minimumSignificantDigits")?;
        let max_sig=self.numberformat_option(&opts,"maximumSignificantDigits")?;
        let increment=match self.numberformat_option(&opts,"roundingIncrement")?{
            Some(v)=>{
                let n=self.intl_to_number(&v)?;
                if !n.is_finite()||!(1.0..=5000.0).contains(&n){return Err("RangeError: invalid roundingIncrement".into());}
                n.trunc() as u16
            },None=>1
        };
        if !matches!(increment,1|2|5|10|20|25|50|100|200|250|500|1000|2000|2500|5000){return Err("RangeError: invalid roundingIncrement".into());}
        let rounding_mode=self.numberformat_string(&opts,"roundingMode",
            &["ceil","floor","expand","trunc","halfCeil","halfFloor","halfExpand",
              "halfTrunc","halfEven"],"halfExpand")?;
        let mut priority=self.numberformat_string(&opts,"roundingPriority",
            &["auto","morePrecision","lessPrecision"],"auto")?;
        let trailing=self.numberformat_string(&opts,"trailingZeroDisplay",
            &["auto","stripIfInteger"],"auto")?;
        let compact_default=notation=="compact"&&priority=="auto"&&min_frac.is_none()&&max_frac.is_none()&&min_sig.is_none()&&max_sig.is_none();
        if compact_default{priority="morePrecision".into();}
        let need_fraction=priority!="auto"||(min_sig.is_none()&&max_sig.is_none());
        let need_significant=priority!="auto"||min_sig.is_some()||max_sig.is_some();
        let get=|this:&mut Self,v:Option<Value>,lo:f64,hi:f64|->Result<Option<u8>,String>{
            if let Some(v)=v{let n=this.intl_to_number(&v)?;if !n.is_finite()||n<lo||n>hi{return Err("RangeError: invalid digit count".into());}Ok(Some(n.trunc() as u8))}else{Ok(None)}
        };
        let (min_frac,max_frac)=if compact_default{(Some(0),Some(0))}else if need_fraction{
            let lo=get(self,min_frac,0.,100.)?.unwrap_or(0);
            let hi=get(self,max_frac,0.,100.)?.unwrap_or(lo.max(3));
            if hi<lo{return Err("RangeError: invalid fraction digit range".into());}
            (Some(lo),Some(hi))
        }else{(None,None)};
        let (min_sig,max_sig)=if compact_default{(Some(1),Some(2))}else if need_significant{
            let lo=get(self,min_sig,1.,21.)?.unwrap_or(1);
            let hi=get(self,max_sig,1.,21.)?.unwrap_or(21);
            if hi<lo{return Err("RangeError: invalid significant digit range".into());}
            (Some(lo),Some(hi))
        }else{(None,None)};
        if increment!=1{
            if need_significant||priority!="auto"{return Err("TypeError: roundingIncrement requires fraction rounding".into());}
            if min_frac!=max_frac{return Err("RangeError: roundingIncrement requires equal fraction digits".into());}
        }
        let v=|n:Option<u8>|n.map(|x|Value::Number(x as f64)).unwrap_or(Value::Undefined);
        let values=vec![
            Value::String(locale.into()),Value::String(typ.into()),
            Value::String(notation.clone().into()),if notation=="compact"{Value::String(compact.into())}else{Value::Undefined},
            Value::Number(min_int as f64),v(min_frac),v(max_frac),v(min_sig),v(max_sig),Value::Undefined,
            Value::Number(increment as f64),Value::String(rounding_mode.into()),Value::String(priority.into()),Value::String(trailing.into()),
        ];
        let names=FIELDS.iter().map(|s|format!("«pr»{s}")).collect();
        let shape=self.heap.create_shape("Intl.PluralRules".into(),names,vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,values.len());
        self.heap.get_mut(o).fields=values;
        let proto=self.intl_plural_proto();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(proto));
        Ok(Value::Object(o))
    }
    fn intl_plural_resolved(&mut self,o:ObjectRef)->Result<Value,String>{
        let mut fields=Vec::new();
        for key in FIELDS{
            let value=if *key=="pluralCategories"{
                let locale=self.intl_plural_str(o,"locale");
                let kind=self.intl_plural_str(o,"type");
                let mut categories=if kind=="cardinal" &&
                    locale.split('-').next()==Some("gv") {
                    // Unicode CLDR 50 language_plural_rules: ICU4X 2.4 baked
                    // provider currently falls back to root for Manx. Use
                    // the actual CLDR categories, not provider root's "other".
                    // https://www.unicode.org/cldr/charts/50/supplemental/language_plural_rules.html
                    ["one","two","few","many","other"]
                        .into_iter().map(str::to_owned).collect()
                }else{
                    crate::runtime::intl::plural_categories(&locale,&kind)?
                };
                // ECMA-402 ResolvePlural: observable pluralCategories order
                // is fixed, not alphabetical or provider iteration order.
                // ICU4X returns the correct members but in a different order.
                const ORDER:&[&str]=&["zero","one","two","few","many","other"];
                categories.sort_by_key(|x|ORDER.iter().position(|key|x==key)
                    .unwrap_or(ORDER.len()));
                self.make_array_value(categories.into_iter().map(|s| Value::String(s.into())).collect())
            }else{self.intl_plural_prop(o,key)};
            if !matches!(value,Value::Undefined){fields.push(((*key).into(),value));}
        }
        Ok(self.intl_make_object(fields))
    }
    fn intl_plural_operands(&self,o:ObjectRef,n:f64)
        ->Result<(icu_plurals::PluralOperands,String),String>{
        use fixed_decimal::{Decimal,FloatPrecision,SignedRoundingMode as S,UnsignedRoundingMode as U,RoundingIncrement as I};
        let original=Decimal::try_from_f64(n,FloatPrecision::RoundTrip).map_err(|_|"RangeError: invalid plural quantity")?;
        let notation=self.intl_plural_str(o,"notation");
        let loc=crate::runtime::intl::parse(&self.intl_plural_str(o,"locale"))?;
        let compact=if notation=="compact"{
            Some(if self.intl_plural_str(o,"compactDisplay")=="long"{
                icu_decimal::CompactDecimalFormatter::try_new_long((&loc).into(),Default::default())
            }else{icu_decimal::CompactDecimalFormatter::try_new_short((&loc).into(),Default::default())}.map_err(|e|format!("RangeError: compact plural data: {e}"))?)
        }else{None};
        let magnitude=|d:&Decimal|if d.is_zero(){0}else{d.nonzero_magnitude_start()};
        let exponent_for=|m:i16|match notation.as_str(){
            "scientific"=>m,"engineering"=>m.div_euclid(3)*3,
            "compact"=>compact.as_ref().map(|f|f.compact_exponent_for_magnitude(m) as i16).unwrap_or(0),
            _=>0,
        };
        let mode=match self.intl_plural_str(o,"roundingMode").as_str(){
            "ceil"=>S::Ceil,"floor"=>S::Floor,"halfCeil"=>S::HalfCeil,"halfFloor"=>S::HalfFloor,
            "expand"=>S::Unsigned(U::Expand),"trunc"=>S::Unsigned(U::Trunc),"halfTrunc"=>S::Unsigned(U::HalfTrunc),
            "halfEven"=>S::Unsigned(U::HalfEven),_=>S::Unsigned(U::HalfExpand),
        };
        let max_frac=self.intl_plural_int(o,"maximumFractionDigits",3) as i16;
        let min_frac=self.intl_plural_int(o,"minimumFractionDigits",0) as i16;
        let sig=self.intl_plural_int(o,"maximumSignificantDigits",0) as i16;
        let priority=self.intl_plural_str(o,"roundingPriority");
        let mut inc=match self.intl_plural_prop(o,"roundingIncrement"){Value::Number(n)=>n as u16,_=>1};
        let mut pos=-max_frac;
        while inc>1&&inc%10==0{inc/=10;pos+=1;}
        let inc=match inc{2=>I::MultiplesOf2,5=>I::MultiplesOf5,25=>I::MultiplesOf25,_=>I::MultiplesOf1};
        let mut exponent=exponent_for(magnitude(&original));
        let mut d=original.clone();
        for _ in 0..2{
            d=original.clone();d.multiply_pow10(-exponent);
            let sig_pos=magnitude(&d)-sig+1;
            if sig>0&&match priority.as_str(){"morePrecision"=>sig_pos<=-max_frac,"lessPrecision"=>sig_pos>=-max_frac,_=>true}{
                d.round_with_mode(sig_pos,mode);d.trim_end();
                let min_pos=(magnitude(&d)-self.intl_plural_int(o,"minimumSignificantDigits",1) as i16+1).min(0);
                d.pad_end(min_pos);
            }else{
                d.round_with_mode_and_increment(pos,mode,inc);d.trim_end();d.pad_end(-min_frac);
            }
            let next=exponent_for(magnitude(&d)+exponent);
            if next==exponent||d.is_zero(){break;}
            exponent=next;
        }
        if self.intl_plural_str(o,"trailingZeroDisplay")=="stripIfInteger"{d.trim_end_if_integer();}
        // Keep the *rounded and padded* decimal representation beside ICU
        // operands. The Manx CLDR supplement below needs visible fraction
        // digits; the source f64 would lose precision/rounding information.
        let text=d.to_string();
        if notation=="compact"{
            Ok((icu_plurals::PluralOperands::from_significand_and_exponent(
                &d.absolute,exponent as u8),text))
        }else{Ok((icu_plurals::PluralOperands::from(&d),text))}
    }
    fn manx_cardinal(rounded:&str)->icu_plurals::PluralCategory{
        use icu_plurals::PluralCategory as C;
        let raw=rounded.trim_start_matches('-');
        let (integer,frac)=raw.split_once('.').unwrap_or((raw,""));
        // CLDR cardinal Manx: v>0 → many; otherwise i mod10==1/2
        // → one/two; i mod100 in {0,20,40,60,80} → few; else other.
        // Compute modulo from the digits so large exact integers are safe.
        if !frac.is_empty(){return C::Many;}
        let mut imod100=0u32;
        for ch in integer.bytes(){
            if !ch.is_ascii_digit(){return C::Other;}
            imod100=(imod100*10+(ch-b'0') as u32)%100;
        }
        if imod100%10==1 {C::One}
        else if imod100%10==2 {C::Two}
        else if imod100%20==0 {C::Few}
        else {C::Other}
    }
    fn intl_plural_category(&self,o:ObjectRef,n:f64)->Result<icu_plurals::PluralCategory,String>{
        if !n.is_finite(){return Ok(icu_plurals::PluralCategory::Other);}
        let (operands,rounded)=self.intl_plural_operands(o,n)?;
        let locale=self.intl_plural_str(o,"locale");
        let kind=self.intl_plural_str(o,"type");
        if kind=="cardinal" && locale.split('-').next()==Some("gv"){
            return Ok(Self::manx_cardinal(&rounded));
        }
        let rules=crate::runtime::intl::plural_rules(&locale,&kind)?;
        Ok(rules.category_for(operands))
    }
    fn intl_plural_select(&mut self,o:ObjectRef,value:&Value)->Result<Value,String>{
        let n=self.intl_to_number(value)?;
        Ok(Value::String(crate::runtime::intl::plural_category_name(self.intl_plural_category(o,n)?).into()))
    }
    pub(super) fn intl_plural_method(&mut self,method:&str,recv:Value,args:&[Value])
        ->Result<Value,String>
    {
        match method{
            "Intl.PluralRules"=>Err("TypeError: Intl.PluralRules constructor requires new".into()),
            "Intl.PluralRules.supportedLocalesOf"=>self.intl_supported_locale_list(args),
            "Intl.PluralRules.resolvedOptions"=>{
                let o=self.intl_plural_this(&recv)?;
                self.intl_plural_resolved(o)
            },
            "Intl.PluralRules.select"=>{
                let o=self.intl_plural_this(&recv)?;
                self.intl_plural_select(o,args.first().unwrap_or(&Value::Undefined))
            },
            "Intl.PluralRules.selectRange"=>{
                let o=self.intl_plural_this(&recv)?;
                if args.first().is_none_or(|v|matches!(v,Value::Undefined))||args.get(1).is_none_or(|v|matches!(v,Value::Undefined)){return Err("TypeError: selectRange requires two values".into());}
                let a=self.intl_to_number(&args[0])?;
                let b=self.intl_to_number(&args[1])?;
                if a.is_nan()||b.is_nan(){return Err("RangeError: invalid PluralRules range".into());}
                let loc=crate::runtime::intl::parse(&self.intl_plural_str(o,"locale"))?;
                let rules=if self.intl_plural_str(o,"type")=="ordinal"{icu_plurals::PluralRulesWithRanges::try_new_ordinal((&loc).into())}
                    else{icu_plurals::PluralRulesWithRanges::try_new_cardinal((&loc).into())}.map_err(|e|format!("RangeError: plural range data: {e}"))?;
                let result=rules.resolve_range(self.intl_plural_category(o,a)?,self.intl_plural_category(o,b)?);
                Ok(Value::String(crate::runtime::intl::plural_category_name(result).into()))
            },
            _=>Err(format!("TypeError: unknown Intl.PluralRules method {method}")),
        }
    }
}
