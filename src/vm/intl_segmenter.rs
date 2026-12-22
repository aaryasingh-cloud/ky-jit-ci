//! Intl.Segmenter, %Segments% and %SegmentIterator% with ICU4X UAX #29
//! segmentation. All externally visible offsets use UTF-16 code units, not
//! Rust's UTF-8 byte offsets. SegmentData objects are freshly allocated when
//! iterated or queried (user mutation cannot affect the internal boundaries).
use crate::vm::interpreter::Interpreter;
use crate::runtime::value::{ObjectRef,Value};
use crate::vm::intl_support::symbol_key;
use crate::runtime::symbol::well_known_symbol;
use crate::ir::types::ElemKind;

impl Interpreter {
    pub(super) fn segmenter_proto(&mut self)->ObjectRef{
        const NAME:&str="Intl.Segmenter";
        if let Some(p)=self.builtin_protos.get(NAME){return *p;}
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        let fields=["segment","resolvedOptions","constructor"];
        let mut keys=fields.iter().map(|s|s.to_string()).collect::<Vec<_>>();
        keys.push(tag.clone());
        let shape=self.heap.create_shape("Intl.SegmenterPrototype".into(),keys,vec![],0,ElemKind::PackedObject);
        let p=self.heap.allocate(shape,4);
        for (i,name) in fields.iter().enumerate(){
            self.heap.get_mut(p).fields[i]=Value::BuiltinMethod{
                receiver:Box::new(Value::Null),
                method:if *name=="constructor"{"Intl.Segmenter".into()}
                    else{format!("Intl.Segmenter.{name}")},
            };
            self.property_attrs.insert((p.0,(*name).into()),(true,false,true));
        }
        self.heap.get_mut(p).fields[3]=Value::String("Intl.Segmenter".into());
        self.property_attrs.insert((p.0,tag),(false,false,true));
        let objproto=self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(p),Some(objproto));
        self.builtin_protos.insert(NAME.into(),p);
        p
    }
    fn segments_proto(&mut self)->ObjectRef{
        const NAME:&str="Intl.Segments";
        if let Some(p)=self.builtin_protos.get(NAME){return *p;}
        let iterator=symbol_key(well_known_symbol("iterator").unwrap_or(0));
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        let shape=self.heap.create_shape("Intl.SegmentsPrototype".into(),
            vec!["containing".into(),iterator.clone(),tag.clone()],vec![],0,ElemKind::PackedObject);
        let p=self.heap.allocate(shape,3);
        self.heap.get_mut(p).fields=vec![
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Intl.Segments.containing".into()},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Intl.Segments.iterator".into()},
            Value::String("Intl.Segments".into()),
        ];
        self.property_attrs.insert((p.0,"containing".into()),(true,false,true));
        self.property_attrs.insert((p.0,iterator),(true,false,true));
        self.property_attrs.insert((p.0,tag),(false,false,true));
        let objproto=self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(p),Some(objproto));
        self.builtin_protos.insert(NAME.into(),p);p
    }
    fn segment_iterator_proto(&mut self)->ObjectRef{
        const NAME:&str="Intl.SegmentIterator";
        if let Some(p)=self.builtin_protos.get(NAME){return *p;}
        let iterator=symbol_key(well_known_symbol("iterator").unwrap_or(0));
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        let shape=self.heap.create_shape("Intl.SegmentIteratorPrototype".into(),
            vec!["next".into(),iterator.clone(),tag.clone()],vec![],0,ElemKind::PackedObject);
        let p=self.heap.allocate(shape,3);
        self.heap.get_mut(p).fields=vec![
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Intl.SegmentIterator.next".into()},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Intl.SegmentIterator.iterator".into()},
            Value::String("Segmenter String Iterator".into()),
        ];
        self.property_attrs.insert((p.0,"next".into()),(true,false,true));
        self.property_attrs.insert((p.0,iterator),(true,false,true));
        self.property_attrs.insert((p.0,tag),(false,false,true));
        let objproto=self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(p),Some(objproto));
        self.builtin_protos.insert(NAME.into(),p);p
    }
    fn segmenter_this(&self,recv:&Value)->Result<ObjectRef,String>{
        if let Value::Object(o)=recv{
            if self.intl_shape_name(*o).as_deref()==Some("Intl.Segmenter"){return Ok(*o);}
        }
        Err("TypeError: Intl.Segmenter incompatible receiver".into())
    }
    fn segmenter_str(&self,o:ObjectRef,index:usize)->String{
        match self.heap.get(o).fields.get(index){
            Some(Value::String(s))=>s.to_string(),_=>String::new(),
        }
    }
    pub(super) fn intl_segmenter_construct(&mut self,args:&[Value])->Result<Value,String>{
        let locale=self.numberformat_locales(args.first().unwrap_or(&Value::Undefined))?;
        let opts=args.get(1).cloned().unwrap_or(Value::Undefined);
        if !matches!(opts,Value::Undefined)&&!self.intl_is_object(&opts){return Err("TypeError: Intl.Segmenter options must be an object".into());}
        let _matcher=self.numberformat_string(&opts,"localeMatcher",&["lookup","best fit"],"best fit")?;
        let granularity=self.numberformat_string(&opts,"granularity",&["grapheme","word","sentence"],"grapheme")?;
        let shape=self.heap.create_shape("Intl.Segmenter".into(),
            vec!["«locale»".into(),"«granularity»".into()],vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,2);
        self.heap.get_mut(o).fields=vec![Value::String(locale.into()),Value::String(granularity.into())];
        let proto=self.segmenter_proto();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(proto));
        Ok(Value::Object(o))
    }
    fn segmenter_build_segments(&mut self,text:Value,granularity:&str)
        ->Result<Value,String>
    {
        let pieces:Vec<(Value,usize,bool)>=match &text{
            Value::String(s)=>crate::runtime::intl::segment_text(s,granularity)?.into_iter().map(|(s,i,w)|(Value::String(s.into()),i,w)).collect(),
            Value::Utf16String(u)=>crate::runtime::intl::segment_units(u,granularity)?.into_iter()
                .map(|(a,b,w)|(Value::from_utf16_units(u[a..b].to_vec()),a,w)).collect(),
            _=>return Err("TypeError: invalid segment input".into()),
        };
        let mut records=Vec::with_capacity(pieces.len());
        for (s,index,word_like) in pieces {
            let shape=self.heap.create_shape("Intl.SegmentRecord".into(),
                vec!["«text»".into(),"«index»".into(),"«word»".into()],
                vec![],0,ElemKind::PackedObject);
            let rec=self.heap.allocate(shape,3);
            self.heap.get_mut(rec).fields=vec![
                s,Value::Number(index as f64),Value::Bool(word_like),
            ];
            records.push(Value::Object(rec));
        }
        let records=self.make_array_value(records);
        let shape=self.heap.create_shape("Intl.Segments".into(),
            vec!["«input»".into(),"«granularity»".into(),"«records»".into()],
            vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,3);
        self.heap.get_mut(o).fields=vec![
            text,Value::String(granularity.into()),records,
        ];
        let proto=self.segments_proto();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(proto));
        Ok(Value::Object(o))
    }
    fn segments_target(&self,recv:&Value)->Result<ObjectRef,String>{
        if let Value::Object(o)=recv{
            if self.intl_shape_name(*o).as_deref()==Some("Intl.Segments"){return Ok(*o)}
        }
        Err("TypeError: Intl.Segments method called on incompatible receiver".into())
    }
    fn segment_data_at(&mut self,segments:ObjectRef,index:usize)->Result<Value,String>{
        let fields=&self.heap.get(segments).fields;
        let text=fields.first().cloned().unwrap_or(Value::Undefined);
        let granularity=match fields.get(1){Some(Value::String(s))=>s.clone(),_=>String::new().into()};
        let records=match fields.get(2){Some(Value::Object(o))=>*o,
            _=>return Ok(Value::Undefined)};
        let Some(Value::Object(record))=self.heap.get(records).fields.get(index) else {
            return Ok(Value::Undefined);
        };
        let record=*record;
        let values=&self.heap.get(record).fields;
        let segment=values.first().cloned().unwrap_or(Value::Undefined);
        let position=values.get(1).cloned().unwrap_or(Value::Undefined);
        let word=values.get(2).cloned().unwrap_or(Value::Bool(false));
        let mut props=vec![
            ("segment".into(),segment),
            ("index".into(),position),
            ("input".into(),text),
        ];
        if granularity=="word" {props.push(("isWordLike".into(),word));}
        Ok(self.intl_make_object(props))
    }
    fn segments_len(&self,segments:ObjectRef)->usize{
        let fields=&self.heap.get(segments).fields;
        if let Some(Value::Object(records))=fields.get(2){
            self.heap.get(*records).fields.len()
        }else{0}
    }
    fn segment_iterator_create(&mut self,segments:ObjectRef)->Value{
        let shape=self.heap.create_shape("Intl.SegmentIterator".into(),
            vec!["«source»".into(),"«index»".into()],vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,2);
        self.heap.get_mut(o).fields=vec![Value::Object(segments),Value::Number(0.0)];
        let proto=self.segment_iterator_proto();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(proto));
        Value::Object(o)
    }
    pub(super) fn intl_segmenter_method(&mut self,method:&str,recv:Value,args:&[Value])
        ->Result<Value,String>
    {
        match method{
            "Intl.Segmenter"=>Err("TypeError: Intl.Segmenter constructor requires new".into()),
            "Intl.Segmenter.supportedLocalesOf"=>self.intl_supported_locale_list(args),
            "Intl.Segmenter.resolvedOptions"=>{
                let o=self.segmenter_this(&recv)?;
                Ok(self.intl_make_object(vec![
                    ("locale".into(),Value::String(self.segmenter_str(o,0).into())),
                    ("granularity".into(),Value::String(self.segmenter_str(o,1).into())),
                ]))
            },
            "Intl.Segmenter.segment"=>{
                let o=self.segmenter_this(&recv)?;
                let value=args.first().cloned().unwrap_or(Value::Undefined);
                if matches!(value,Value::Symbol(_)){
                    return Err("TypeError: Cannot convert Symbol to string".into())
                }
                let text=match value{Value::String(_)|Value::Utf16String(_)=>value,_=>Value::from_utf16_units(self.intl_to_string_units(&value)?)};
                self.segmenter_build_segments(text,&self.segmenter_str(o,1))
            },
            "Intl.Segments.containing"=>{
                let o=self.segments_target(&recv)?;
                let arg=args.first().cloned().unwrap_or(Value::Undefined);
                let n=self.intl_to_number(&arg)?;
                if n.is_infinite() {return Ok(Value::Undefined);}
                let idx=if n.is_nan() {0.0}else{n.trunc()};
                if idx<0.0 {return Ok(Value::Undefined);}
                let index=idx as usize;
                let total=self.segments_len(o);
                for i in 0..total {
                    let current=self.segment_data_at(o,i)?;
                    let pos=match self.intl_get_prop(current.clone(),Value::String("index".into()))?{
                        Value::Number(n)=>n as usize,_=>0,
                    };
                    let len=match self.intl_get_prop(current.clone(),Value::String("segment".into()))?{
                        Value::String(s)=>s.encode_utf16().count(),Value::Utf16String(u)=>u.len(),_=>0,
                    };
                    let end=pos+len;
                    if pos<=index&&index<end {return Ok(current);}
                }
                Ok(Value::Undefined)
            },
            "Intl.Segments.iterator"=>{
                let o=self.segments_target(&recv)?;
                Ok(self.segment_iterator_create(o))
            },
            "Intl.SegmentIterator.iterator"=>{
                if let Value::Object(o)=&recv{
                    if self.intl_shape_name(*o).as_deref()==Some("Intl.SegmentIterator"){
                        return Ok(recv);
                    }
                }
                Err("TypeError: iterator receiver is not SegmentIterator".into())
            },
            "Intl.SegmentIterator.next"=>{
                let Value::Object(o)=recv else{return Err("TypeError: iterator receiver missing".into())};
                if self.intl_shape_name(o).as_deref()!=Some("Intl.SegmentIterator"){
                    return Err("TypeError: iterator receiver wrong type".into());
                }
                let (segments,pos)=match self.heap.get(o).fields.as_slice(){
                    [Value::Object(s),Value::Number(p)]=> (*s,*p as usize),
                    _=>return Err("TypeError: corrupted segment iterator".into()),
                };
                let data=self.segment_data_at(segments,pos)?;
                let done=matches!(data,Value::Undefined);
                if !done {
                    self.heap.get_mut(o).fields[1]=Value::Number((pos+1) as f64);
                }
                Ok(self.intl_make_object(vec![
                    ("value".into(),data),("done".into(),Value::Bool(done))
                ]))
            },
            _=>Err(format!("TypeError: Intl.Segmenter unsupported operation {method}")),
        }
    }
}
