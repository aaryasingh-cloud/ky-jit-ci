use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn migrated_string_trim_exact_utf16_and_aliases() {
    let source = r#"
        if (' \t\u00A0\u2028word\uFEFF '.trim() !== 'word') return false;
        if ('  word  '.trimStart() !== 'word  ') return false;
        if ('  word  '.trimEnd() !== '  word') return false;
        if ('\u0085word\u0085'.trim() !== '\u0085word\u0085') return false;
        if ('\uD800  \uDC00'.trim() !== '\uD800  \uDC00') return false;
        if (String.prototype.trim.length !== 0) return false;
        if (String.prototype.trimStart !== String.prototype.trimLeft) return false;
        if (String.prototype.trimEnd !== String.prototype.trimRight) return false;
        if (String.prototype.trimLeft.name !== 'trimStart') return false;
        if (String.prototype.trimRight.name !== 'trimEnd') return false;
        if ((' x ').trim !== String.prototype.trim) return false;
        let d = Object.getOwnPropertyDescriptor(String.prototype,'trim');
        if (!d || !d.writable || d.enumerable || !d.configurable) return false;
        return true;
    "#;
    assert_eq!(run_source(source).unwrap(), Value::Bool(true));
}

#[test]
fn migrated_string_trim_dynamic_this_and_mutability() {
    let source = r#"
        const f=String.prototype.trim;
        if (f.call('  x  ') !== 'x') return false;
        if (f.apply('  y  ',[]) !== 'y') return false;
        if (Reflect.apply(f,'  z  ',[]) !== 'z') return false;
        if (f.call(42) !== '42') return false;
        if (f.call(7n) !== '7') return false;
        for (const bad of [null,undefined,Symbol()]) {
            let threw=false;
            try { f.call(bad); } catch(e) { threw=e instanceof TypeError; }
            if (!threw) return false;
        }
        const orig=String.prototype.trim;
        String.prototype.trim=function(){return 'changed';};
        if (' x '.trim() !== 'changed') return false;
        String.prototype.trim=orig;
        if (' x '.trim() !== 'x') return false;
        return true;
    "#;
    assert_eq!(run_source(source).unwrap(), Value::Bool(true));
}

#[test]
fn migrated_string_trim_observable_object_conversion() {
    let source = r#"
        const trim = String.prototype.trim;
        let order=[];
        const custom={
            [Symbol.toPrimitive](hint){order.push(hint);return '  success  '},
            toString(){throw Error('wrong priority');}
        };
        if(trim.call(custom)!=='success'||order.join(',')!=='string')return false;
        order=[];
        const ordinary={
            toString(){order.push('toString');return {};},
            valueOf(){order.push('valueOf');return '  fallback  ';}
        };
        if(trim.call(ordinary)!=='fallback')return false;
        if(order.join(',')!=='toString,valueOf')return false;
        const failure={marker:1};
        let identity=false;
        try{trim.call({toString(){throw failure;}})}catch(e){identity=e===failure}
        if(!identity)return false;
        for(const bad of [
            {[Symbol.toPrimitive](){return {};}},
            {[Symbol.toPrimitive]:17},
            {toString(){return {}},valueOf(){return {}}}
        ]){
            let rejected=false;
            try{trim.call(bad)}catch(e){rejected=e instanceof TypeError}
            if(!rejected)return false;
        }
        if(String.prototype.trimStart.call({toString(){return '  left  '}})!=='left  ')return false;
        if(String.prototype.trimEnd.call({toString(){return '  right  '}})!=='  right')return false;
        return true;
    "#;
    assert_eq!(run_source(source).unwrap(), Value::Bool(true));
}

#[test]
fn migrated_string_trim_string_constructor_and_regexp_receiver() {
    let src = r#"
        if(new String(undefined).trim()!=='undefined')return false;
        if(new String().trim()!=='')return false;
        if(new String(null).trim()!=='null')return false;
        const re=new RegExp(/test/);
        if(Object.getPrototypeOf(re)!==RegExp.prototype)return false;
        if(re.toString!==RegExp.prototype.toString)return false;
        if(re.toString()!=='/test/')return false;
        if(String.prototype.trim.call(re)!=='/test/')return false;
        let d=Object.getOwnPropertyDescriptor(RegExp.prototype,'toString');
        return !!d&&d.value===re.toString&&d.writable&&!d.enumerable&&d.configurable;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true));
}
