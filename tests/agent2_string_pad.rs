use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn agent2_pad_semantics_and_prototype_metadata() {
    let js=r#"
        if ('a'.padStart(5,'xy')!=='xyxya') return false;
        if ('a'.padEnd(4,'bc')!=='abcb') return false;
        if ('a'.padStart(3)!=='  a') return false;
        if ('abc'.padEnd(2,{toString(){throw Error('unexpected')}})!=='abc') return false;
        if ('abc'.padStart(7,'')!=='abc') return false;
        if ('a'.padEnd(2,'\uD83D\uDE00').charCodeAt(1)!==0xD83D) return false;
        if (String.prototype.padStart.length!==1 || String.prototype.padEnd.length!==1) return false;
        if (String.prototype.padStart.name!=='padStart' || String.prototype.padEnd.name!=='padEnd') return false;
        if (('a').padStart!==String.prototype.padStart) return false;
        let d=Object.getOwnPropertyDescriptor(String.prototype,'padStart');
        if(!d || d.value!==String.prototype.padStart || !d.writable || d.enumerable || !d.configurable) return false;
        return true;
    "#;
    assert_eq!(run_source(js).unwrap(),Value::Bool(true));
}
#[test]
fn agent2_pad_detached_and_observable_order() {
    let js=r#"
        const f=String.prototype.padStart;
        if(f.call('a',3,'b')!=='bba')return false;
        if(f.apply('a',[3,'c'])!=='cca')return false;
        if(Reflect.apply(f,'a',[3,'x'])!=='xxa')return false;
        let log='';
        let recv={toString(){log+='r.toString,';return {};},valueOf(){log+='r.valueOf,';return 'abc'}};
        let max={valueOf(){log+='n.valueOf,';return {};},toString(){log+='n.toString,';return '6'}};
        let fill={toString(){log+='f.toString,';return {};},valueOf(){log+='f.valueOf,';return 'XY'}};
        if(f.call(recv,max,fill)!=='XYXabc')return false;
        return log==='r.toString,r.valueOf,n.valueOf,n.toString,f.toString,f.valueOf,';
    "#;
    assert_eq!(run_source(js).unwrap(),Value::Bool(true));
}
#[test]
fn agent2_pad_conversions_errors_and_skip_fill() {
    let js=r#"
        let count=0;
        let fill={toString(){++count;throw Error('fill should not be touched')}};
        if('abc'.padStart(1,fill)!=='abc'||count!==0)return false;
        if('a'.padStart(NaN,fill)!=='a'||count!==0)return false;
        if(String.prototype.padEnd.call(12,5,'x')!=='12xxx')return false;
        for(const bad of [null,undefined,Symbol('s')]){
            let threw=false;
            try {String.prototype.padEnd.call(bad,3,'x')}catch(e){threw=e instanceof TypeError}
            if(!threw)return false;
        }
        let threw=false;
        try{'a'.padStart(3n,'x')}catch(e){threw=e instanceof TypeError}
        if(!threw)return false;
        threw=false;
        try{'a'.padStart(3,Symbol('x'))}catch(e){threw=e instanceof TypeError}
        if(!threw)return false;
        return true;
    "#;
    assert_eq!(run_source(js).unwrap(),Value::Bool(true));
}
