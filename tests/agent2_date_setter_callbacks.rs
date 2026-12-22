use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn setters_preserve_snapshot_and_ordered_observable_conversion(){
    let s=r#"
        const d=new Date(0),log=[];
        const a={valueOf(){log.push('a');d.setTime(10000);return 3;}};
        const b={valueOf(){log.push('b');return 5;}};
        const t=d.setUTCMonth(a,b);
        if(log.join(',')!=='a,b'||d.getTime()!==t||t!==Date.UTC(1970,3,5))return false;
        const bad=new Date(NaN),v={valueOf(){bad.setTime(9000);return 7;}};
        if(!Number.isNaN(bad.setUTCMonth(v))||bad.getTime()!==9000)return false;
        let threw=false;
        try{d.setUTCFullYear({[Symbol.toPrimitive](hint){if(hint!=='number')throw 'wrong';throw new SyntaxError('stop');}});}
        catch(e){threw=e instanceof SyntaxError&&e.message==='stop';}
        if(!threw)return false;
        const v1=new Date(0),v2=new Date(0),v3=new Date(0);
        if(v1.setUTCFullYear('2000')!==Date.UTC(2000,0,1))return false;
        if(v2.setTime(true)!==1||v3.setTime(null)!==0)return false;
        return new Date(0).setUTCFullYear(2000)===Date.UTC(2000,0,1);
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
