use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn generic_tojson_coercion_and_property_callbacks(){
    let s=r#"
        const fn=Date.prototype.toJSON;
        if(fn.call(new Date(NaN))!==null)return false;
        if(fn.call(new Date(0))!=='1970-01-01T00:00:00.000Z')return false;
        const seq=[],o={
            [Symbol.toPrimitive](hint){seq.push('prim:'+hint);return 5;},
            get toISOString(){seq.push('get');return function(){seq.push('call');return this===o?'value':0;};}
        };
        if(fn.call(o)!=='value'||seq.join(',')!=='prim:number,get,call')return false;
        let n=0,inf={valueOf(){n++;return Infinity;},get toISOString(){throw 'wrong order';}};
        if(fn.call(inf)!==null||n!==1)return false;
        let err=false;try{fn.call({valueOf(){return 1;},toISOString:42});}catch(e){err=e instanceof TypeError;}
        return err;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
