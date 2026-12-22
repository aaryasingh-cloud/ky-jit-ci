use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn complete_date_prototype_methods_and_observable_primitive_order(){
    let s=r#"
        const names=['getTime','getUTCFullYear','setUTCMonth','toISOString','toJSON','toUTCString','toGMTString','setYear','toTemporalInstant'];
        for(const n of names){if(typeof Date.prototype[n]!=='function')return false;}
        if(Date.prototype.toGMTString!==Date.prototype.toUTCString)return false;
        if(Date.prototype.getUTCFullYear.length!==0||Date.prototype.setUTCMonth.length!==2)return false;
        if(Date.UTC.length!==7||Date.now.length!==0||Date.parse.length!==1)return false;
        const s=Symbol.toPrimitive;
        if(Date.prototype[s].name!=='[Symbol.toPrimitive]')return false;
        let a=[],o={toString(){a.push('s');return 'text';},valueOf(){a.push('v');return 42;}};
        const conv=Date.prototype[s];
        if(conv.call(o,'default')!=='text'||a.join('')!=='s')return false;
        a=[];if(conv.call(o,'number')!==42||a.join('')!=='v')return false;
        let d=new Date(0);d.getTime=function(){return 8;};
        if(d.getTime()!==8)return false;
        return Object.getOwnPropertyDescriptor(Date,'UTC').writable===true;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
