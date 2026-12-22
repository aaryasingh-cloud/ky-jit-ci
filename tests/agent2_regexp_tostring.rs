use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn regexp_tostring_is_generic_observable_and_continuable() {
    let source=r#"
        const re=new RegExp(/test/);
        if(re.toString()!=='/test/')return false;
        if(String.prototype.trim.call(re)!=='/test/')return false;
        if(RegExp.prototype.toString.call({source:'hi',flags:'gi'})!=='/hi/gi')return false;
        let order=[];
        const o={
            get source(){order.push('source-get');return {toString(){order.push('source-string');return 'src'}}},
            get flags(){order.push('flags-get');return {toString(){order.push('flags-string');return 'gi'}}},
        };
        if(RegExp.prototype.toString.call(o)!=='/src/gi')return false;
        if(order.join(',')!=='source-get,source-string,flags-get,flags-string')return false;
        const thrown={};
        let caught=false;
        try{RegExp.prototype.toString.call({get flags(){throw thrown},source:'x'})}
        catch(e){caught=e===thrown}
        if(!caught)return false;
        let bad=false;
        try{RegExp.prototype.toString.call({source:Symbol(),flags:''})}
        catch(e){bad=e instanceof TypeError}
        if(!bad)return false;
        bad=false;
        try{RegExp.prototype.toString.call(9)}
        catch(e){bad=e instanceof TypeError}
        return bad;
    "#;
    assert_eq!(run_source(source).unwrap(),Value::Bool(true));
}
