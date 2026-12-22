use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
#[test]
fn temporal_prototype_ordinary_own_properties_and_function_descriptors(){
    let script=r#"
       const p=Temporal.Instant.prototype;
       const tag=Symbol.toStringTag;
       if(p.constructor!==Temporal.Instant)return false;
       if(Object.getPrototypeOf(p)!==Object.prototype)return false;
       if(Object.prototype.toString.call(p)!=='[object Temporal.Instant]')return false;
       if(p[tag]!=='Temporal.Instant')return false;
       let d=Object.getOwnPropertyDescriptor(p,tag);
       if(!d||d.value!=='Temporal.Instant'||d.writable||d.enumerable||!d.configurable)return false;
       d=Object.getOwnPropertyDescriptor(p,'constructor');
       if(!d||d.value!==Temporal.Instant||!d.writable||d.enumerable||!d.configurable)return false;
       const orig=Temporal.Instant.compare;
       d=Object.getOwnPropertyDescriptor(Temporal.Instant,'compare');
       if(!d||!d.writable||d.enumerable||!d.configurable)return false;
       Temporal.Instant['compare']=42;
       if(Temporal.Instant.compare!==42)return false;
       Temporal.Instant.compare=orig;
       if(Temporal.Instant.compare!==orig)return false;
       if(!Temporal.Instant.hasOwnProperty('compare'))return false;
       if(!delete Temporal.Instant['compare'])return false;
       if(Temporal.Instant.hasOwnProperty('compare'))return false;
       Object.defineProperty(Temporal.Instant,'compare',d);
       if(Temporal.Instant.compare!==orig)return false;
       let enumeration=0;
       for(let name in Temporal.Instant)if(name==='compare')enumeration++;
       return enumeration===0;
    "#;
    assert_eq!(run_source(script).unwrap(),Value::Bool(true));
}
