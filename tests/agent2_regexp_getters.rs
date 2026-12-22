use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn shared_regexp_getter_family(){
    let s=r#"
      var r=new RegExp("/\n","yigd");
      if(r.source!=="\\/\\n"||r.flags!=="dgiy"||!r.global||!r.ignoreCase||!r.sticky||!r.hasIndices)return false;
      if(r.multiline||r.dotAll||r.unicode||r.unicodeSets)return false;
      if(Object.prototype.hasOwnProperty.call(r,"source")||Object.prototype.hasOwnProperty.call(r,"flags"))return false;
      if(RegExp.prototype.source!=="(?:)"||RegExp.prototype.flags!=="")return false;
      var ds=Object.getOwnPropertyDescriptor(RegExp.prototype,"source");
      if(typeof ds.get!=="function"||ds.set!==undefined||ds.enumerable||!ds.configurable)return false;
      var fg=Object.getOwnPropertyDescriptor(RegExp.prototype,"flags").get,log=[];
      var bag={get hasIndices(){log.push("d");return 1;},get global(){log.push("g");return true;},
        get ignoreCase(){log.push("i");return 0;},get multiline(){log.push("m");return "x";},
        get dotAll(){log.push("s");return "";},get unicode(){log.push("u");return {};},
        get sticky(){log.push("y");return true;},get unicodeSets(){log.push("v");return true;}};
      if(fg.call(bag)!=="dgmuvy"||log.join("")!=="dgimsuyv")return false;
      var caught=false;try{ds.get.call({});}catch(e){caught=e instanceof TypeError;}
      return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
