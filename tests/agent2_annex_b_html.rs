use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn all_legacy_html_methods_and_order(){
    let s=r#"
        if("x".anchor('a"b')!=='<a name="a&quot;b">x</a>')return false;
        if("x".bold()!=="<b>x</b>"||"x".fixed()!=="<tt>x</tt>"||"x".italics()!=="<i>x</i>")return false;
        if("x".big()!=="<big>x</big>"||"x".blink()!=="<blink>x</blink>"||"x".small()!=="<small>x</small>")return false;
        if("x".strike()!=="<strike>x</strike>"||"x".sub()!=="<sub>x</sub>"||"x".sup()!=="<sup>x</sup>")return false;
        if("x".fontcolor("r")!=='<font color="r">x</font>'||"x".fontsize(2)!=='<font size="2">x</font>')return false;
        var log=[],a={toString(){log.push(1);return "t";}},b={toString(){log.push(2);return "v";}};
        if(String.prototype.link.call(a,b)!=='<a href="v">t</a>'||log.join("")!=="12")return false;
        return "\uD800".bold().charCodeAt(3)===55296;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
