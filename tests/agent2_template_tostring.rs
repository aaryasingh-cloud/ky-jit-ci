use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn template_substitution_uses_abstract_tostring_not_string_constructor() {
    let src = r#"
        let s = '', seen = [];
        const obj = { [Symbol.toPrimitive](hint){ seen.push(hint); return 17; } };
        s = `x${obj}y`;
        let threw = false;
        try { const invalid = `${Symbol('x')}`; } catch (e) { threw = e instanceof TypeError; }
        return s === 'x17y' && seen.join() === 'string' && threw
            && typeof String(Symbol('x')) === 'string';
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true));
}
