use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn instant_bound_new_target_observable_prototype_getter() {
    let source = r#"
        const marker = { reason: 'same exception object' };
        let calls = 0;
        function F() {}
        const nt = Object.defineProperty(F.bind(null),'prototype',{
          get() { ++calls; throw marker; }
        });
        let same = false;
        try { Reflect.construct(Temporal.Instant,[0n],nt); }
        catch(e) { same=e===marker; }
        return same && calls===1;
    "#;
    assert_eq!(run_source(source).unwrap(),Value::Bool(true));
}

#[test]
fn instant_foreign_new_target_prototype_applies_without_subclassing() {
    let source = r#"
        function Other() {}
        let calls=0;
        const nt=Object.defineProperty(Other.bind(null),'prototype',{
          get(){++calls; return Other.prototype;}
        });
        const x=Reflect.construct(Temporal.Instant,[10n],nt);
        return calls===1 && x.epochNanoseconds===10n &&
          Object.getPrototypeOf(x)===Other.prototype;
    "#;
    assert_eq!(run_source(source).unwrap(),Value::Bool(true));
}
