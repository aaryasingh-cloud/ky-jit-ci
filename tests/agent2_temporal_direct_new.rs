use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn direct_member_temporal_constructor_uses_constructible_builtin_marker() {
    let script = r#"
        function check() {
            const a = new Temporal.Instant(123000000000n);
            const b = new Temporal.PlainDate(2024, 1, 5);
            const c = new Temporal.Duration(0, 0, 0, 0, 1);
            const fn = Temporal.Instant;
            const alias = new fn(7n);
            return a.epochNanoseconds === 123000000000n
                && b.year === 2024 && b.day === 5
                && c.hours === 1
                && alias.epochNanoseconds === 7n;
        }
        return check();
    "#;
    assert_eq!(run_source(script).unwrap(), Value::Bool(true));
}
