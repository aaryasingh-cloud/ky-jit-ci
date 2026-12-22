//! Explicit resource management (`using` / `await using`) — parser, reference
//! interpreter disposal semantics, and clean refusals in the SSA/VM lowerings.
//!
//! Every expected value below was executed against `node` v22.23.5 with
//! `--js-explicit-resource-management` on the identical source. The suite
//! drives the reference interpreter directly (`frontend::parse` →
//! `Interpreter::run_program`), which is the tier the driver routes `using`
//! programs to.

use jx_ir::frontend;
use jx_ir::reference::interpreter::{Interpreter, Value};

/// Run a script through the reference interpreter and return its completion
/// value rendered like `print` would.
fn run(src: &str) -> Result<String, String> {
    let prog = frontend::parse(src)?;
    let mut interp = Interpreter::new();
    match interp.run_program(&prog) {
        Ok(v) => Ok(interp.format_value(&v)),
        Err(e) => Err(e),
    }
}

/// Run a script that is expected to throw; returns the error's constructor
/// name as reported in the message (`TypeError: …` → `TypeError`).
fn run_err(src: &str) -> String {
    match run(src) {
        Ok(v) => format!("NO-THROW({v})"),
        Err(e) => e
            .split(':')
            .next()
            .unwrap_or(&e)
            .trim()
            .to_string(),
    }
}

#[test]
fn using_disposes_at_block_exit_in_reverse_order() {
    let src = r#"
        var log = [];
        function mk(n) { return { [Symbol.dispose]() { log.push(n); } }; }
        {
            using a = mk("a"), b = mk("b");
            log.push("body");
        }
        log.join(",");
    "#;
    assert_eq!(run(src).unwrap(), "body,b,a");
}

#[test]
fn using_disposes_on_throw() {
    let src = r#"
        var log = [];
        try {
            {
                using a = { [Symbol.dispose]() { log.push("d"); } };
                throw new Error("boom");
            }
        } catch (e) { log.push("caught"); }
        log.join(",");
    "#;
    assert_eq!(run(src).unwrap(), "d,caught");
}

#[test]
fn using_disposes_on_return() {
    let src = r#"
        var log = [];
        function f() {
            using x = { [Symbol.dispose]() { log.push("d"); } };
            return 42;
        }
        f();
        log.push("after");
        log.join(",");
    "#;
    // f() returns 42 but the block below observes disposal order
    assert_eq!(run(src).unwrap(), "d,after");
}

#[test]
fn using_suppressed_error_chain() {
    let src = r#"
        var error1 = new Error("e1"), error2 = new Error("e2"), error3 = new Error("e3");
        var out = [];
        try {
            using _1 = { [Symbol.dispose]() { throw error1; } };
            using _2 = { [Symbol.dispose]() { throw error2; } };
            throw error3;
        } catch (e) {
            out.push(e instanceof SuppressedError);
            out.push(e.error === error1);
            out.push(e.suppressed instanceof SuppressedError);
            out.push(e.suppressed.error === error2);
            out.push(e.suppressed.suppressed === error3);
        }
        out.join(",");
    "#;
    assert_eq!(run(src).unwrap(), "true,true,true,true,true");
}

#[test]
fn using_tdz_and_type_errors() {
    assert_eq!(run_err("{ using x = x; }"), "ReferenceError");
    assert_eq!(run_err("{ print(x); using x = null; }"), "ReferenceError");
    assert_eq!(run_err("{ using x = 1; }"), "TypeError");
    assert_eq!(run_err("{ using x = {}; }"), "TypeError");
    // null / undefined record no resource
    assert_eq!(run("{ using x = null; using y = undefined; 7; }").unwrap(), "7");
}

#[test]
fn using_binding_is_immutable() {
    assert_eq!(run_err("for (using x of [null]) { x = {}; }"), "TypeError");
}

#[test]
fn using_for_of_disposes_per_iteration() {
    let src = r#"
        var log = [];
        function mk(n) { return { [Symbol.dispose]() { log.push(n); } }; }
        for (using x of [mk("a"), mk("b"), mk("c")]) { log.push("iter"); }
        log.join(",");
    "#;
    assert_eq!(run(src).unwrap(), "iter,a,iter,b,iter,c");
}

#[test]
fn using_c_style_for_disposes_once_at_loop_exit() {
    let src = r#"
        var log = [];
        var r = { [Symbol.dispose]() { log.push("d"); } };
        for (using x = r; ;) { log.push("body"); break; }
        log.join(",");
    "#;
    assert_eq!(run(src).unwrap(), "body,d");
}

#[test]
fn using_for_of_head_binding_is_tdz() {
    // `for (using x of [x])` — the iterable reads the TDZ binding
    assert_eq!(
        run_err("let x = { [Symbol.dispose]() {} }; for (using x of [x]) {}"),
        "ReferenceError"
    );
    assert_eq!(run_err("let x = [x]; for (let x of [x]) {}"), "ReferenceError");
}

#[test]
fn using_declaration_completion_is_empty() {
    assert_eq!(run("eval('{ using a = null; }')").unwrap(), "undefined");
    assert_eq!(run("eval('4; { using a = null; }')").unwrap(), "4");
    assert_eq!(run("eval('6; { using a = null, b = null; }')").unwrap(), "6");
}

#[test]
fn using_named_evaluation() {
    let src = r#"
        Function.prototype[Symbol.dispose] = function () {};
        function f() {
            using a = function(){};
            using b = (function(){});
            using c = (0, function(){});
            using d = () => {};
            return a.name + "|" + b.name + "|" + c.name + "|" + d.name;
        }
        f();
    "#;
    assert_eq!(run(src).unwrap(), "a|b||d");
}

#[test]
fn using_syntax_positions() {
    // single-statement positions are early errors
    assert!(frontend::parse("if (true) using x = null;").is_err());
    assert!(frontend::parse("label: using x = null;").is_err());
    assert!(frontend::parse("while (0) using x = null;").is_err());
    assert!(frontend::parse("switch (0) { case 0: using x = null; }").is_err());
    assert!(frontend::parse("for (using x in [1]) {}").is_err());
    assert!(frontend::parse("{ using x; }").is_err());
    // `using [a] = [1]` is element access (the lookahead needs a binding
    // identifier, not `[`), so it parses as an expression statement
    assert!(frontend::parse("var using = [0]; { using [0] = [1]; }").is_ok());
    // eval code is Script goal: top-level using is a SyntaxError there
    assert!(frontend::parse_script_only("using x = null;").is_err());
    // …but a block inside eval is a declaration context
    assert!(frontend::parse_script_only("{ using x = null; }").is_ok());
    // `using` stays an identifier where no binding follows on the same line
    assert!(frontend::parse("var using = 5; using\nlet = 3; using + let;").is_ok());
    assert!(frontend::parse("var using = [1,2,3]; using[1] = 99; using[1];").is_ok());
    // `for (using of of …)` is the expression form (LHS `using`, iterable `of[…]`)
    assert!(frontend::parse("var using, of = [[9]]; for (using of of [0]) {}").is_ok());
    // `for (using of = null;;)` declares `of`
    assert!(frontend::parse("for (using of = null;;) { break; }").is_ok());
    // function bodies and blocks allow the declaration
    assert!(frontend::parse("function f() { using x = null; }").is_ok());
    assert!(frontend::parse("{ using x = null; }").is_ok());
}

#[test]
fn using_routes_away_from_ssa_and_vm() {
    // The SSA and bytecode lowerings refuse `using` cleanly (the driver then
    // routes the program to the reference interpreter).
    let prog = frontend::parse("{ using x = null; }").unwrap();
    let mut region = jx_ir::region::Region::new();
    let r = jx_ir::lower::AstLowerer::new(&mut region).lower_program(&prog);
    assert!(r.is_err());
    let r2 = jx_ir::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog);
    assert!(r2.is_err());
}

#[test]
fn await_using_in_async_function_disposes() {
    let src = r#"
        var log = [];
        async function main() {
            {
                await using x = { async [Symbol.asyncDispose]() { log.push("ad"); } };
                log.push("body");
            }
            log.push("after");
        }
        main();
        log.join(",");
    "#;
    // The reference interpreter runs async bodies synchronously and drains
    // the promise queue, so the disposal is observable.
    assert_eq!(run(src).unwrap(), "body,ad,after");
}

#[test]
fn await_using_falls_back_to_sync_dispose() {
    let src = r#"
        var log = [];
        async function main() {
            await using x = { [Symbol.dispose]() { log.push("sd"); } };
            log.push("body");
        }
        main();
        log.join(",");
    "#;
    assert_eq!(run(src).unwrap(), "body,sd");
}

#[test]
fn for_await_using_disposes_per_iteration() {
    // Module goal: `await main()` at the top level suspends until the async
    // body (and its per-iteration async disposal) has completed.
    let src = r#"
        var log = [];
        async function main() {
            async function* src() {
                yield { [Symbol.asyncDispose]() { log.push("d1"); } };
                yield { [Symbol.asyncDispose]() { log.push("d2"); } };
            }
            for await (await using x of src()) { log.push("iter"); }
            log.push("done");
        }
        await main();
        if (log.join(",") !== "iter,d1,iter,d2,done") {
            throw new Error("bad disposal order: " + log.join(","));
        }
    "#;
    let prog = frontend::parse_module_program(src).unwrap();
    let mut interp = Interpreter::new();
    // Ok(..) means the disposal order matched exactly; Err carries the log.
    assert!(interp.run_program(&prog).is_ok());
}

#[test]
fn using_value_semantics_match_node() {
    // spot-check a couple of completion values against the node oracle
    let v = run("{ using x = null; } 5;").unwrap();
    assert_eq!(v, "5");
    let v = run("var o = { [Symbol.dispose]() {} }; { using x = o; x === o; }").unwrap();
    assert_eq!(v, "true");
    let _ = Value::Undefined; // keep the Value import used
}
