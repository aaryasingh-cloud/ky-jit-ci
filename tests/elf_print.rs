// Standalone printing tests -- the `-o` path's f64 / object / array / function
// output, checked against the in-memory path (`jx file.js`).
//
// For every case the runtime covers, `jx prog.js -o bin && ./bin` must print
// byte-for-byte what `jx prog.js` prints and exit with the same code. The cases
// the freestanding runtime deliberately does NOT reproduce (node's array column
// grouping and multi-line wrapping) clean-trap: those assert the trap message
// and exit code instead of equality.
//
// The suite is fast: each program is tiny and the runtime object is compiled
// once per test process (cached in `backend::elf`).

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

fn jx() -> &'static str {
    env!("CARGO_BIN_EXE_jx")
}

struct Run {
    stdout: String,
    stderr: String,
    code: i32,
}

fn run(cmd: &str, args: &[&str]) -> Run {
    let out = Command::new(cmd)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn `{}`: {}", cmd, e));
    Run {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        code: out.status.code().unwrap_or(-1),
    }
}

/// A unique scratch path (the machine is shared; cargo test runs these on
/// parallel threads, so no two emits may collide).
static SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch(tag: &str, ext: &str) -> String {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jx_elf_print_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{}_{}.{}", tag, n, ext))
        .to_string_lossy()
        .into_owned()
}

/// Write `src` to a scratch .js, returning its path.
fn write_src(src: &str, tag: &str) -> String {
    let p = scratch(tag, "js");
    std::fs::write(&p, src).unwrap();
    p
}

/// Emit `src_path` to a standalone binary and run it.
fn emit_and_run(src_path: &str, tag: &str) -> Run {
    let out = scratch(tag, "bin");
    let emit = run(jx(), &[src_path, "-o", &out]);
    assert_eq!(emit.code, 0, "emit failed for {}: {}", tag, emit.stderr);
    let r = run(&out, &[]);
    let _ = std::fs::remove_file(&out);
    r
}

/// The standalone binary must print exactly what the in-memory run prints, with
/// the same exit code.
fn assert_matches(name: &str, src: &str) {
    let path = write_src(src, name);
    let inmem = run(jx(), &[&path]);
    assert_eq!(inmem.code, 0, "{}: in-memory run failed: {}", name, inmem.stderr);
    let standalone = emit_and_run(&path, name);
    let _ = std::fs::remove_file(&path);
    assert_eq!(
        standalone.stdout, inmem.stdout,
        "{}: stdout mismatch: standalone {:?} vs in-memory {:?}",
        name, standalone.stdout, inmem.stdout
    );
    assert_eq!(
        standalone.code, inmem.code,
        "{}: exit-code mismatch: standalone {} vs in-memory {}",
        name, standalone.code, inmem.code
    );
}

/// The standalone binary must clean-trap (exit 1) with `needle` on stderr, while
/// the in-memory path succeeds (documenting the deliberate gap).
fn assert_clean_trap(name: &str, src: &str, needle: &str) {
    let path = write_src(src, name);
    let inmem = run(jx(), &[&path]);
    assert_eq!(inmem.code, 0, "{}: in-memory run should succeed: {}", name, inmem.stderr);
    let standalone = emit_and_run(&path, name);
    let _ = std::fs::remove_file(&path);
    assert_eq!(standalone.code, 1, "{}: standalone should exit 1, got {}", name, standalone.code);
    assert!(
        standalone.stderr.contains(needle),
        "{}: standalone stderr {:?} missing {:?}",
        name, standalone.stderr, needle
    );
    assert!(
        standalone.stdout.is_empty(),
        "{}: standalone printed to stdout before trapping: {:?}",
        name, standalone.stdout
    );
}

/// Locate `node` (or `nodejs`) on PATH, as the differential suites do. `None`
/// when neither is installed, so the node leg of a comparison can be skipped.
fn find_node() -> Option<String> {
    for c in ["node", "nodejs"] {
        if let Ok(out) = Command::new(c).arg("--version").output() {
            if out.status.success() {
                return Some(c.to_string());
            }
        }
    }
    None
}

/// Run `src` under node with `var print=console.log;` prepended (node has no
/// `print`). Returns `None` when node is unavailable.
fn node_stdout(src: &str) -> Option<String> {
    let node = find_node()?;
    let path = write_src(&format!("var print=console.log;\n{}", src), "node");
    let r = run(&node, &[&path]);
    let _ = std::fs::remove_file(&path);
    Some(r.stdout)
}

/// The full chain the task asks for: `jx prog.js -o bin && ./bin` prints
/// byte-for-byte what `jx prog.js` prints (same exit code), and -- when node is
/// installed -- byte-for-byte what node prints too. The in-memory path is the
/// differential oracle already verified against node, so this pins
/// `standalone == in-memory == node`.
fn assert_matches_node(name: &str, src: &str) {
    let path = write_src(src, name);
    let inmem = run(jx(), &[&path]);
    assert_eq!(inmem.code, 0, "{}: in-memory run failed: {}", name, inmem.stderr);
    let standalone = emit_and_run(&path, name);
    let _ = std::fs::remove_file(&path);
    assert_eq!(
        standalone.stdout, inmem.stdout,
        "{}: stdout mismatch: standalone {:?} vs in-memory {:?}",
        name, standalone.stdout, inmem.stdout
    );
    assert_eq!(
        standalone.code, inmem.code,
        "{}: exit-code mismatch: standalone {} vs in-memory {}",
        name, standalone.code, inmem.code
    );
    if let Some(node_out) = node_stdout(src) {
        assert_eq!(
            standalone.stdout, node_out,
            "{}: standalone {:?} != node {:?}",
            name, standalone.stdout, node_out
        );
    }
}

/// Build `print([e0,e1,...]);` from element source fragments.
fn arr_src(elems: &[String]) -> String {
    format!("print([{}]);", elems.join(","))
}

/// `[0, 1, ..., n-1]` as element fragments (a numeric array: right-aligned grid).
fn int_elems(n: usize) -> Vec<String> {
    (0..n).map(|i| i.to_string()).collect()
}

/// `[0.5, 1.5, ..., (n-1).5]` as element fragments (a numeric float array).
fn float_elems(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("{}.5", i)).collect()
}

// ------------------------------- f64 rules ----------------------------------

#[test]
fn f64_integers_as_doubles() {
    assert_matches("f64_int_zero", "print(0.0);");
    assert_matches("f64_int_one", "print(1.0);");
    assert_matches("f64_int_hundred", "print(100.0);");
    assert_matches("f64_int_neg", "print(-42.0);");
    assert_matches("f64_int_big", "print(1e20);"); // 100000000000000000000
}

#[test]
fn f64_fractions() {
    assert_matches("f64_half", "print(1.5);");
    assert_matches("f64_tenth", "print(0.1);");
    assert_matches("f64_sum", "print(0.1 + 0.2);"); // 0.30000000000000004
    assert_matches("f64_small", "print(0.001);");
    assert_matches("f64_pi", "print(3.141592653589793);");
}

#[test]
fn f64_exponent_forms() {
    assert_matches("f64_1e21", "print(1e21);"); // 1e+21
    assert_matches("f64_1e20", "print(1e20);"); // decimal, n<=21
    assert_matches("f64_1em6", "print(1e-6);"); // 0.000001
    assert_matches("f64_1em7", "print(1e-7);"); // 1e-7
    assert_matches("f64_1em20", "print(1e-20);");
}

#[test]
fn f64_special_values() {
    assert_matches("f64_neg_zero", "print(0.0 * -1.0);"); // -0
    assert_matches("f64_neg_zero_lit", "print(-0.0);"); // -0
    assert_matches("f64_inf", "print(1.0 / 0.0);"); // Infinity
    assert_matches("f64_neg_inf", "print(-1.0 / 0.0);"); // -Infinity
    assert_matches("f64_nan", "print(0.0 / 0.0);"); // NaN
    assert_matches("f64_overflow", "print(1e308 * 10.0);"); // Infinity
}

#[test]
fn f64_huge_and_tiny() {
    assert_matches("f64_max", "print(1.7976931348623157e308);");
    assert_matches("f64_min_subnormal", "print(5e-324);");
    assert_matches("f64_neg_subnormal", "print(-5e-324);");
}

// --------------------------- objects / arrays --------------------------------

#[test]
fn obj_flat_and_empty() {
    assert_matches("obj_one", "print({a:1});");
    assert_matches("obj_two", "print({a:1,b:2});");
    assert_matches("obj_empty", "print({});");
}

#[test]
fn arr_scalars_and_empty() {
    assert_matches("arr_two", "print([1,2]);");
    assert_matches("arr_empty", "print([]);");
    assert_matches("arr_floats", "print([1.5, 2.5, 0.1]);");
    assert_matches("arr_mixed", "print([1, 2.5, true, null, undefined]);");
}

#[test]
fn obj_mixed_field_kinds() {
    assert_matches("obj_mixed", "print({n:42, f:3.5, s:\"x\", b:false, u:undefined});");
    assert_matches("obj_string_quote", "print({a:\"it's\"});"); // switches to double quotes
}

#[test]
fn obj_and_arr_nesting_depth_cap() {
    assert_matches("obj_nested", "print({a:{b:1}});");
    assert_matches("obj_depth_cap", "print({a:{b:{c:{d:1}}}});"); // [Object] at depth 3
    assert_matches("arr_nested_cap", "print([[1,[2,[3]]]]);"); // [Array] at depth 3
    assert_matches("arr_of_objs", "print([{x:1},{y:2}]);");
}

#[test]
fn obj_integer_key_ordering() {
    assert_matches("obj_int_keys", "print({2:\"b\", 1:\"a\", x:\"c\"});"); // '1','2' before x
}

// ------------------------------- functions -----------------------------------

#[test]
fn func_printing() {
    assert_matches("func_decl", "function f(){} print(f);");
    assert_matches("func_anon_expr", "let g = function(){}; print(g);"); // inferred name g
    assert_matches("func_in_obj", "print({m: function(){}});"); // [Function: m]
}

// --------------------- arrays with more than 6 elements ---------------------
//
// node column-groups a >6-entry array of short, uniform values into a grid
// (`groupArrayElements`), right-aligning an all-numeric array and left-aligning
// everything else. The standalone runtime reproduces that grid byte-for-byte,
// so every case below must agree across `standalone == in-memory == node`.

#[test]
fn arr_over_six_ints() {
    // A numeric array: the grid right-aligns. Column counts grow with length
    // (node picks 4/4/5/10/12 for 7/8/12/40/100 single-digit-ish entries).
    for (n, tag) in [(7, "i7"), (8, "i8"), (12, "i12"), (40, "i40"), (100, "i100")] {
        assert_matches_node(&format!("arr_ints_{}", tag), &arr_src(&int_elems(n)));
    }
}

#[test]
fn arr_over_six_floats() {
    // A numeric float array: same right-aligned grid, f64 rendering per entry.
    for (n, tag) in [(7, "f7"), (12, "f12"), (40, "f40"), (100, "f100")] {
        assert_matches_node(&format!("arr_floats_{}", tag), &arr_src(&float_elems(n)));
    }
}

#[test]
fn arr_over_six_negative_numbers() {
    // Right-alignment has to carry the sign: `-100` and `1000` widen a column.
    let elems: Vec<String> =
        vec!["-100", "-5", "0", "3", "50", "-7", "1000", "2", "-42", "7", "8", "9"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    assert_matches_node("arr_neg12", &arr_src(&elems));
}

#[test]
fn arr_over_six_strings() {
    // A non-numeric array: the grid left-aligns, padding after each entry.
    let words = ["a", "bb", "ccc", "dddd", "ee", "f", "ggg", "hhhh", "i", "jj", "kkkkk", "ll"];
    let elems: Vec<String> = words.iter().map(|w| format!("\"{}\"", w)).collect();
    assert_matches_node("arr_strings_12", &arr_src(&elems));
}

#[test]
fn arr_over_six_mixed() {
    // 8 mixed entries still fit one line (node keeps them inline).
    assert_matches_node("arr_mixed8", "print([1, 2.5, \"x\", true, null, undefined, 3, 4]);");
    // 12 mixed entries are too wide for one line and do not column-group
    // cleanly, so node drops to one entry per line.
    let elems: Vec<String> = vec![
        "1", "2.5", "\"x\"", "true", "null", "undefined", "3", "4.5", "\"yy\"", "false", "5", "6",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert_matches_node("arr_mixed12", &arr_src(&elems));
}

#[test]
fn arr_over_six_nested() {
    // Nested arrays as entries: each renders inline, the outer grid left-aligns.
    let elems: Vec<String> = (0..8).map(|i| format!("[{},{}]", 2 * i, 2 * i + 1)).collect();
    assert_matches_node("arr_nested8", &arr_src(&elems));
    // Variable-length inner arrays widen individual columns.
    let varied: Vec<String> = vec!["[1]", "[2,3]", "[4,5,6]", "[7]", "[8,9]", "[10]", "[11,12]", "[13]"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_matches_node("arr_nested_var8", &arr_src(&varied));
}

#[test]
fn arr_over_six_long_strings_one_per_line() {
    // Long, uneven strings: node's grid does not apply, so one entry per line.
    let words = ["aaaaaaaaaa", "bbbbbbbbbb", "cccccccccc", "dddddddddd", "eeeeeeeeee", "ffffffffff", "gggggggggg"];
    let elems: Vec<String> = words.iter().map(|w| format!("\"{}\"", w)).collect();
    assert_matches_node("arr_long7", &arr_src(&elems));
}

// The two cases that used to clean-trap are now byte-exact.

#[test]
fn arr_seven_elements_now_exact() {
    // Was `trap_array_over_six_elements` (needle "more than 6 elements").
    assert_matches_node("arr7", "print([1,2,3,4,5,6,7]);");
}

#[test]
fn wide_object_wraps_now_exact() {
    // Was `trap_wide_object_wraps` (needle "wrap to multiple lines"): node wraps
    // a wide object to one field per line, and so does the runtime now.
    assert_matches_node(
        "wide_obj",
        "print({aaaaaaaaaa:1, bbbbbbbbbb:2, cccccccccc:3, dddddddddd:4, eeeeeeeeee:5, ffffffffff:6});",
    );
}

#[test]
fn wide_object_nested_wraps_now_exact() {
    // A nested object that wraps indents its fields by the outer depth.
    assert_matches_node(
        "wide_obj_nested",
        "print({a:{aaaaaaaaaa:1, bbbbbbbbbb:2, cccccccccc:3, dddddddddd:4, eeeeeeeeee:5, ffffffffff:6}});",
    );
}

#[test]
fn array_of_wrapping_objects_one_per_line() {
    // Each entry is itself a multi-line object, so the outer array cannot be a
    // single line and does not column-group: node prints one object per line.
    let wide = "{aaaaaaaaaa:1, bbbbbbbbbb:2, cccccccccc:3, dddddddddd:4, eeeeeeeeee:5, ffffffffff:6}";
    let elems: Vec<String> = (0..7).map(|_| wide.to_string()).collect();
    assert_matches_node("arr7_wide_objs", &arr_src(&elems));
}

// ------------------------- clean-trap (still not reproduced) -----------------

#[test]
fn trap_array_over_max_entries() {
    // The per-container scratch is bounded by OBJ_MAX_ENTRIES (256). The
    // in-memory path has no such bound (it uses a Vec), so a 300-element array
    // prints in memory but clean-traps standalone -- a documented size gap,
    // never a silently-wrong rendering.
    let elems = int_elems(300);
    assert_clean_trap("trap_arr300", &arr_src(&elems), "too many array elements");
}
