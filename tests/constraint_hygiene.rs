//! Constraint hygiene integration test — automated enforcement of the
//! AGENTS.md §5 hard constraints that are enforceable by lint:
//!
//!   1. No stray `println!` / `eprintln!` in `src/` outside `#[cfg(test)]`,
//!      except in the excluded frozen/CLI paths, and except when the print
//!      sits within 10 lines after a gate line containing an env-var check
//!      (`env::var`) or `debug_assertions` / `cfg!(debug_assertions)`.
//!      This mirrors the project's own in-src hygiene test
//!      (`src/tiers/t1_speculative.rs` `test_no_ungated_eprintln`) exactly:
//!      same excluded paths, same comment-line skip, same 10-line gate
//!      window.
//!   2. The 5 kernel checksum freeze tokens (fib=832040,
//!      mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902) must
//!      still appear in `src/` (they live in `src/validation.rs`).
//!
//! Deliberately NOT scanned: `panic!` / `unreachable!` / `.unwrap()` /
//! `.expect(` — the codebase has ~235 legitimate internal-invariant unwraps
//! (parser etc.); that hard constraint is enforced by the behavioral test
//! suite, not by a lint.
//!
//! Scan algorithm: walk `src/` recursively with `std::fs` starting at
//! `concat!(env!("CARGO_MANIFEST_DIR"), "/src")`. For each `.rs` file, track
//! whether each line sits inside a `#[cfg(test)]` module by brace counting:
//! a line whose trimmed form starts with `#[cfg(test)]` opens a test item;
//! the item line (`mod ... {` / `fn ... {`) opens the brace-counted region;
//! lines inside are test code and are not scanned. Only non-test,
//! non-comment lines are asserted against.
//!
//! This file owns no `src/` code: if the scan finds violations, the test
//! fails listing every offending `file:line` so they can be reported to the
//! owning agent (this test does not fix them).
//!
//! Note: this test file itself contains no `println!`/`eprintln!` macro
//! calls — failures are reported via `assert!` messages only.

use std::fs;
use std::path::{Path, PathBuf};

/// Root of the library sources: `concat!(env!("CARGO_MANIFEST_DIR"), "/src")`.
fn src_root() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/src"))
}

/// Recursively collect every `.rs` file under `dir`, in sorted (deterministic)
/// order. The `bin/` directory is skipped: the CLI driver's stdout/stderr is
/// the binary's interface, not a stray print (same exclusion as the in-src
/// hygiene test).
fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .expect("src/ directory must be readable")
        .map(|e| e.expect("directory entry must be readable").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            if path.file_name().map(|n| n == "bin").unwrap_or(false) {
                continue; // CLI driver — excluded
            }
            collect_rs_files(&path, out);
        } else if path.extension().map(|ext| ext == "rs").unwrap_or(false) {
            out.push(path);
        }
    }
}

/// Frozen / other-agent files that are excluded from the print scan (same
/// allowlist as the in-src hygiene test):
///   - `src/spp_bridge.rs`            — frozen SPP bridge, another agent's domain
///   - `src/backend/x86_64.rs`        — frozen backend, another agent's domain
///   - `src/reference/interpreter.rs` — its `println!` is the `print` builtin
fn is_excluded_file(path: &Path) -> bool {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
    name.as_deref() == Some("spp_bridge.rs")
        || path.ends_with("backend/x86_64.rs")
        || path.ends_with("reference/interpreter.rs")
}

/// Whether `line` is the item line that opens a `#[cfg(test)]` region:
/// a non-comment line containing `{` that declares a `mod` or a `fn`
/// (covers `mod tests {`, `pub(crate) mod fixtures {`, `fn foo() {`).
fn is_test_item_line(line: &str) -> bool {
    let s = line.trim_start();
    if s.starts_with("//") {
        return false;
    }
    line.contains('{') && (line.contains("mod") || s.starts_with("fn "))
}

/// For each line (0-based index) of `lines`, whether it sits inside a
/// `#[cfg(test)]` module. When a line's trimmed form starts with
/// `#[cfg(test)]`, the following item line (`mod ... {` / `fn ... {`) opens
/// the module; braces are counted from that line until the region closes.
/// Lines inside are test code.
fn cfg_test_module_lines(lines: &[&str]) -> Vec<bool> {
    let n = lines.len();
    let mut in_test = vec![false; n];
    let mut i = 0;
    while i < n {
        if lines[i].trim_start().starts_with("#[cfg(test)]") {
            // Find the item line that opens the test region (may be line i
            // itself for a same-line `#[cfg(test)] mod ... {`).
            let mut j = i;
            while j < n && !is_test_item_line(lines[j]) {
                j += 1;
            }
            if j < n {
                // Count braces from the item line until the region closes.
                let mut depth: i64 = 0;
                let mut k = j;
                while k < n {
                    depth += lines[k].matches('{').count() as i64;
                    depth -= lines[k].matches('}').count() as i64;
                    in_test[k] = true;
                    if depth <= 0 {
                        break;
                    }
                    k += 1;
                }
                i = k + 1;
                continue;
            }
        }
        i += 1;
    }
    in_test
}

/// A gate line: an env-var check (`env::var(`, `std::env::var_os(`, ...) or a
/// `debug_assertions` cfg (`#[cfg(debug_assertions)]`, `cfg!(debug_assertions)`).
/// Mirrors the in-src hygiene test's gating rule.
fn is_gate_line(line: &str) -> bool {
    line.contains("env::var") || line.contains("debug_assertions")
}

/// One offending line found outside any `#[cfg(test)]` module.
struct Violation {
    file: String,
    line: usize, // 1-based
    text: String,
}

impl Violation {
    fn render(&self) -> String {
        format!("{}:{}: {}", self.file, self.line, self.text)
    }
}

/// Walk all of `src/` (minus the excluded paths) and return every non-test,
/// non-comment line containing `println!`/`eprintln!` that is NOT gated by an
/// env-var check or `debug_assertions` cfg on the same line or within the 10
/// lines above it (the gate's `if`/`{` lines sit between the check and the
/// print). Violations are returned in deterministic (sorted) order.
fn scan_src_for_ungated_prints() -> Vec<Violation> {
    let mut files = Vec::new();
    collect_rs_files(&src_root(), &mut files);
    let mut violations = Vec::new();
    for path in &files {
        if is_excluded_file(path) {
            continue;
        }
        let text = fs::read_to_string(path).expect("src/ file must be valid UTF-8");
        let lines: Vec<&str> = text.lines().collect();
        let in_test = cfg_test_module_lines(&lines);
        for (idx, line) in lines.iter().enumerate() {
            if in_test[idx] {
                continue; // test code — not scanned
            }
            let t = line.trim_start();
            if t.starts_with("//") {
                continue; // comment or doc-comment
            }
            if !line.contains("println!") && !line.contains("eprintln!") {
                continue;
            }
            // Gated when an env-var check or a debug_assertions cfg sits on
            // this line or within the 10 lines above it.
            let gated = (idx.saturating_sub(10)..=idx).any(|back| is_gate_line(lines[back]));
            if !gated {
                violations.push(Violation {
                    file: path.display().to_string(),
                    line: idx + 1,
                    text: t.trim_end().to_string(),
                });
            }
        }
    }
    violations
}

/// Concatenate the contents of every `.rs` file under `src/`.
fn read_all_src_text() -> String {
    let mut files = Vec::new();
    collect_rs_files(&src_root(), &mut files);
    let mut all = String::new();
    for path in &files {
        all.push_str(&fs::read_to_string(path).expect("src/ file must be valid UTF-8"));
        all.push('\n');
    }
    all
}

#[test]
fn test_no_ungated_println_eprintln_in_src() {
    let violations = scan_src_for_ungated_prints();
    let report = violations
        .iter()
        .map(Violation::render)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        violations.is_empty(),
        "ungated println!/eprintln! in src/ outside #[cfg(test)] and outside the excluded paths (src/bin/, src/spp_bridge.rs, src/backend/x86_64.rs, src/reference/interpreter.rs) (AGENTS.md hard constraint #2) — {} violation(s):\n{}",
        violations.len(),
        report
    );
}

#[test]
fn test_kernel_checksums_unchanged() {
    // AGENTS.md hard constraint #1: the 5 kernel checksums MUST NOT CHANGE.
    // Canonical `name=value` freeze tokens live in src/validation.rs.
    let all = read_all_src_text();
    let freeze_tokens: [&str; 5] = [
        "fib=832040",
        "mandelbrot=97350000",
        "spectral=0",
        "fannkuch=-29539",
        "nbody=-5902",
    ];
    for token in freeze_tokens {
        assert!(
            all.contains(token),
            "kernel checksum freeze token `{}` not found anywhere in src/ — hard constraint #1 violated",
            token
        );
    }
}
