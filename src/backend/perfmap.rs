//! Linux perf-map emission (Readme Part 16, Debuggability).
//!
//! `perf record`/`perf report` resolve instruction addresses to symbols by
//! reading `/tmp/perf-<pid>.map`, one `<start_hex> <size_hex> <name>` line per
//! symbol. JX-IR generates code into anonymous executable mappings with no ELF
//! symbol table, so without this file every sample lands on a raw address and
//! the generated code is a black box to the profiler. Emitting the map makes
//! each compiled function profileable by name.
//!
//! The Readme asks the map to carry `(addr_range, tier, fn_id, inline_stack_id,
//! src_loc)`. The Linux format has only three fields, so the range is the two
//! hex fields and the rest rides in the symbol name; `inline_stack_id` and
//! `src_loc` are not tracked by `CompiledCode` in this build and are omitted
//! rather than fabricated.

use std::io::Write;
use std::path::PathBuf;

/// One symbol: a code range and the name `perf` shows for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    /// Base address of the code (`CompiledCode::code_ptr`).
    pub start: usize,
    /// Length of the code in bytes (`CompiledCode::code_size`).
    pub size: usize,
    /// The name `perf` displays; carries tier and fn_id per the Readme.
    pub name: String,
}

/// The conventional perf-map path for this process: `/tmp/perf-<pid>.map`.
///
/// `perf` looks for exactly this path, so writing here is what makes the map
/// effective with no extra configuration.
pub fn perf_map_path() -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("perf-{}.map", std::process::id()));
    p
}

/// Render the perf-map text: one line per symbol, in the order given.
///
/// Deterministic for a given symbol list. A zero-size symbol is skipped — perf
/// ignores an empty range and it carries no samples — so a function whose body
/// failed to compile never appears as a bogus symbol at address 0.
pub fn render(symbols: &[Symbol]) -> String {
    let mut out = String::new();
    for s in symbols {
        if s.size == 0 {
            continue;
        }
        out.push_str(&format!("{:x} {:x} {}\n", s.start, s.size, s.name));
    }
    out
}

/// Write the perf-map text for `symbols` to `path`. Returns the path written.
pub fn write_to(symbols: &[Symbol], path: &std::path::Path) -> std::io::Result<PathBuf> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(render(symbols).as_bytes())?;
    f.flush()?;
    Ok(path.to_path_buf())
}

/// Write the perf-map to the conventional `/tmp/perf-<pid>.map` path.
pub fn write(symbols: &[Symbol]) -> std::io::Result<PathBuf> {
    write_to(symbols, &perf_map_path())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sym(start: usize, size: usize, name: &str) -> Symbol {
        Symbol { start, size, name: name.to_string() }
    }

    #[test]
    fn render_formats_one_line_per_symbol() {
        let text = render(&[sym(0x1000, 0x40, "main [tier=T2 fid=1]"), sym(0x2000, 0x18, "fib [tier=T2 fid=2]")]);
        assert_eq!(
            text,
            "1000 40 main [tier=T2 fid=1]\n2000 18 fib [tier=T2 fid=2]\n"
        );
    }

    #[test]
    fn render_skips_a_zero_size_symbol() {
        // A body that failed to compile has no code; it must not appear.
        let text = render(&[sym(0, 0, "empty"), sym(0x1000, 0x8, "real")]);
        assert_eq!(text, "1000 8 real\n");
    }

    #[test]
    fn render_of_nothing_is_empty() {
        assert_eq!(render(&[]), "");
    }

    #[test]
    fn perf_map_path_names_the_pid() {
        let p = perf_map_path();
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with("perf-"), "got {}", name);
        assert!(name.ends_with(".map"), "got {}", name);
        assert!(name.contains(&std::process::id().to_string()), "got {}", name);
    }

    #[test]
    fn write_creates_a_readable_file() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("jx_perfmap_test_{}.map", std::process::id()));
        let symbols = [sym(0x4000, 0x20, "f [tier=T1 fid=3]")];
        let written = write_to(&symbols, &path).expect("write");
        assert_eq!(written, path);
        let back = std::fs::read_to_string(&path).expect("read");
        assert_eq!(back, "4000 20 f [tier=T1 fid=3]\n");
        let _ = std::fs::remove_file(&path);
    }
}
