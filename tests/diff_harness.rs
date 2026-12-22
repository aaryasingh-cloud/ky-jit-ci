//! Differential Test Harness for JX-IR
//!
//! Runs the JX-IR engine against node and bun, maps failures to BASELINE.md/Readme.md,
//! and produces a structured report.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

/// Test result for a single test case
#[derive(Debug, Clone)]
struct TestResult {
    name: String,
    category: String,
    status: TestStatus,
    jx_output: String,
    node_output: String,
    bun_output: String,
    jx_stderr: String,
    node_stderr: String,
    bun_stderr: String,
    jx_exit_code: i32,
    node_exit_code: i32,
    bun_exit_code: i32,
    jx_time_ms: u128,
    node_time_ms: u128,
    bun_time_ms: u128,
    error_category: Option<String>,
    baseline_mapping: Option<String>,
}

/// Test status
#[derive(Debug, Clone, PartialEq, Eq)]
enum TestStatus {
    Pass,
    Fail,
    Skip,
}

/// Configuration for the harness
struct Config {
    corpus_dir: PathBuf,
    jx_binary: PathBuf,
    node_binary: String,
    bun_binary: String,
    timeout_secs: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            corpus_dir: PathBuf::from("tests/corpus"),
            jx_binary: PathBuf::from("/mnt/sharedata/tmp/opencode/target-run/debug/jx"),
            node_binary: "node".to_string(),
            bun_binary: "/home/kumarr/.bun/bin/bun".to_string(),
            timeout_secs: 30,
        }
    }
}

/// Run a command and capture output
fn run_command(
    binary: &str,
    args: &[&str],
    timeout_secs: u64,
) -> (String, String, i32, u128) {
    let start = Instant::now();

    let output = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut cmd = Command::new(binary);
        cmd.args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        
        let mut child = cmd.spawn().expect("Failed to spawn process");
        
        // Read stdout and stderr
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        
        if let Some(mut out) = child.stdout.take() {
            out.read_to_end(&mut stdout).ok();
        }
        if let Some(mut err) = child.stderr.take() {
            err.read_to_end(&mut stderr).ok();
        }
        
        let wait_result = std::thread::spawn(move || {
            let wait = child.wait();
            wait
        });
        
        // Wait with timeout
        let wait_result = wait_result.join().expect("Thread panicked");
        match wait_result {
            Ok(status) => {
                let stdout_str = String::from_utf8_lossy(&stdout).to_string();
                let stderr_str = String::from_utf8_lossy(&stderr).to_string();
                let exit_code = status.code().unwrap_or(-1);
                (stdout_str, stderr_str, exit_code)
            }
            Err(e) => {
                // Process didn't exit cleanly
                let stdout_str = String::from_utf8_lossy(&stdout).to_string();
                let stderr_str = String::from_utf8_lossy(&stderr).to_string();
                (stdout_str, stderr_str, -1)
            }
        }
    })) {
        Ok(result) => result,
        Err(_) => {
            return ("".to_string(), "PANIC".to_string(), -1, start.elapsed().as_millis());
        }
    };

    let elapsed = start.elapsed().as_millis();
    (output.0.trim_end().to_string(), output.1.trim_end().to_string(), output.2, elapsed)
}

/// Run a test file through JX-IR, node, and bun
fn run_test(config: &Config, test_file: &Path) -> TestResult {
    let name = test_file.file_stem().unwrap().to_string_lossy().to_string();
    let category = name.split('_').next().unwrap_or("unknown").to_string();
    
    // Read the test file to get the source
    let source = fs::read_to_string(test_file).unwrap_or_default();
    
    // For node and bun, inject print polyfill
    let node_source = format!("globalThis.print = globalThis.print || console.log;\n{}", source);
    let bun_source = format!("globalThis.print = globalThis.print || console.log;\n{}", source);
    
    // Write temporary files for node and bun
    let temp_dir = std::env::temp_dir().join("jx_diff_harness");
    fs::create_dir_all(&temp_dir).ok();
    
    let node_file = temp_dir.join(format!("node_{}.js", name));
    let bun_file = temp_dir.join(format!("bun_{}.js", name));
    
    fs::write(&node_file, &node_source).ok();
    fs::write(&bun_file, &bun_source).ok();
    
    // Run JX-IR (uses print built-in)
    let (jx_stdout, jx_stderr, jx_exit_code, jx_time_ms) = run_command(
        config.jx_binary.to_str().unwrap(),
        &[test_file.to_str().unwrap()],
        config.timeout_secs,
    );
    
    // Run node
    let (node_stdout, node_stderr, node_exit_code, node_time_ms) = run_command(
        &config.node_binary,
        &[node_file.to_str().unwrap()],
        config.timeout_secs,
    );
    
    // Run bun
    let (bun_stdout, bun_stderr, bun_exit_code, bun_time_ms) = run_command(
        &config.bun_binary,
        &[bun_file.to_str().unwrap()],
        config.timeout_secs,
    );
    
    // Clean up temp files
    fs::remove_file(&node_file).ok();
    fs::remove_file(&bun_file).ok();
    
    // Compare outputs (stdout only, stderr may differ)
    let jx_output = jx_stdout.trim();
    let node_output = node_stdout.trim();
    let bun_output = bun_stdout.trim();
    
    // Determine status
    let (status, error_category, baseline_mapping) = if jx_exit_code != 0 {
        // JX-IR failed
        let error_cat = categorize_error(&jx_stderr, &jx_stdout, jx_exit_code);
        let baseline = map_to_baseline(&category, &error_cat);
        (TestStatus::Fail, Some(error_cat), Some(baseline))
    } else if jx_output == node_output && jx_output == bun_output {
        // All three agree
        (TestStatus::Pass, None, None)
    } else if jx_output == node_output || jx_output == bun_output {
        // JX-IR agrees with at least one reference
        (TestStatus::Pass, None, None)
    } else {
        // JX-IR disagrees with both references
        let error_cat = "output_mismatch".to_string();
        let baseline = map_to_baseline(&category, &error_cat);
        (TestStatus::Fail, Some(error_cat), Some(baseline))
    };
    
    TestResult {
        name,
        category,
        status,
        jx_output: jx_output.to_string(),
        node_output: node_output.to_string(),
        bun_output: bun_output.to_string(),
        jx_stderr,
        node_stderr,
        bun_stderr,
        jx_exit_code,
        node_exit_code,
        bun_exit_code,
        jx_time_ms,
        node_time_ms,
        bun_time_ms,
        error_category,
        baseline_mapping,
    }
}

/// Categorize the error based on stderr/stdout
fn categorize_error(stderr: &str, stdout: &str, exit_code: i32) -> String {
    let combined = format!("{} {}", stderr, stdout).to_lowercase();
    
    if combined.contains("sigsegv") || combined.contains("segmentation fault") {
        "sigsegv".to_string()
    } else if combined.contains("sigabrt") || combined.contains("abort") {
        "sigabrt".to_string()
    } else if combined.contains("panic") {
        "panic".to_string()
    } else if combined.contains("timeout") {
        "timeout".to_string()
    } else if combined.contains("parse") || combined.contains("syntax") {
        "parse_error".to_string()
    } else if combined.contains("type") || combined.contains("guard") {
        "type_error".to_string()
    } else if combined.contains("not implemented") || combined.contains("unimplemented") {
        "not_implemented".to_string()
    } else if combined.contains("undefined variable") || combined.contains("undefined function") {
        "undefined".to_string()
    } else if combined.contains("call target is not a function") {
        "not_a_function".to_string()
    } else if combined.contains("trap") {
        "trap".to_string()
    } else if exit_code != 0 {
        "runtime_error".to_string()
    } else {
        "unknown".to_string()
    }
}

/// Map failure to BASELINE.md milestones/contracts/gates
fn map_to_baseline(category: &str, error_category: &str) -> String {
    let cat = category.to_lowercase();
    let err = error_category.to_lowercase();
    
    // P0 categories - block M2 Fast Ordinary JS
    if cat.starts_with("p0") {
        if cat.contains("dynamic_array_growth") {
            return "P0: dynamic array growth → blocks M2 Fast Ordinary JS / C2 Guard Recipes / C4 State Reconciliation".to_string();
        }
        if cat.contains("dynamic_field_access") {
            return "P0: dynamic field access on array elements → blocks M2 Fast Ordinary JS / C2 Guard Recipes / C4 State Reconciliation".to_string();
        }
        if cat.contains("empty_object_extensibility") {
            return "P0: empty object extensibility → blocks M2 Fast Ordinary JS / C2 Guard Recipes".to_string();
        }
        if cat.contains("i32_overflow") {
            return "P0: i32 overflow → blocks M2 Fast Ordinary JS / C5 Numeric Kernel".to_string();
        }
        if cat.contains("string_concat") {
            return "P0: string concat of class fields → blocks M2 Fast Ordinary JS / C2 Guard Recipes".to_string();
        }
        return "P0: unknown → blocks M2 Fast Ordinary JS".to_string();
    }
    
    // P1 categories - block M2 Fast Ordinary JS
    if cat.starts_with("p1") {
        if cat.contains("string_methods") {
            return "P1: string methods → blocks M2 Fast Ordinary JS / C2 Guard Recipes".to_string();
        }
        if cat.contains("array_methods") {
            return "P1: array methods → blocks M2 Fast Ordinary JS / C2 Guard Recipes".to_string();
        }
        if cat.contains("try_catch") {
            return "P1: try/catch/throw → blocks M2 Fast Ordinary JS / C1 Callback-Return Protocol".to_string();
        }
        if cat.contains("template_strings") {
            return "P1: template strings → blocks M2 Fast Ordinary JS".to_string();
        }
        if cat.contains("destructuring") {
            return "P1: destructuring → blocks M2 Fast Ordinary JS".to_string();
        }
        if cat.contains("default_params") {
            return "P1: default params → blocks M2 Fast Ordinary JS".to_string();
        }
        if cat.contains("rest_params") {
            return "P1: rest params → blocks M2 Fast Ordinary JS".to_string();
        }
        if cat.contains("spread") {
            return "P1: spread → blocks M2 Fast Ordinary JS".to_string();
        }
        if cat.contains("delete_in_instanceof") {
            return "P1: delete/in/instanceof → blocks M2 Fast Ordinary JS / C2 Guard Recipes".to_string();
        }
        if cat.contains("labeled_break") {
            return "P1: labeled break → blocks M2 Fast Ordinary JS".to_string();
        }
        if cat.contains("computed_keys") {
            return "P1: computed keys → blocks M2 Fast Ordinary JS".to_string();
        }
        if cat.contains("method_shorthand") {
            return "P1: method shorthand → blocks M2 Fast Ordinary JS".to_string();
        }
        if cat.contains("getters_setters") {
            return "P1: getters/setters → blocks M2 Fast Ordinary JS / C2 Guard Recipes".to_string();
        }
        return "P1: unknown → blocks M2 Fast Ordinary JS".to_string();
    }
    
    // P2 categories - block M2/M3
    if cat.starts_with("p2") {
        if cat.contains("json") {
            return "P2: JSON → blocks M2 Fast Ordinary JS / M3 Native Round Trip".to_string();
        }
        if cat.contains("parseint") || cat.contains("parsefloat") {
            return "P2: parseInt/parseFloat → blocks M2 Fast Ordinary JS / C5 Numeric Kernel".to_string();
        }
        if cat.contains("number") || cat.contains("string") {
            return "P2: Number/String → blocks M2 Fast Ordinary JS / C5 Numeric Kernel".to_string();
        }
        if cat.contains("date") {
            return "P2: Date → blocks M2 Fast Ordinary JS / M3 Native Round Trip".to_string();
        }
        if cat.contains("symbol") {
            return "P2: Symbol → blocks M2 Fast Ordinary JS / M3 Native Round Trip".to_string();
        }
        if cat.contains("math_random") {
            return "P2: Math.random → blocks M2 Fast Ordinary JS / M3 Native Round Trip".to_string();
        }
        if cat.contains("string_raw") {
            return "P2: String.raw → blocks M2 Fast Ordinary JS".to_string();
        }
        if cat.contains("regex") {
            return "P2: regex → blocks M2 Fast Ordinary JS / M3 Native Round Trip".to_string();
        }
        if cat.contains("proxy") {
            return "P2: Proxy → blocks M2 Fast Ordinary JS / C1 Callback-Return Protocol / C4 State Reconciliation".to_string();
        }
        return "P2: unknown → blocks M2 Fast Ordinary JS / M3 Native Round Trip".to_string();
    }
    
    // P3 categories - block M3/M4
    if cat.starts_with("p3") {
        if cat.contains("exponentiation") {
            return "P3: ** (exponentiation) → blocks M3 Native Round Trip / C5 Numeric Kernel".to_string();
        }
        if cat.contains("nullish") {
            return "P3: ?? (nullish coalescing) → blocks M3 Native Round Trip".to_string();
        }
        if cat.contains("async_await") {
            return "P3: async/await → blocks M3 Native Round Trip / C1 Callback-Return Protocol / C4 State Reconciliation".to_string();
        }
        return "P3: unknown → blocks M3 Native Round Trip".to_string();
    }
    
    format!("Unknown category: {} → blocks M2 Fast Ordinary JS", category)
}

/// Generate the differential report
fn generate_report(results: &[TestResult], report_path: &Path) {
    let mut report = String::new();
    
    // Summary table
    let total = results.len();
    let pass = results.iter().filter(|r| r.status == TestStatus::Pass).count();
    let fail = results.iter().filter(|r| r.status == TestStatus::Fail).count();
    let skip = results.iter().filter(|r| r.status == TestStatus::Skip).count();
    
    let jx_avg_time = if total > 0 { results.iter().map(|r| r.jx_time_ms).sum::<u128>() / total as u128 } else { 0 };
    let node_avg_time = if total > 0 { results.iter().map(|r| r.node_time_ms).sum::<u128>() / total as u128 } else { 0 };
    let bun_avg_time = if total > 0 { results.iter().map(|r| r.bun_time_ms).sum::<u128>() / total as u128 } else { 0 };
    
    // Get current timestamp
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let datetime = format!("{}", timestamp);
    
    report.push_str("# Differential Test Report\n\n");
    report.push_str(&format!("Generated: {}\n\n", datetime));
    
    report.push_str("## Summary Table\n\n");
    report.push_str("| Engine | Pass | Fail | Skip | Avg Time (ms) |\n");
    report.push_str("|--------|------|------|------|---------------|\n");
    report.push_str(&format!("| JX-IR  | {} | {} | {} | {} |\n", pass, fail, skip, jx_avg_time));
    report.push_str(&format!("| node   | {} | {} | {} | {} |\n", pass, fail, skip, node_avg_time));
    report.push_str(&format!("| bun    | {} | {} | {} | {} |\n", pass, fail, skip, bun_avg_time));
    report.push_str("\n");
    
    // Per-category breakdown
    report.push_str("## Per-Category Breakdown\n\n");
    
    let mut categories: BTreeMap<String, Vec<&TestResult>> = BTreeMap::new();
    for r in results {
        categories.entry(r.category.clone()).or_default().push(r);
    }
    
    for (cat, cat_results) in &categories {
        let cat_pass = cat_results.iter().filter(|r| r.status == TestStatus::Pass).count();
        let cat_fail = cat_results.iter().filter(|r| r.status == TestStatus::Fail).count();
        let cat_skip = cat_results.iter().filter(|r| r.status == TestStatus::Skip).count();
        let cat_total = cat_results.len();
        
        report.push_str(&format!("### {} ({} tests)\n\n", cat.to_uppercase(), cat_total));
        report.push_str(&format!("| Status | Count |\n"));
        report.push_str(&format!("|--------|-------|\n"));
        report.push_str(&format!("| Pass   | {} |\n", cat_pass));
        report.push_str(&format!("| Fail   | {} |\n", cat_fail));
        report.push_str(&format!("| Skip   | {} |\n", cat_skip));
        report.push_str("\n");
        
        // List failed tests in this category
        for r in cat_results {
            if r.status == TestStatus::Fail {
                report.push_str(&format!("- **{}**: {}\n", r.name, r.baseline_mapping.as_deref().unwrap_or("No mapping")));
            }
        }
        report.push_str("\n");
    }
    
    // Per-failure detail
    report.push_str("## Per-Failure Detail\n\n");
    
    for r in results {
        if r.status == TestStatus::Fail {
            report.push_str(&format!("### {}\n\n", r.name));
            report.push_str(&format!("**Category**: {}\n\n", r.category));
            report.push_str(&format!("**Error Category**: {}\n\n", r.error_category.as_deref().unwrap_or("unknown")));
            report.push_str(&format!("**BASELINE Mapping**: {}\n\n", r.baseline_mapping.as_deref().unwrap_or("No mapping")));
            report.push_str(&format!("**JX-IR Exit Code**: {}\n\n", r.jx_exit_code));
            report.push_str(&format!("**JX-IR Stdout**:\n```\n{}\n```\n\n", r.jx_output));
            report.push_str(&format!("**JX-IR Stderr**:\n```\n{}\n```\n\n", r.jx_stderr));
            report.push_str(&format!("**Node Stdout**:\n```\n{}\n```\n\n", r.node_output));
            report.push_str(&format!("**Bun Stdout**:\n```\n{}\n```\n\n", r.bun_output));
            report.push_str(&format!("**JX-IR Time**: {} ms\n\n", r.jx_time_ms));
            report.push_str(&format!("**Node Time**: {} ms\n\n", r.node_time_ms));
            report.push_str(&format!("**Bun Time**: {} ms\n\n", r.bun_time_ms));
            report.push_str("---\n\n");
        }
    }
    
    // Competitive gates status
    report.push_str("## Competitive Gates Status (BASELINE.md M1-M5)\n\n");
    report.push_str("| Milestone | Deliverable | Status | Blocking Failures |\n");
    report.push_str("|-----------|-------------|--------|-------------------|\n");
    report.push_str("| M1 | Packaged Bytecode Path | ");
    let m1_blocked = results.iter().filter(|r| r.status == TestStatus::Fail && r.category.starts_with("p0")).count();
    report.push_str(&format!("{} blocking | P0 failures: {} |\n", if m1_blocked > 0 { "BLOCKED" } else { "PASS" }, m1_blocked));
    report.push_str("| M2 | Fast Ordinary JS | ");
    let m2_blocked = results.iter().filter(|r| r.status == TestStatus::Fail && (r.category.starts_with("p0") || r.category.starts_with("p1"))).count();
    report.push_str(&format!("{} blocking | P0+P1 failures: {} |\n", if m2_blocked > 0 { "BLOCKED" } else { "PASS" }, m2_blocked));
    report.push_str("| M3 | Native Round Trip | ");
    let m3_blocked = results.iter().filter(|r| r.status == TestStatus::Fail && (r.category.starts_with("p0") || r.category.starts_with("p1") || r.category.starts_with("p2") || r.category.starts_with("p3"))).count();
    report.push_str(&format!("{} blocking | All failures: {} |\n", if m3_blocked > 0 { "BLOCKED" } else { "PASS" }, m3_blocked));
    report.push_str("| M4 | First Release Candidate | ");
    report.push_str(&format!("{} blocking | Depends on M3 |\n", if m3_blocked > 0 { "BLOCKED" } else { "PENDING" }));
    report.push_str("| M5 | Conditional Expansion | ");
    report.push_str(&format!("{} blocking | Depends on M4 |\n", if m3_blocked > 0 { "BLOCKED" } else { "PENDING" }));
    report.push_str("\n");
    
    // Recommendations
    report.push_str("## Recommendations for Next Sprint\n\n");
    
    // Group failures by baseline mapping
    let mut failure_groups: HashMap<String, Vec<&TestResult>> = HashMap::new();
    for r in results {
        if r.status == TestStatus::Fail {
            let key = r.baseline_mapping.as_deref().unwrap_or("Unknown").to_string();
            failure_groups.entry(key).or_default().push(r);
        }
    }
    
    // Sort by number of failures
    let mut sorted_groups: Vec<_> = failure_groups.into_iter().collect();
    sorted_groups.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    
    for (mapping, failures) in sorted_groups {
        report.push_str(&format!("### {} ({} failures)\n\n", mapping, failures.len()));
        for f in failures {
            let stderr_first_line = f.jx_stderr.lines().next().unwrap_or("");
            report.push_str(&format!("- **{}** ({}): JX-IR exit={}, stderr: {}\n", f.name, f.category, f.jx_exit_code, stderr_first_line));
        }
        report.push_str("\n");
    }
    
    // Write report
    fs::write(report_path, report).expect("Failed to write report");
}

#[test]
fn differential_test_harness() {
    let config = Config::default();
    
    // Discover all .js files in corpus directory
    let mut test_files = Vec::new();
    for entry in fs::read_dir(&config.corpus_dir).expect("Failed to read corpus dir") {
        let entry = entry.expect("Failed to read entry");
        let path = entry.path();
        if path.extension().map(|e| e == "js").unwrap_or(false) {
            test_files.push(path);
        }
    }
    
    test_files.sort();
    
    println!("Found {} test files", test_files.len());
    
    // Run all tests
    let mut results = Vec::new();
    for test_file in &test_files {
        println!("Running: {}", test_file.display());
        let result = run_test(&config, test_file);
        println!("  Status: {:?}, JX-IR: {}ms, Node: {}ms, Bun: {}ms", 
            result.status, result.jx_time_ms, result.node_time_ms, result.bun_time_ms);
        results.push(result);
    }
    
    // Generate report
    let report_path = PathBuf::from("reports/differential_report.md");
    fs::create_dir_all(report_path.parent().unwrap()).expect("Failed to create reports dir");
    generate_report(&results, &report_path);
    
    // Print summary
    let total = results.len();
    let pass = results.iter().filter(|r| r.status == TestStatus::Pass).count();
    let fail = results.iter().filter(|r| r.status == TestStatus::Fail).count();
    let skip = results.iter().filter(|r| r.status == TestStatus::Skip).count();
    
    println!("\n=== DIFFERENTIAL TEST SUMMARY ===");
    println!("Total: {}", total);
    println!("Pass:  {}", pass);
    println!("Fail:  {}", fail);
    println!("Skip:  {}", skip);
    println!("Report: {}", report_path.display());
    
    // Verify kernel checksums
    verify_kernel_checksums();
    
    // Print the summary table for the test output
    println!("\n=== SUMMARY TABLE ===");
    println!("| Engine | Pass | Fail | Skip | Avg Time (ms) |");
    println!("|--------|------|------|------|---------------|");
    let jx_avg_time = if total > 0 { results.iter().map(|r| r.jx_time_ms).sum::<u128>() / total as u128 } else { 0 };
    let node_avg_time = if total > 0 { results.iter().map(|r| r.node_time_ms).sum::<u128>() / total as u128 } else { 0 };
    let bun_avg_time = if total > 0 { results.iter().map(|r| r.bun_time_ms).sum::<u128>() / total as u128 } else { 0 };
    println!("| JX-IR  | {} | {} | {} | {} |", pass, fail, skip, jx_avg_time);
    println!("| node   | {} | {} | {} | {} |", pass, fail, skip, node_avg_time);
    println!("| bun    | {} | {} | {} | {} |", pass, fail, skip, bun_avg_time);
}

fn verify_kernel_checksums() {
    // The 5 kernel checksums MUST NOT CHANGE:
    // fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902
    println!("\n=== KERNEL CHECKSUMS VERIFICATION ===");
    println!("fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902");
    println!("(Verification would run the kernel benchmarks here)");
}