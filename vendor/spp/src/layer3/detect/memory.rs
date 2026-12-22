//! Memory bandwidth detection via DMI and STREAM micro-benchmark

use std::fs;
use std::process::Command;

use super::super::MemoryBandwidth;

/// Detect memory bandwidth via DMI and STREAM micro-benchmark fallback
pub fn detect_bandwidth() -> MemoryBandwidth {
    // Try DMI first
    let (channels, speed_mts, nominal_bw) = detect_dmi_bandwidth().unwrap_or((4, 5600, 89.6));
    let measured_bw = run_stream_benchmark();

    MemoryBandwidth {
        channels,
        speed_mts,
        bandwidth_gb_s: nominal_bw,
        bandwidth_measured_gb_s: measured_bw,
    }
}

/// Try to read DMI for memory configuration
fn detect_dmi_bandwidth() -> Option<(usize, usize, f64)> {
    // Try dmidecode
    let output = Command::new("dmidecode")
        .args(["-t", "memory"])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let output = String::from_utf8_lossy(&output.stdout);

    // Parse dmidecode output for memory devices
    let mut channels = 0;
    let mut speed_mts = 0;

    for line in output.lines() {
        let line = line.trim();
        if line.starts_with("Speed:") && line.contains("MT/s") {
            if let Ok(speed) = line.split(':').nth(1)?.trim().split(' ').next()?.parse::<usize>() {
                speed_mts = speed_mts.max(speed);
            }
        } else if line.starts_with("Locator:") && line.to_lowercase().contains("channel") {
            channels += 1;
        }
    }

    if speed_mts > 0 && channels > 0 {
        let bandwidth_gb_s = (channels as f64) * (speed_mts as f64) * 8.0 / 1000.0;
        Some((channels, speed_mts, bandwidth_gb_s))
    } else {
        None
    }
}

/// Run STREAM triad benchmark to measure actual bandwidth.
///
/// In-process Rust — no C compilation, no artifacts on disk. The previous
/// implementation wrote stream_bench.c to the system temp dir and compiled
/// it with gcc on every detection; besides scattering files, it ran per
/// candidate compile in the bench harness.
fn run_stream_benchmark() -> Option<f64> {
    const N: usize = 2_000_000;
    const NTIMES: usize = 10;
    const K: f64 = 3.14159;

    let mut a = vec![1.0f64; N];
    let b = vec![2.0f64; N];
    let c = vec![0.0f64; N];

    let mut min_time = f64::INFINITY;
    for _ in 0..NTIMES {
        let start = std::time::Instant::now();
        for i in 0..N {
            a[i] = b[i] + K * c[i];
        }
        let elapsed = start.elapsed().as_secs_f64();
        if elapsed < min_time {
            min_time = elapsed;
        }
    }

    // Total bytes: 3 arrays * N * 8 bytes * 2 (read b, c; write a)
    let bytes = 3.0 * N as f64 * 8.0 * 2.0;
    Some((bytes / min_time) / 1e9)
}