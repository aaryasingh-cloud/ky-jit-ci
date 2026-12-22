// JX-IR Measurement Infrastructure — M2 Allocation/Layout Measurement
//
// Collects allocation sizes, layout statistics, GC scan times, and frame sizes
// during benchmark runs. Outputs measurements.json for ABI freeze decisions.

use crate::runtime::layout::{LayoutTable, ObjectLayout, LayoutShapeId, FieldLayout, PropertyKey};
use crate::ir::types::ElemKind;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Global measurement collector (thread-safe).
#[derive(Debug, Default)]
pub struct MeasurementCollector {
    inner: Arc<Mutex<MeasurementCollectorInner>>,
}

#[derive(Debug, Default)]
struct MeasurementCollectorInner {
    /// Allocation records: shape_id → list of allocation sizes
    allocations: HashMap<LayoutShapeId, Vec<usize>>,
    /// Array allocation records: (elem_kind, length) → list of sizes
    array_allocations: HashMap<(ElemKind, usize), Vec<usize>>,
    /// String allocation records: (is_latin1, length) → list of sizes
    string_allocations: HashMap<(bool, usize), Vec<usize>>,
    /// GC scan time records: shape_id → list of scan durations (nanoseconds)
    gc_scan_times: HashMap<LayoutShapeId, Vec<u64>>,
    /// Frame size records: call_depth → list of frame sizes
    frame_sizes: HashMap<usize, Vec<usize>>,
    /// Layout table snapshot for correlation
    layout_table: Option<LayoutTable>,
    /// Benchmark run metadata
    benchmark_name: Option<String>,
    /// Start time of current benchmark
    benchmark_start: Option<Instant>,
}

impl MeasurementCollector {
    /// Create a new measurement collector.
    pub fn new() -> Self {
        Self::default()
    }

    /// Get the global collector instance.
    pub fn global() -> &'static Self {
        static INSTANCE: std::sync::OnceLock<MeasurementCollector> = std::sync::OnceLock::new();
        INSTANCE.get_or_init(MeasurementCollector::new)
    }

    /// Record an object allocation.
    pub fn record_allocation(&self, shape_id: LayoutShapeId, size: usize) {
        let mut inner = self.inner.lock().unwrap();
        inner.allocations.entry(shape_id).or_default().push(size);
    }

    /// Record an array allocation.
    pub fn record_array_allocation(&self, kind: ElemKind, length: usize, size: usize) {
        let mut inner = self.inner.lock().unwrap();
        inner.array_allocations.entry((kind, length)).or_default().push(size);
    }

    /// Record a string allocation.
    pub fn record_string_allocation(&self, is_latin1: bool, length: usize, size: usize) {
        let mut inner = self.inner.lock().unwrap();
        inner.string_allocations.entry((is_latin1, length)).or_default().push(size);
    }

    /// Record a GC scan time for a shape.
    pub fn record_gc_scan_time(&self, shape_id: LayoutShapeId, duration_ns: u64) {
        let mut inner = self.inner.lock().unwrap();
        inner.gc_scan_times.entry(shape_id).or_default().push(duration_ns);
    }

    /// Record a frame size at a given call depth.
    pub fn record_frame_size(&self, depth: usize, size: usize) {
        let mut inner = self.inner.lock().unwrap();
        inner.frame_sizes.entry(depth).or_default().push(size);
    }

    /// Set the layout table for correlation with measurements.
    pub fn set_layout_table(&self, table: LayoutTable) {
        let mut inner = self.inner.lock().unwrap();
        inner.layout_table = Some(table);
    }

    /// Start a benchmark run.
    pub fn start_benchmark(&self, name: &str) {
        let mut inner = self.inner.lock().unwrap();
        inner.benchmark_name = Some(name.to_string());
        inner.benchmark_start = Some(Instant::now());
    }

    /// End a benchmark run and return the elapsed time.
    pub fn end_benchmark(&self) -> Option<Duration> {
        let mut inner = self.inner.lock().unwrap();
        inner.benchmark_start.map(|start| start.elapsed())
    }

    /// Generate a measurement report.
    pub fn generate_report(&self) -> MeasurementReport {
        let inner = self.inner.lock().unwrap();
        let mut report = MeasurementReport {
            benchmark_name: inner.benchmark_name.clone(),
            timestamp: Self::current_timestamp(),
            object_size_distribution: HashMap::new(),
            array_size_distribution: HashMap::new(),
            string_size_distribution: HashMap::new(),
            gc_scan_time_distribution: HashMap::new(),
            frame_size_distribution: HashMap::new(),
            layout_stats: LayoutStats::default(),
        };

        // Object size distribution by shape
        for (shape_id, sizes) in &inner.allocations {
            if !sizes.is_empty() {
                let mut sorted = sizes.clone();
                sorted.sort();
                let count = sorted.len();
                let sum: usize = sorted.iter().sum();
                let mean = sum / count;
                let median = sorted[count / 2];
                let min = sorted[0];
                let max = sorted[count - 1];

                report.object_size_distribution.insert(
                    format!("shape_{}", shape_id.0),
                    SizeStats { count, mean, median, min, max, samples: sorted.clone() },
                );
            }
        }

        // Array size distribution by kind and length
        for ((kind, length), sizes) in &inner.array_allocations {
            if !sizes.is_empty() {
                let mut sorted = sizes.clone();
                sorted.sort();
                let count = sorted.len();
                let sum: usize = sorted.iter().sum();
                let mean = sum / count;
                let median = sorted[count / 2];
                let min = sorted[0];
                let max = sorted[count - 1];

                let key = format!("array_{:?}_len_{}", kind, length);
                report.array_size_distribution.insert(
                    key,
                    SizeStats { count, mean, median, min, max, samples: sorted.clone() },
                );
            }
        }

        // String size distribution
        for ((is_latin1, length), sizes) in &inner.string_allocations {
            if !sizes.is_empty() {
                let mut sorted = sizes.clone();
                sorted.sort();
                let count = sorted.len();
                let sum: usize = sorted.iter().sum();
                let mean = sum / count;
                let median = sorted[count / 2];
                let min = sorted[0];
                let max = sorted[count - 1];

                let key = format!("string_{}_len_{}", if *is_latin1 { "latin1" } else { "utf16" }, length);
                report.string_size_distribution.insert(
                    key,
                    SizeStats { count, mean, median, min, max, samples: sorted.clone() },
                );
            }
        }

        // GC scan time distribution
        for (shape_id, times) in &inner.gc_scan_times {
            if !times.is_empty() {
                let mut sorted = times.clone();
                sorted.sort();
                let count = sorted.len();
                let sum: u64 = sorted.iter().sum();
                let mean = sum / count as u64;
                let median = sorted[count / 2];
                let min = sorted[0];
                let max = sorted[count - 1];

                report.gc_scan_time_distribution.insert(
                    format!("shape_{}", shape_id.0),
                    TimeStats { count, mean_ns: mean, median_ns: median, min_ns: min, max_ns: max, samples: sorted.clone() },
                );
            }
        }

        // Frame size distribution
        for (depth, sizes) in &inner.frame_sizes {
            if !sizes.is_empty() {
                let mut sorted = sizes.clone();
                sorted.sort();
                let count = sorted.len();
                let sum: usize = sorted.iter().sum();
                let mean = sum / count;
                let median = sorted[count / 2];
                let min = sorted[0];
                let max = sorted[count - 1];

                report.frame_size_distribution.insert(
                    format!("depth_{}", depth),
                    SizeStats { count, mean, median, min, max, samples: sorted.clone() },
                );
            }
        }

        // Layout stats
        if let Some(ref table) = inner.layout_table {
            report.layout_stats = LayoutStats {
                total_shapes: table.shapes.len(),
                total_transitions: table.transitions.len(),
                shape_details: table.shapes.iter().map(|(id, layout)| {
                    (format!("shape_{}", id.0), ShapeLayoutStats {
                        size: layout.size,
                        field_count: layout.fields.len(),
                        gc_ref_count: layout.gc_ref_offsets.len(),
                        is_fixed_size: layout.is_fixed_size(),
                    })
                }).collect(),
            };
        }

        report
    }

    /// Get current timestamp as RFC3339 string (without chrono dependency).
    fn current_timestamp() -> String {
        use std::time::{SystemTime, UNIX_EPOCH};
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let secs = now.as_secs();
        let nanos = now.subsec_nanos();
        // Simple ISO 8601 format without timezone
        format!("{}.{:09}Z", secs, nanos)
    }

    /// Write measurements to a JSON file (simple JSON without serde_json).
    pub fn write_json(&self, path: &str) -> std::io::Result<()> {
        let report = self.generate_report();
        let json = report.to_json();
        std::fs::write(path, json)
    }

    /// Clear all measurements.
    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.allocations.clear();
        inner.array_allocations.clear();
        inner.string_allocations.clear();
        inner.gc_scan_times.clear();
        inner.frame_sizes.clear();
        inner.layout_table = None;
        inner.benchmark_name = None;
        inner.benchmark_start = None;
    }
}

/// Size statistics for a distribution.
#[derive(Debug, Clone)]
pub struct SizeStats {
    pub count: usize,
    pub mean: usize,
    pub median: usize,
    pub min: usize,
    pub max: usize,
    pub samples: Vec<usize>,
}

/// Time statistics for a distribution (nanoseconds).
#[derive(Debug, Clone)]
pub struct TimeStats {
    pub count: usize,
    pub mean_ns: u64,
    pub median_ns: u64,
    pub min_ns: u64,
    pub max_ns: u64,
    pub samples: Vec<u64>,
}

/// Layout statistics for a shape.
#[derive(Debug, Clone)]
pub struct ShapeLayoutStats {
    pub size: usize,
    pub field_count: usize,
    pub gc_ref_count: usize,
    pub is_fixed_size: bool,
}

/// Aggregated layout statistics.
#[derive(Debug, Clone, Default)]
pub struct LayoutStats {
    pub total_shapes: usize,
    pub total_transitions: usize,
    pub shape_details: HashMap<String, ShapeLayoutStats>,
}

/// Complete measurement report.
#[derive(Debug, Clone)]
pub struct MeasurementReport {
    pub benchmark_name: Option<String>,
    pub timestamp: String,
    pub object_size_distribution: HashMap<String, SizeStats>,
    pub array_size_distribution: HashMap<String, SizeStats>,
    pub string_size_distribution: HashMap<String, SizeStats>,
    pub gc_scan_time_distribution: HashMap<String, TimeStats>,
    pub frame_size_distribution: HashMap<String, SizeStats>,
    pub layout_stats: LayoutStats,
}

impl MeasurementReport {
    /// Convert report to JSON string (simple implementation without serde_json).
    fn to_json(&self) -> String {
        let mut json = String::new();
        json.push_str("{\n");
        
        if let Some(ref name) = self.benchmark_name {
            json.push_str(&format!("  \"benchmark_name\": \"{}\",\n", name));
        }
        json.push_str(&format!("  \"timestamp\": \"{}\",\n", self.timestamp));
        
        json.push_str("  \"object_size_distribution\": {\n");
        let mut first = true;
        for (key, stats) in &self.object_size_distribution {
            if !first { json.push_str(",\n"); }
            first = false;
            json.push_str(&format!("    \"{}\": {}", key, stats.to_json()));
        }
        json.push_str("\n  },\n");
        
        json.push_str("  \"array_size_distribution\": {\n");
        first = true;
        for (key, stats) in &self.array_size_distribution {
            if !first { json.push_str(",\n"); }
            first = false;
            json.push_str(&format!("    \"{}\": {}", key, stats.to_json()));
        }
        json.push_str("\n  },\n");
        
        json.push_str("  \"string_size_distribution\": {\n");
        first = true;
        for (key, stats) in &self.string_size_distribution {
            if !first { json.push_str(",\n"); }
            first = false;
            json.push_str(&format!("    \"{}\": {}", key, stats.to_json()));
        }
        json.push_str("\n  },\n");
        
        json.push_str("  \"gc_scan_time_distribution\": {\n");
        first = true;
        for (key, stats) in &self.gc_scan_time_distribution {
            if !first { json.push_str(",\n"); }
            first = false;
            json.push_str(&format!("    \"{}\": {}", key, stats.to_json()));
        }
        json.push_str("\n  },\n");
        
        json.push_str("  \"frame_size_distribution\": {\n");
        first = true;
        for (key, stats) in &self.frame_size_distribution {
            if !first { json.push_str(",\n"); }
            first = false;
            json.push_str(&format!("    \"{}\": {}", key, stats.to_json()));
        }
        json.push_str("\n  },\n");
        
        json.push_str("  \"layout_stats\": ");
        json.push_str(&self.layout_stats.to_json());
        json.push_str("\n}\n");
        
        json
    }
}

impl SizeStats {
    fn to_json(&self) -> String {
        format!(
            "{{\"count\":{},\"mean\":{},\"median\":{},\"min\":{},\"max\":{},\"samples\":[{}]}}",
            self.count,
            self.mean,
            self.median,
            self.min,
            self.max,
            self.samples.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",")
        )
    }
}

impl TimeStats {
    fn to_json(&self) -> String {
        format!(
            "{{\"count\":{},\"mean_ns\":{},\"median_ns\":{},\"min_ns\":{},\"max_ns\":{},\"samples\":[{}]}}",
            self.count,
            self.mean_ns,
            self.median_ns,
            self.min_ns,
            self.max_ns,
            self.samples.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",")
        )
    }
}

impl ShapeLayoutStats {
    fn to_json(&self) -> String {
        format!(
            "{{\"size\":{},\"field_count\":{},\"gc_ref_count\":{},\"is_fixed_size\":{}}}",
            self.size, self.field_count, self.gc_ref_count, self.is_fixed_size
        )
    }
}

impl LayoutStats {
    fn to_json(&self) -> String {
        let mut json = String::new();
        json.push_str("{\n");
        json.push_str(&format!("    \"total_shapes\": {},\n", self.total_shapes));
        json.push_str(&format!("    \"total_transitions\": {},\n", self.total_transitions));
        json.push_str("    \"shape_details\": {\n");
        let mut first = true;
        for (key, stats) in &self.shape_details {
            if !first { json.push_str(",\n"); }
            first = false;
            json.push_str(&format!("      \"{}\": {}", key, stats.to_json()));
        }
        json.push_str("\n    }\n  }");
        json
    }
}

/// RAII guard for timing GC scans.
pub struct GcScanTimer {
    shape_id: LayoutShapeId,
    start: Instant,
}

impl GcScanTimer {
    /// Start timing a GC scan for the given shape.
    pub fn new(shape_id: LayoutShapeId) -> Self {
        Self { shape_id, start: Instant::now() }
    }
}

impl Drop for GcScanTimer {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed().as_nanos() as u64;
        MeasurementCollector::global().record_gc_scan_time(self.shape_id, elapsed);
    }
}

/// RAII guard for timing frame operations.
pub struct FrameTimer {
    depth: usize,
    start: Instant,
}

impl FrameTimer {
    /// Start timing a frame operation at the given depth.
    pub fn new(depth: usize) -> Self {
        Self { depth, start: Instant::now() }
    }
}

impl Drop for FrameTimer {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed().as_nanos() as u64;
        // Record as frame size proxy (time spent in frame setup)
        MeasurementCollector::global().record_frame_size(self.depth, elapsed as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::layout::{LayoutTable, FieldLayout, LayoutShapeId, PropertyKey};
    use crate::ir::types::ElemKind;

    #[test]
    fn test_measurement_collection() {
        let collector = MeasurementCollector::new();

        // Record some allocations
        collector.record_allocation(LayoutShapeId(1), 48);
        collector.record_allocation(LayoutShapeId(1), 48);
        collector.record_allocation(LayoutShapeId(2), 56);

        // Record array allocations
        collector.record_array_allocation(ElemKind::PackedSmi, 10, 104);
        collector.record_array_allocation(ElemKind::PackedObject, 5, 64);

        // Record string allocations
        collector.record_string_allocation(true, 10, 34);
        collector.record_string_allocation(false, 10, 44);

        // Record GC scan times
        collector.record_gc_scan_time(LayoutShapeId(1), 1000);
        collector.record_gc_scan_time(LayoutShapeId(1), 2000);
        collector.record_gc_scan_time(LayoutShapeId(2), 1500);

        // Record frame sizes
        collector.record_frame_size(0, 256);
        collector.record_frame_size(1, 256);
        collector.record_frame_size(2, 256);

        // Set layout table
        let mut table = LayoutTable::new();
        let fields = vec![FieldLayout::new_inline("x".to_string(), 0, true)];
        table.get_or_create(LayoutShapeId(1), &fields);
        collector.set_layout_table(table);

        // Generate report
        let report = collector.generate_report();

        assert_eq!(report.object_size_distribution.len(), 2);
        assert_eq!(report.array_size_distribution.len(), 2);
        assert_eq!(report.string_size_distribution.len(), 2);
        assert_eq!(report.gc_scan_time_distribution.len(), 2);
        assert_eq!(report.frame_size_distribution.len(), 3);
        assert_eq!(report.layout_stats.total_shapes, 1);
    }

    #[test]
    fn test_gc_scan_timer() {
        let collector = MeasurementCollector::global();
        collector.clear();

        {
            let _timer = GcScanTimer::new(LayoutShapeId(42));
            std::thread::sleep(Duration::from_micros(10));
        }

        let report = collector.generate_report();
        assert!(report.gc_scan_time_distribution.contains_key("shape_42"));
        let stats = &report.gc_scan_time_distribution["shape_42"];
        assert_eq!(stats.count, 1);
        assert!(stats.mean_ns >= 10_000); // At least 10 microseconds
    }

    #[test]
    fn test_write_json() {
        let collector = MeasurementCollector::new();
        collector.clear();

        collector.record_allocation(LayoutShapeId(1), 48);
        collector.start_benchmark("test_benchmark");
        std::thread::sleep(Duration::from_millis(1));
        collector.end_benchmark();

        let path = "/tmp/test_measurements.json";
        collector.write_json(path).unwrap();

        let content = std::fs::read_to_string(path).unwrap();
        assert!(content.contains("test_benchmark"));
        assert!(content.contains("shape_1"));

        std::fs::remove_file(path).ok();
    }
}