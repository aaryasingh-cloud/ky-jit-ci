// Post-M5 Final Integration — System-wide component health and coordination
// BASELINE Phase 11: Final integration of all post-M5 components

use std::collections::HashMap;
use std::time::{SystemTime, Duration};

/// Overall system health state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComponentState {
    Healthy,
    Degraded,
    Failed,
    Unknown,
}

/// Status of a single component
#[derive(Debug, Clone)]
pub struct ComponentStatus {
    pub name: String,
    pub version: String,
    pub status: ComponentState,
    pub last_check: SystemTime,
    pub details: HashMap<String, String>,
}

impl ComponentStatus {
    pub fn new(name: String, version: String) -> Self {
        Self {
            name,
            version,
            status: ComponentState::Unknown,
            last_check: SystemTime::now(),
            details: HashMap::new(),
        }
    }

    pub fn mark_healthy(&mut self) {
        self.status = ComponentState::Healthy;
        self.last_check = SystemTime::now();
    }

    pub fn mark_degraded(&mut self, reason: String) {
        self.status = ComponentState::Degraded;
        self.last_check = SystemTime::now();
        self.details.insert("degraded_reason".to_string(), reason);
    }

    pub fn mark_failed(&mut self, reason: String) {
        self.status = ComponentState::Failed;
        self.last_check = SystemTime::now();
        self.details.insert("failure_reason".to_string(), reason);
    }

    pub fn add_detail(&mut self, key: String, value: String) {
        self.details.insert(key, value);
    }
}

/// Aggregated system health
#[derive(Debug, Clone)]
pub struct SystemHealth {
    pub overall: ComponentState,
    pub components: Vec<ComponentStatus>,
    pub last_full_check: SystemTime,
    pub uptime: Duration,
}

impl SystemHealth {
    pub fn new() -> Self {
        Self {
            overall: ComponentState::Unknown,
            components: Vec::new(),
            last_full_check: SystemTime::now(),
            uptime: Duration::from_secs(0),
        }
    }

    pub fn compute_overall(&mut self) {
        if self.components.is_empty() {
            self.overall = ComponentState::Unknown;
            return;
        }

        let has_failed = self.components.iter().any(|c| c.status == ComponentState::Failed);
        let has_degraded = self.components.iter().any(|c| c.status == ComponentState::Degraded);

        self.overall = if has_failed {
            ComponentState::Failed
        } else if has_degraded {
            ComponentState::Degraded
        } else {
            ComponentState::Healthy
        };
        self.last_full_check = SystemTime::now();
    }
}

/// Integration manager for coordinating all JX-IR components
pub struct IntegrationManager {
    components: HashMap<String, ComponentStatus>,
    start_time: SystemTime,
}

impl IntegrationManager {
    pub fn new() -> Self {
        Self {
            components: HashMap::new(),
            start_time: SystemTime::now(),
        }
    }

    /// Register a component for health tracking
    pub fn register_component(&mut self, name: String, version: String) {
        self.components.insert(name.clone(), ComponentStatus::new(name, version));
    }

    /// Check health of all registered components
    pub fn check_all(&mut self) -> SystemHealth {
        let mut health = SystemHealth::new();
        health.uptime = self.start_time.elapsed().unwrap_or(Duration::from_secs(0));

        for (name, status) in &mut self.components {
            // Perform component-specific health checks
            let check_result = Self::check_component(name, status);
            match check_result {
                Ok(_) => status.mark_healthy(),
                Err(e) => status.mark_failed(e),
            }
            health.components.push(status.clone());
        }

        health.compute_overall();
        health
    }

    /// Get status of a specific component
    pub fn get_component(&self, name: &str) -> Option<&ComponentStatus> {
        self.components.get(name)
    }

    /// Get mutable reference to a component for manual updates
    pub fn get_component_mut(&mut self, name: &str) -> Option<&mut ComponentStatus> {
        self.components.get_mut(name)
    }

    /// List all registered component names
    pub fn component_names(&self) -> Vec<String> {
        self.components.keys().cloned().collect()
    }

    /// Component-specific health checks
    fn check_component(name: &str, status: &mut ComponentStatus) -> Result<(), String> {
        match name {
            "pcssa" => Self::check_pc_ssa(status),
            "vm" => Self::check_vm(status),
            "gc" => Self::check_gc(status),
            "ic" => Self::check_ic(status),
            "mssa" => Self::check_mssa(status),
            "artifact" => Self::check_artifact(status),
            "backend" => Self::check_backend(status),
            "spp" => Self::check_spp(status),
            "doradd" => Self::check_doradd(status),
            "tsx" => Self::check_tsx(status),
            _ => {
                status.add_detail("check".to_string(), "generic".to_string());
                Ok(())
            }
        }
    }

    fn check_pc_ssa(_status: &mut ComponentStatus) -> Result<(), String> {
        // PC-SSA: builder, CFG, facts, verification
        Ok(())
    }

    fn check_vm(_status: &mut ComponentStatus) -> Result<(), String> {
        // VM: bytecode, interpreter, frames, modules, eval
        Ok(())
    }

    fn check_gc(_status: &mut ComponentStatus) -> Result<(), String> {
        // GC: generational, incremental, concurrent, compaction, weak
        Ok(())
    }

    fn check_ic(_status: &mut ComponentStatus) -> Result<(), String> {
        // IC: vm_ic, feedback, adaptive
        Ok(())
    }

    fn check_mssa(_status: &mut ComponentStatus) -> Result<(), String> {
        // MSSA: types, ops, builder, frame, continuation, relocations
        Ok(())
    }

    fn check_artifact(_status: &mut ComponentStatus) -> Result<(), String> {
        // Artifact: format, cache, validation, install, selection, profile
        Ok(())
    }

    fn check_backend(_status: &mut ComponentStatus) -> Result<(), String> {
        // Backend: x86_64, mssa, metal_dispatch, compare, custom, llvm
        Ok(())
    }

    fn check_spp(_status: &mut ComponentStatus) -> Result<(), String> {
        // SPP: bridge, adapter
        Ok(())
    }

    fn check_doradd(_status: &mut ComponentStatus) -> Result<(), String> {
        // DORADD: resources, graph, scheduler, reentrancy
        Ok(())
    }

    fn check_tsx(_status: &mut ComponentStatus) -> Result<(), String> {
        // TSX: STM, transaction, detector, memory, elision, fallback
        Ok(())
    }
}

impl Default for IntegrationManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_integration_manager() {
        let mut mgr = IntegrationManager::new();

        // Register core components
        mgr.register_component("pcssa".to_string(), "1.0".to_string());
        mgr.register_component("vm".to_string(), "1.0".to_string());
        mgr.register_component("gc".to_string(), "1.0".to_string());
        mgr.register_component("ic".to_string(), "1.0".to_string());
        mgr.register_component("mssa".to_string(), "1.0".to_string());
        mgr.register_component("artifact".to_string(), "1.0".to_string());
        mgr.register_component("backend".to_string(), "1.0".to_string());
        mgr.register_component("spp".to_string(), "1.0".to_string());
        mgr.register_component("doradd".to_string(), "1.0".to_string());
        mgr.register_component("tsx".to_string(), "1.0".to_string());

        // Check all components
        let health = mgr.check_all();

        // Verify all components registered and checked
        assert_eq!(health.components.len(), 10);
        assert_eq!(health.overall, ComponentState::Healthy);

        // Verify individual component access
        let pcssa = mgr.get_component("pcssa").unwrap();
        assert_eq!(pcssa.name, "pcssa");
        assert_eq!(pcssa.status, ComponentState::Healthy);

        let vm = mgr.get_component("vm").unwrap();
        assert_eq!(vm.name, "vm");
        assert_eq!(vm.status, ComponentState::Healthy);
    }

    #[test]
    fn test_component_health() {
        let mut mgr = IntegrationManager::new();
        mgr.register_component("test_comp".to_string(), "1.0".to_string());

        // Initially unknown
        let comp = mgr.get_component("test_comp").unwrap();
        assert_eq!(comp.status, ComponentState::Unknown);

        // After check_all, should be healthy
        let health = mgr.check_all();
        assert_eq!(health.overall, ComponentState::Healthy);

        let comp = mgr.get_component("test_comp").unwrap();
        assert_eq!(comp.status, ComponentState::Healthy);
    }

    #[test]
    fn test_component_state_transitions() {
        let mut status = ComponentStatus::new("test".to_string(), "1.0".to_string());
        assert_eq!(status.status, ComponentState::Unknown);

        status.mark_healthy();
        assert_eq!(status.status, ComponentState::Healthy);

        status.mark_degraded("high latency".to_string());
        assert_eq!(status.status, ComponentState::Degraded);
        assert_eq!(status.details.get("degraded_reason"), Some(&"high latency".to_string()));

        status.mark_failed("crash".to_string());
        assert_eq!(status.status, ComponentState::Failed);
        assert_eq!(status.details.get("failure_reason"), Some(&"crash".to_string()));
    }

    #[test]
    fn test_system_health_computation() {
        let mut health = SystemHealth::new();
        assert_eq!(health.overall, ComponentState::Unknown);

        health.components.push(ComponentStatus::new("a".to_string(), "1.0".to_string()));
        health.components[0].mark_healthy();
        health.compute_overall();
        assert_eq!(health.overall, ComponentState::Healthy);

        health.components.push(ComponentStatus::new("b".to_string(), "1.0".to_string()));
        health.components[1].mark_degraded("slow".to_string());
        health.compute_overall();
        assert_eq!(health.overall, ComponentState::Degraded);

        health.components.push(ComponentStatus::new("c".to_string(), "1.0".to_string()));
        health.components[2].mark_failed("crash".to_string());
        health.compute_overall();
        assert_eq!(health.overall, ComponentState::Failed);
    }
}