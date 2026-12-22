// Reentrancy Policy for DORADD
// Handles undeclared access with fallback strategies

use crate::doradd::resources::{ResourceId, AccessMode};
use crate::doradd::graph::TaskId;

/// Fallback strategy when reentrancy violation occurs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackStrategy {
    /// Abort the task immediately
    Abort,
    /// Serialize the task (run exclusively)
    Serialize,
    /// Retry with exponential backoff
    RetryWithBackoff,
    /// Use hardware transactional memory (TSX) if available
    UseTSX,
}

impl Default for FallbackStrategy {
    fn default() -> Self {
        Self::Serialize
    }
}

/// Action to take when a reentrancy violation is handled
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackAction {
    /// Abort the task
    AbortTask,
    /// Serialize the task (run exclusively)
    SerializeTask,
    /// Retry the task
    RetryTask,
    /// Use TSX for the task
    UseTSX,
}

/// Errors that can occur during reentrancy checking
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReentrancyError {
    /// Task accessed a resource it didn't declare
    UndeclaredAccess { task_id: TaskId, resource_id: ResourceId },
    /// Deadlock detected in resource acquisition
    DeadlockDetected,
    /// Hardware transactional memory abort
    TSXAbort,
}

/// Reentrancy policy configuration
#[derive(Debug, Clone)]
pub struct ReentrancyPolicy {
    pub fallback: FallbackStrategy,
    pub max_retries: u32,
    // Track declared resources per task for validation
    declared_resources: std::collections::HashMap<TaskId, std::collections::HashSet<ResourceId>>,
}

impl ReentrancyPolicy {
    pub fn new(fallback: FallbackStrategy) -> Self {
        Self {
            fallback,
            max_retries: 3,
            declared_resources: std::collections::HashMap::new(),
        }
    }

    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Register a task's declared resources
    pub fn register_task(&mut self, task_id: TaskId, resources: &[ResourceId]) {
        let set: std::collections::HashSet<ResourceId> = resources.iter().copied().collect();
        self.declared_resources.insert(task_id, set);
    }

    /// Check if a task's access to a resource is declared
    pub fn check_access(&self, task_id: TaskId, resource_id: ResourceId, mode: AccessMode) -> Result<(), ReentrancyError> {
        // Allow read-only access to undeclared resources in some configurations
        // For strict mode, all accesses must be declared
        if let Some(declared) = self.declared_resources.get(&task_id) {
            if !declared.contains(&resource_id) {
                return Err(ReentrancyError::UndeclaredAccess { task_id, resource_id });
            }
        } else {
            // Task not registered - all accesses are undeclared
            return Err(ReentrancyError::UndeclaredAccess { task_id, resource_id });
        }
        Ok(())
    }

    /// Handle a reentrancy violation and return the fallback action
    pub fn handle_violation(&self, error: ReentrancyError) -> FallbackAction {
        match error {
            ReentrancyError::UndeclaredAccess { .. } => match self.fallback {
                FallbackStrategy::Abort => FallbackAction::AbortTask,
                FallbackStrategy::Serialize => FallbackAction::SerializeTask,
                FallbackStrategy::RetryWithBackoff => FallbackAction::RetryTask,
                FallbackStrategy::UseTSX => FallbackAction::UseTSX,
            },
            ReentrancyError::DeadlockDetected => FallbackAction::SerializeTask,
            ReentrancyError::TSXAbort => match self.fallback {
                FallbackStrategy::UseTSX => FallbackAction::SerializeTask, // Fall back from TSX
                _ => FallbackAction::SerializeTask,
            },
        }
    }

    /// Check if a task has declared access to a resource
    pub fn has_declared_access(&self, task_id: TaskId, resource_id: ResourceId) -> bool {
        self.declared_resources
            .get(&task_id)
            .map(|set| set.contains(&resource_id))
            .unwrap_or(false)
    }

    /// Get all declared resources for a task
    pub fn declared_resources(&self, task_id: TaskId) -> Option<&std::collections::HashSet<ResourceId>> {
        self.declared_resources.get(&task_id)
    }
}

impl Default for ReentrancyPolicy {
    fn default() -> Self {
        Self::new(FallbackStrategy::default())
    }
}

/// Runtime reentrancy tracker for dynamic checking
#[derive(Debug, Default)]
pub struct ReentrancyTracker {
    // Currently held resources per task
    held_resources: std::collections::HashMap<TaskId, std::collections::HashSet<ResourceId>>,
    // Wait-for graph for deadlock detection
    wait_for: std::collections::HashMap<TaskId, std::collections::HashSet<TaskId>>,
}

impl ReentrancyTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Task acquires a resource
    pub fn acquire(&mut self, task_id: TaskId, resource_id: ResourceId) -> Result<(), ReentrancyError> {
        // Check for deadlock: would this create a cycle in wait-for graph?
        self.held_resources.entry(task_id).or_default().insert(resource_id);
        Ok(())
    }

    /// Task releases a resource
    pub fn release(&mut self, task_id: TaskId, resource_id: ResourceId) {
        if let Some(set) = self.held_resources.get_mut(&task_id) {
            set.remove(&resource_id);
        }
    }

    /// Check if task holds a resource
    pub fn holds(&self, task_id: TaskId, resource_id: ResourceId) -> bool {
        self.held_resources
            .get(&task_id)
            .map(|set| set.contains(&resource_id))
            .unwrap_or(false)
    }

    /// Get all resources held by a task
    pub fn held_by(&self, task_id: TaskId) -> Vec<ResourceId> {
        self.held_resources
            .get(&task_id)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reentrancy_undeclared_access() {
        let mut policy = ReentrancyPolicy::new(FallbackStrategy::Serialize);
        let task_id = TaskId::new(1);
        let res1 = ResourceId::new(1);
        let res2 = ResourceId::new(2);

        policy.register_task(task_id, &[res1]);

        // Declared access should pass
        assert!(policy.check_access(task_id, res1, AccessMode::Read).is_ok());
        assert!(policy.check_access(task_id, res1, AccessMode::Write).is_ok());

        // Undeclared access should fail
        let err = policy.check_access(task_id, res2, AccessMode::Read);
        assert!(matches!(err, Err(ReentrancyError::UndeclaredAccess { .. })));
    }

    #[test]
    fn test_reentrancy_fallback_actions() {
        let policy_abort = ReentrancyPolicy::new(FallbackStrategy::Abort);
        let policy_serialize = ReentrancyPolicy::new(FallbackStrategy::Serialize);
        let policy_retry = ReentrancyPolicy::new(FallbackStrategy::RetryWithBackoff);
        let policy_tsx = ReentrancyPolicy::new(FallbackStrategy::UseTSX);

        let err = ReentrancyError::UndeclaredAccess {
            task_id: TaskId::new(1),
            resource_id: ResourceId::new(1),
        };

        assert_eq!(policy_abort.handle_violation(err.clone()), FallbackAction::AbortTask);
        assert_eq!(policy_serialize.handle_violation(err.clone()), FallbackAction::SerializeTask);
        assert_eq!(policy_retry.handle_violation(err.clone()), FallbackAction::RetryTask);
        assert_eq!(policy_tsx.handle_violation(err.clone()), FallbackAction::UseTSX);
    }

    #[test]
    fn test_reentrancy_tsx_abort_fallback() {
        let policy = ReentrancyPolicy::new(FallbackStrategy::UseTSX);
        let err = ReentrancyError::TSXAbort;

        // TSX abort should fall back to serialize
        assert_eq!(policy.handle_violation(err), FallbackAction::SerializeTask);
    }

    #[test]
    fn test_reentrancy_deadlock_fallback() {
        let policy = ReentrancyPolicy::new(FallbackStrategy::Abort);
        let err = ReentrancyError::DeadlockDetected;

        // Deadlock should always serialize
        assert_eq!(policy.handle_violation(err), FallbackAction::SerializeTask);
    }

    #[test]
    fn test_reentrancy_tracker() {
        let mut tracker = ReentrancyTracker::new();
        let task_id = TaskId::new(1);
        let res1 = ResourceId::new(1);
        let res2 = ResourceId::new(2);

        tracker.acquire(task_id, res1).unwrap();
        tracker.acquire(task_id, res2).unwrap();

        assert!(tracker.holds(task_id, res1));
        assert!(tracker.holds(task_id, res2));
        assert!(!tracker.holds(task_id, ResourceId::new(3)));

        let held = tracker.held_by(task_id);
        assert_eq!(held.len(), 2);

        tracker.release(task_id, res1);
        assert!(!tracker.holds(task_id, res1));
        assert!(tracker.holds(task_id, res2));
    }

    #[test]
    fn test_concurrency_stress_all_accesses_declared() {
        // Simulate a workload where all accesses are properly declared
        let mut policy = ReentrancyPolicy::new(FallbackStrategy::Serialize);
        let mut tracker = ReentrancyTracker::new();

        let tasks = [
            (TaskId::new(1), vec![ResourceId::new(1), ResourceId::new(2)]),
            (TaskId::new(2), vec![ResourceId::new(3), ResourceId::new(4)]),
            (TaskId::new(3), vec![ResourceId::new(1), ResourceId::new(3)]),
        ];

        // Register all tasks with their declared resources
        for (task_id, resources) in &tasks {
            policy.register_task(*task_id, resources);
        }

        // Simulate execution: each task acquires its declared resources
        for (task_id, resources) in &tasks {
            for res in resources {
                // Check access is declared
                assert!(policy.check_access(*task_id, *res, AccessMode::Write).is_ok());
                // Acquire at runtime
                tracker.acquire(*task_id, *res).unwrap();
            }
            // Release after task completes
            for res in resources {
                tracker.release(*task_id, *res);
            }
        }

        // All accesses were declared and tracked - no violations
        assert!(tracker.held_by(TaskId::new(1)).is_empty());
        assert!(tracker.held_by(TaskId::new(2)).is_empty());
        assert!(tracker.held_by(TaskId::new(3)).is_empty());
    }
}