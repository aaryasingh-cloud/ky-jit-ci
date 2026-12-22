// Deterministic Scheduler for DORADD
// Serializes conflicts, dispatches independent tasks

use std::collections::{HashMap, HashSet, BinaryHeap};
use std::cmp::Ordering;
use crate::doradd::resources::{ResourceFootprint, ResourceId, AccessMode};
use crate::doradd::graph::{DependencyGraph, TaskNode, TaskId, EdgeType};

/// Configuration for the deterministic scheduler
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub max_parallelism: usize,
    pub serialize_conflicts: bool,
    pub dispatch_independent: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_parallelism: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1),
            serialize_conflicts: true,
            dispatch_independent: true,
        }
    }
}

/// A scheduled task with timing and thread assignment
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledTask {
    pub task_id: TaskId,
    pub start_time_ns: u64,
    pub end_time_ns: u64,
    pub thread_id: usize,
}

impl ScheduledTask {
    pub fn duration_ns(&self) -> u64 {
        self.end_time_ns.saturating_sub(self.start_time_ns)
    }
}

/// Result of scheduling
#[derive(Debug, Clone)]
pub struct ScheduleResult {
    pub schedule: Vec<ScheduledTask>,
    pub conflicts_resolved: usize,
    pub independent_dispatched: usize,
}

/// Errors that can occur during scheduling
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerError {
    CycleDetected,
    TaskNotFound(TaskId),
    InvalidConfig(String),
}

/// Priority queue entry for ready tasks
#[derive(Debug, Clone)]
struct ReadyTask {
    task_id: TaskId,
    priority: u32,
    estimated_duration: u64,
}

impl PartialEq for ReadyTask {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.estimated_duration == other.estimated_duration
    }
}

impl Eq for ReadyTask {}

impl PartialOrd for ReadyTask {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ReadyTask {
    fn cmp(&self, other: &Self) -> Ordering {
        // Higher priority first, then shorter duration first
        // BinaryHeap is a max-heap, so we want higher priority to be "larger"
        self.priority.cmp(&other.priority)
            .then_with(|| other.estimated_duration.cmp(&self.estimated_duration))
    }
}

/// Deterministic scheduler that serializes conflicts and dispatches independent tasks
#[derive(Debug)]
pub struct DeterministicScheduler {
    pub config: SchedulerConfig,
    pub graph: DependencyGraph,
    next_task_id: u64,
}

impl DeterministicScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            graph: DependencyGraph::new(),
            next_task_id: 1,
        }
    }

    /// Add a task to the scheduler
    pub fn add_task(&mut self, task: TaskNode) -> Result<(), SchedulerError> {
        if self.graph.nodes.contains_key(&task.task_id) {
            return Err(SchedulerError::TaskNotFound(task.task_id));
        }
        self.graph.add_task(task);
        Ok(())
    }

    /// Add a dependency between tasks
    pub fn add_dependency(&mut self, from: TaskId, to: TaskId, edge_type: EdgeType) {
        self.graph.add_dependency(from, to, edge_type);
    }

    /// Compute resource conflicts without adding edges (returns count of conflicting pairs)
    pub fn compute_conflicts(&self) -> usize {
        let task_ids: Vec<TaskId> = self.graph.nodes.keys().copied().collect();
        let mut count = 0;
        for i in 0..task_ids.len() {
            for j in (i + 1)..task_ids.len() {
                let a = task_ids[i];
                let b = task_ids[j];
                let node_a = &self.graph.nodes[&a];
                let node_b = &self.graph.nodes[&b];
                if node_a.footprint.conflicts_with(&node_b.footprint) {
                    count += 1;
                }
            }
        }
        count
    }

    /// Check if two tasks have conflicting resource access
    fn tasks_conflict(&self, task_a: TaskId, task_b: TaskId) -> bool {
        let node_a = &self.graph.nodes[&task_a];
        let node_b = &self.graph.nodes[&task_b];
        node_a.footprint.conflicts_with(&node_b.footprint)
    }

    /// Run the scheduler and produce a schedule
    pub fn schedule(&mut self) -> Result<ScheduleResult, SchedulerError> {
        // Check for cycles in the dependency graph (excluding resource conflicts)
        if self.graph.has_cycle() {
            return Err(SchedulerError::CycleDetected);
        }

        let conflicts_resolved = if self.config.serialize_conflicts {
            self.compute_conflicts()
        } else {
            0
        };

        let mut schedule = Vec::new();
        let mut completed = HashSet::new();
        let mut thread_available_time = vec![0u64; self.config.max_parallelism];
        // Track running tasks: (task_id, end_time_ns)
        let mut running_tasks: Vec<(TaskId, u64)> = Vec::new();
        let mut independent_dispatched = 0;
        let mut current_time = 0u64;

        // Priority queue of ready tasks
        let mut ready_queue = BinaryHeap::new();

        // Initialize ready queue with tasks that have no dependencies
        for task_id in self.graph.ready_tasks(&completed) {
            let node = &self.graph.nodes[&task_id];
            ready_queue.push(ReadyTask {
                task_id,
                priority: node.priority,
                estimated_duration: node.estimated_duration_ns,
            });
        }

        while !ready_queue.is_empty() || completed.len() < self.graph.nodes.len() {
            // Remove completed running tasks
            running_tasks.retain(|(_, end_time)| *end_time > current_time);

            // Collect all tasks that can run now (dependencies satisfied)
            let mut runnable = Vec::new();
            let mut deferred = Vec::new();
            while let Some(rt) = ready_queue.pop() {
                let deps_satisfied = self.graph.incoming(rt.task_id).iter()
                    .all(|e| completed.contains(&e.from));
                if deps_satisfied {
                    runnable.push(rt);
                } else {
                    deferred.push(rt);
                }
            }
            // Put deferred tasks back
            for rt in deferred {
                ready_queue.push(rt);
            }

            // Try to schedule runnable tasks
            let mut any_scheduled = false;
            let mut remaining_runnable = runnable;

            for rt in remaining_runnable.drain(..) {
                if running_tasks.len() >= self.config.max_parallelism {
                    // No more threads available, put back in queue
                    ready_queue.push(rt);
                    continue;
                }

                // Check if this task conflicts with any currently running task
                let mut has_conflict = false;
                if self.config.serialize_conflicts {
                    for (running_task_id, _) in &running_tasks {
                        if self.tasks_conflict(rt.task_id, *running_task_id) {
                            has_conflict = true;
                            break;
                        }
                    }
                }

                if has_conflict {
                    // Conflict detected - defer this task to run later (serialized)
                    ready_queue.push(rt);
                } else {
                    // No conflict, schedule it on the earliest available thread
                    let (assigned_thread, &thread_time) = thread_available_time
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, &t)| t)
                        .unwrap();

                    // Task starts at max(current_time, thread_time)
                    let start = current_time.max(thread_time);
                    let node = &self.graph.nodes[&rt.task_id];
                    let duration = node.estimated_duration_ns.max(1);
                    let end = start + duration;

                    schedule.push(ScheduledTask {
                        task_id: rt.task_id,
                        start_time_ns: start,
                        end_time_ns: end,
                        thread_id: assigned_thread,
                    });

                    thread_available_time[assigned_thread] = end;
                    running_tasks.push((rt.task_id, end));
                    completed.insert(rt.task_id);
                    independent_dispatched += 1;
                    any_scheduled = true;
                }
            }

            if any_scheduled {
                // Add newly ready tasks to queue
                for task_id in self.graph.ready_tasks(&completed) {
                    if !completed.contains(&task_id) && !ready_queue.iter().any(|rt| rt.task_id == task_id) {
                        let node = &self.graph.nodes[&task_id];
                        ready_queue.push(ReadyTask {
                            task_id,
                            priority: node.priority,
                            estimated_duration: node.estimated_duration_ns,
                        });
                    }
                }

                // Advance current_time to the earliest thread availability or task completion
                let next_thread_time = thread_available_time.iter().min().copied().unwrap_or(current_time);
                let next_task_completion = running_tasks.iter().map(|(_, end)| *end).min().unwrap_or(u64::MAX);
                current_time = next_thread_time.min(next_task_completion);
                if current_time == 0 {
                    current_time = next_task_completion;
                }
                continue;
            }

            // No tasks could be scheduled (all conflicted or no runnable tasks)
            // Advance time to next event
            let next_thread_time = thread_available_time.iter().min().copied().unwrap_or(current_time);
            let next_task_completion = running_tasks.iter().map(|(_, end)| *end).min().unwrap_or(u64::MAX);
            let next_time = next_thread_time.min(next_task_completion);
            
            let no_runnable = remaining_runnable.is_empty();

            if next_time > current_time && next_time != u64::MAX {
                current_time = next_time;
            } else if no_runnable && !running_tasks.is_empty() {
                // No runnable tasks but some running - advance to next completion
                current_time = next_task_completion;
            } else if no_runnable && running_tasks.is_empty() && !ready_queue.is_empty() {
                // No running tasks, but queued tasks with unsatisfied dependencies
                // This shouldn't happen in a well-formed graph, but avoid infinite loop
                break;
            } else {
                // No progress possible
                break;
            }
        }

        // Sort schedule by start time for deterministic output
        schedule.sort_by_key(|t| (t.start_time_ns, t.thread_id, t.task_id.0));

        Ok(ScheduleResult {
            schedule,
            conflicts_resolved,
            independent_dispatched,
        })
    }

    /// Get the number of tasks in the scheduler
    pub fn task_count(&self) -> usize {
        self.graph.nodes.len()
    }

    /// Get a task by ID
    pub fn get_task(&self, task_id: TaskId) -> Option<&TaskNode> {
        self.graph.nodes.get(&task_id)
    }
}

impl Default for DeterministicScheduler {
    fn default() -> Self {
        Self::new(SchedulerConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doradd::resources::{ResourceFootprint, ResourceDeclaration, ResourceId, AccessMode};

    #[test]
    fn test_scheduler_serializes_conflicts() {
        let mut scheduler = DeterministicScheduler::new(SchedulerConfig {
            max_parallelism: 2,
            serialize_conflicts: true,
            dispatch_independent: true,
        });

        let t1 = TaskId::new(1);
        let t2 = TaskId::new(2);
        let res = ResourceId::new(1);

        let mut fp1 = ResourceFootprint::new();
        fp1.add_write(ResourceDeclaration::new(res, AccessMode::Write));

        let mut fp2 = ResourceFootprint::new();
        fp2.add_write(ResourceDeclaration::new(res, AccessMode::Write));

        scheduler.add_task(TaskNode::new(t1, fp1).with_duration(100)).unwrap();
        scheduler.add_task(TaskNode::new(t2, fp2).with_duration(100)).unwrap();

        let result = scheduler.schedule().unwrap();

        // Both tasks should be serialized (not run in parallel)
        assert_eq!(result.schedule.len(), 2);
        assert!(result.conflicts_resolved > 0);

        // Check they don't overlap in time
        let task1 = &result.schedule[0];
        let task2 = &result.schedule[1];
        assert!(task1.end_time_ns <= task2.start_time_ns || task2.end_time_ns <= task1.start_time_ns);
    }

    #[test]
    fn test_scheduler_dispatches_independent() {
        let mut scheduler = DeterministicScheduler::new(SchedulerConfig {
            max_parallelism: 2,
            serialize_conflicts: true,
            dispatch_independent: true,
        });

        let t1 = TaskId::new(1);
        let t2 = TaskId::new(2);
        let t3 = TaskId::new(3);

        // t1 and t2 are independent, t3 depends on both
        let mut fp1 = ResourceFootprint::new();
        fp1.add_write(ResourceDeclaration::new(ResourceId::new(1), AccessMode::Write));

        let mut fp2 = ResourceFootprint::new();
        fp2.add_write(ResourceDeclaration::new(ResourceId::new(2), AccessMode::Write));

        let mut fp3 = ResourceFootprint::new();
        fp3.add_read(ResourceDeclaration::new(ResourceId::new(1), AccessMode::Read));
        fp3.add_read(ResourceDeclaration::new(ResourceId::new(2), AccessMode::Read));

        scheduler.add_task(TaskNode::new(t1, fp1).with_duration(100)).unwrap();
        scheduler.add_task(TaskNode::new(t2, fp2).with_duration(100)).unwrap();
        scheduler.add_task(TaskNode::new(t3, fp3).with_duration(50)).unwrap();

        scheduler.add_dependency(t1, t3, EdgeType::DataDependency);
        scheduler.add_dependency(t2, t3, EdgeType::DataDependency);

        let result = scheduler.schedule().unwrap();

        assert_eq!(result.schedule.len(), 3);
        assert!(result.independent_dispatched >= 2);

        // t1 and t2 should run in parallel (different threads)
        let t1_sched = result.schedule.iter().find(|s| s.task_id == t1).unwrap();
        let t2_sched = result.schedule.iter().find(|s| s.task_id == t2).unwrap();
        let t3_sched = result.schedule.iter().find(|s| s.task_id == t3).unwrap();

        // t1 and t2 should overlap (run in parallel)
        assert!(t1_sched.start_time_ns < t2_sched.end_time_ns && t2_sched.start_time_ns < t1_sched.end_time_ns);
        // t3 should start after both complete
        assert!(t3_sched.start_time_ns >= t1_sched.end_time_ns);
        assert!(t3_sched.start_time_ns >= t2_sched.end_time_ns);
    }

    #[test]
    fn test_scheduler_priority() {
        let mut scheduler = DeterministicScheduler::new(SchedulerConfig {
            max_parallelism: 1,
            serialize_conflicts: true,
            dispatch_independent: true,
        });

        let t1 = TaskId::new(1);
        let t2 = TaskId::new(2);

        scheduler.add_task(TaskNode::new(t1, ResourceFootprint::new())
            .with_priority(10).with_duration(100)).unwrap();
        scheduler.add_task(TaskNode::new(t2, ResourceFootprint::new())
            .with_priority(5).with_duration(100)).unwrap();

        let result = scheduler.schedule().unwrap();

        // Higher priority task should run first
        assert_eq!(result.schedule[0].task_id, t1);
        assert_eq!(result.schedule[1].task_id, t2);
    }

    #[test]
    fn test_scheduler_cycle_detection() {
        let mut scheduler = DeterministicScheduler::new(SchedulerConfig::default());

        let t1 = TaskId::new(1);
        let t2 = TaskId::new(2);

        scheduler.add_task(TaskNode::new(t1, ResourceFootprint::new())).unwrap();
        scheduler.add_task(TaskNode::new(t2, ResourceFootprint::new())).unwrap();

        scheduler.add_dependency(t1, t2, EdgeType::DataDependency);
        scheduler.add_dependency(t2, t1, EdgeType::DataDependency);

        let result = scheduler.schedule();
        assert!(matches!(result, Err(SchedulerError::CycleDetected)));
    }

    #[test]
    fn test_schedule_result_fields() {
        let mut scheduler = DeterministicScheduler::new(SchedulerConfig::default());
        let t1 = TaskId::new(1);

        scheduler.add_task(TaskNode::new(t1, ResourceFootprint::new()).with_duration(100)).unwrap();

        let result = scheduler.schedule().unwrap();

        assert_eq!(result.schedule.len(), 1);
        assert_eq!(result.schedule[0].task_id, t1);
        assert_eq!(result.schedule[0].duration_ns(), 100);
    }
}