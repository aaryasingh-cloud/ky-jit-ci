// Dependency Graph for DORADD
// Task nodes with resource footprints and dependency edges

use std::collections::{HashMap, HashSet, VecDeque};
use crate::doradd::resources::{ResourceFootprint, ResourceId, AccessMode};

/// Unique identifier for a task
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TaskId(pub u64);

impl TaskId {
    pub fn new(id: u64) -> Self {
        Self(id)
    }
}

/// Type of dependency edge between tasks
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeType {
    /// Data dependency: task B consumes data produced by task A
    DataDependency,
    /// Resource conflict: tasks access conflicting resources
    ResourceConflict,
    /// Explicit ordering constraint
    Ordering,
}

/// A task node in the dependency graph
#[derive(Debug, Clone)]
pub struct TaskNode {
    pub task_id: TaskId,
    pub footprint: ResourceFootprint,
    pub priority: u32,
    pub estimated_duration_ns: u64,
}

impl TaskNode {
    pub fn new(task_id: TaskId, footprint: ResourceFootprint) -> Self {
        Self {
            task_id,
            footprint,
            priority: 0,
            estimated_duration_ns: 0,
        }
    }

    pub fn with_priority(mut self, priority: u32) -> Self {
        self.priority = priority;
        self
    }

    pub fn with_duration(mut self, duration_ns: u64) -> Self {
        self.estimated_duration_ns = duration_ns;
        self
    }
}

/// A dependency edge between two tasks
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DependencyEdge {
    pub from: TaskId,
    pub to: TaskId,
    pub edge_type: EdgeType,
}

/// Dependency graph for task scheduling
#[derive(Debug, Default)]
pub struct DependencyGraph {
    pub nodes: HashMap<TaskId, TaskNode>,
    pub edges: Vec<DependencyEdge>,
    // Adjacency lists for efficient traversal
    outgoing: HashMap<TaskId, Vec<DependencyEdge>>,
    incoming: HashMap<TaskId, Vec<DependencyEdge>>,
}

impl DependencyGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a task node to the graph
    pub fn add_task(&mut self, task: TaskNode) {
        let task_id = task.task_id;
        self.nodes.insert(task_id, task);
        self.outgoing.entry(task_id).or_default();
        self.incoming.entry(task_id).or_default();
    }

    /// Add a dependency edge between tasks
    pub fn add_dependency(&mut self, from: TaskId, to: TaskId, edge_type: EdgeType) {
        let edge = DependencyEdge { from, to, edge_type };
        self.edges.push(edge);
        self.outgoing.entry(from).or_default().push(edge);
        self.incoming.entry(to).or_default().push(edge);
    }

    /// Get outgoing edges for a task
    pub fn outgoing(&self, task_id: TaskId) -> &[DependencyEdge] {
        self.outgoing.get(&task_id).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Get incoming edges for a task
    pub fn incoming(&self, task_id: TaskId) -> &[DependencyEdge] {
        self.incoming.get(&task_id).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Get all task IDs in topological order (if acyclic)
    pub fn topological_order(&self) -> Result<Vec<TaskId>, CycleError> {
        let mut in_degree: HashMap<TaskId, usize> = HashMap::new();
        let mut queue = VecDeque::new();
        let mut result = Vec::new();

        // Initialize in-degrees
        for task_id in self.nodes.keys() {
            let deg = self.incoming(*task_id).len();
            in_degree.insert(*task_id, deg);
            if deg == 0 {
                queue.push_back(*task_id);
            }
        }

        while let Some(task_id) = queue.pop_front() {
            result.push(task_id);
            for edge in self.outgoing(task_id) {
                let deg = in_degree.get_mut(&edge.to).unwrap();
                *deg -= 1;
                if *deg == 0 {
                    queue.push_back(edge.to);
                }
            }
        }

        if result.len() != self.nodes.len() {
            return Err(CycleError);
        }

        Ok(result)
    }

    /// Detect cycles in the graph
    pub fn has_cycle(&self) -> bool {
        self.topological_order().is_err()
    }

    /// Find all resource conflicts between tasks and add ResourceConflict edges
    pub fn compute_resource_conflicts(&mut self) {
        let task_ids: Vec<TaskId> = self.nodes.keys().copied().collect();
        for i in 0..task_ids.len() {
            for j in (i + 1)..task_ids.len() {
                let a = task_ids[i];
                let b = task_ids[j];
                let node_a = &self.nodes[&a];
                let node_b = &self.nodes[&b];
                if node_a.footprint.conflicts_with(&node_b.footprint) {
                    // Add bidirectional conflict edges
                    self.add_dependency(a, b, EdgeType::ResourceConflict);
                    self.add_dependency(b, a, EdgeType::ResourceConflict);
                }
            }
        }
    }

    /// Get all tasks that have no incoming dependencies (ready to run)
    pub fn ready_tasks(&self, completed: &HashSet<TaskId>) -> Vec<TaskId> {
        self.nodes
            .keys()
            .filter(|&&id| {
                !completed.contains(&id)
                    && self.incoming(id).iter().all(|e| completed.contains(&e.from))
            })
            .copied()
            .collect()
    }
}

/// Error indicating a cycle was detected in the dependency graph
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CycleError;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dependency_graph() {
        let mut graph = DependencyGraph::new();
        let t1 = TaskId::new(1);
        let t2 = TaskId::new(2);
        let t3 = TaskId::new(3);

        graph.add_task(TaskNode::new(t1, ResourceFootprint::new()));
        graph.add_task(TaskNode::new(t2, ResourceFootprint::new()));
        graph.add_task(TaskNode::new(t3, ResourceFootprint::new()));

        graph.add_dependency(t1, t2, EdgeType::DataDependency);
        graph.add_dependency(t2, t3, EdgeType::DataDependency);

        let order = graph.topological_order().unwrap();
        assert_eq!(order, vec![t1, t2, t3]);
    }

    #[test]
    fn test_cycle_detection() {
        let mut graph = DependencyGraph::new();
        let t1 = TaskId::new(1);
        let t2 = TaskId::new(2);

        graph.add_task(TaskNode::new(t1, ResourceFootprint::new()));
        graph.add_task(TaskNode::new(t2, ResourceFootprint::new()));

        graph.add_dependency(t1, t2, EdgeType::DataDependency);
        graph.add_dependency(t2, t1, EdgeType::DataDependency);

        assert!(graph.has_cycle());
        assert!(graph.topological_order().is_err());
    }

    #[test]
    fn test_resource_conflict_edges() {
        let mut graph = DependencyGraph::new();
        let t1 = TaskId::new(1);
        let t2 = TaskId::new(2);
        let res = ResourceId::new(1);

        let mut fp1 = ResourceFootprint::new();
        fp1.add_write(ResourceDeclaration::new(res, AccessMode::Write));

        let mut fp2 = ResourceFootprint::new();
        fp2.add_read(ResourceDeclaration::new(res, AccessMode::Read));

        graph.add_task(TaskNode::new(t1, fp1));
        graph.add_task(TaskNode::new(t2, fp2));

        graph.compute_resource_conflicts();

        // Should have added conflict edges in both directions
        let conflicts: Vec<_> = graph.edges.iter()
            .filter(|e| e.edge_type == EdgeType::ResourceConflict)
            .collect();
        assert_eq!(conflicts.len(), 2);
    }

    #[test]
    fn test_ready_tasks() {
        let mut graph = DependencyGraph::new();
        let t1 = TaskId::new(1);
        let t2 = TaskId::new(2);
        let t3 = TaskId::new(3);

        graph.add_task(TaskNode::new(t1, ResourceFootprint::new()));
        graph.add_task(TaskNode::new(t2, ResourceFootprint::new()));
        graph.add_task(TaskNode::new(t3, ResourceFootprint::new()));

        graph.add_dependency(t1, t2, EdgeType::DataDependency);
        graph.add_dependency(t1, t3, EdgeType::DataDependency);

        let mut completed = HashSet::new();
        let ready = graph.ready_tasks(&completed);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0], t1);

        completed.insert(t1);
        let ready = graph.ready_tasks(&completed);
        assert_eq!(ready.len(), 2);
    }

    // Need to import ResourceDeclaration for the test
    use crate::doradd::resources::ResourceDeclaration;
}