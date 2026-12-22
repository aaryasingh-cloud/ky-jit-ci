// Resource Footprint Model for DORADD
// Declared read/write footprints for deterministic scheduling

use std::collections::HashMap;

/// Unique identifier for a resource
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ResourceId(pub u64);

impl ResourceId {
    pub fn new(id: u64) -> Self {
        Self(id)
    }
}

/// Memory region descriptor for bounded resources
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub base: u64,
    pub size: usize,
}

impl Region {
    pub fn new(base: u64, size: usize) -> Self {
        Self { base, size }
    }

    pub fn contains(&self, addr: u64) -> bool {
        addr >= self.base && addr < self.base.saturating_add(self.size as u64)
    }

    pub fn overlaps(&self, other: &Region) -> bool {
        self.base < other.base.saturating_add(other.size as u64)
            && other.base < self.base.saturating_add(self.size as u64)
    }
}

/// Access mode for resource declarations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessMode {
    Read,
    Write,
    ReadWrite,
}

impl AccessMode {
    pub fn is_read(&self) -> bool {
        matches!(self, AccessMode::Read | AccessMode::ReadWrite)
    }

    pub fn is_write(&self) -> bool {
        matches!(self, AccessMode::Write | AccessMode::ReadWrite)
    }

    pub fn conflicts_with(&self, other: &AccessMode) -> bool {
        self.is_write() && other.is_write() || self.is_write() && other.is_read() || self.is_read() && other.is_write()
    }
}

/// A single resource declaration with access mode and optional region/size bounds
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceDeclaration {
    pub resource_id: ResourceId,
    pub mode: AccessMode,
    pub region: Option<Region>,
    pub size: Option<usize>,
}

impl ResourceDeclaration {
    pub fn new(resource_id: ResourceId, mode: AccessMode) -> Self {
        Self {
            resource_id,
            mode,
            region: None,
            size: None,
        }
    }

    pub fn with_region(mut self, region: Region) -> Self {
        self.region = Some(region);
        self
    }

    pub fn with_size(mut self, size: usize) -> Self {
        self.size = Some(size);
        self
    }

    pub fn conflicts_with(&self, other: &ResourceDeclaration) -> bool {
        if self.resource_id != other.resource_id {
            return false;
        }
        self.mode.conflicts_with(&other.mode)
    }
}

/// Complete resource footprint for a task: declared reads and writes
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResourceFootprint {
    pub reads: Vec<ResourceDeclaration>,
    pub writes: Vec<ResourceDeclaration>,
}

impl ResourceFootprint {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_read(&mut self, decl: ResourceDeclaration) {
        self.reads.push(decl);
    }

    pub fn add_write(&mut self, decl: ResourceDeclaration) {
        self.writes.push(decl);
    }

    pub fn all_declarations(&self) -> impl Iterator<Item = &ResourceDeclaration> {
        self.reads.iter().chain(self.writes.iter())
    }

    /// Check if this footprint conflicts with another
    pub fn conflicts_with(&self, other: &ResourceFootprint) -> bool {
        for a in self.all_declarations() {
            for b in other.all_declarations() {
                if a.conflicts_with(b) {
                    return true;
                }
            }
        }
        false
    }

    /// Get all unique resource IDs accessed
    pub fn resource_ids(&self) -> Vec<ResourceId> {
        let mut ids: Vec<ResourceId> = self.all_declarations().map(|d| d.resource_id).collect();
        ids.sort();
        ids.dedup();
        ids
    }
}

/// Registry for mapping resource names to IDs
#[derive(Debug, Default)]
pub struct ResourceRegistry {
    name_to_id: HashMap<String, ResourceId>,
    next_id: u64,
}

impl ResourceRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_create(&mut self, name: &str) -> ResourceId {
        if let Some(id) = self.name_to_id.get(name) {
            *id
        } else {
            let id = ResourceId::new(self.next_id);
            self.next_id += 1;
            self.name_to_id.insert(name.to_string(), id);
            id
        }
    }

    pub fn get(&self, name: &str) -> Option<ResourceId> {
        self.name_to_id.get(name).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resource_footprint() {
        let mut footprint = ResourceFootprint::new();
        let res1 = ResourceId::new(1);
        let res2 = ResourceId::new(2);

        footprint.add_read(ResourceDeclaration::new(res1, AccessMode::Read));
        footprint.add_write(ResourceDeclaration::new(res2, AccessMode::Write));

        assert_eq!(footprint.reads.len(), 1);
        assert_eq!(footprint.writes.len(), 1);
        assert_eq!(footprint.resource_ids().len(), 2);
    }

    #[test]
    fn test_resource_conflict_detection() {
        let res = ResourceId::new(1);
        let mut fp1 = ResourceFootprint::new();
        let mut fp2 = ResourceFootprint::new();

        fp1.add_read(ResourceDeclaration::new(res, AccessMode::Read));
        fp2.add_write(ResourceDeclaration::new(res, AccessMode::Write));

        assert!(fp1.conflicts_with(&fp2));
        assert!(fp2.conflicts_with(&fp1));
    }

    #[test]
    fn test_no_conflict_different_resources() {
        let mut fp1 = ResourceFootprint::new();
        let mut fp2 = ResourceFootprint::new();

        fp1.add_read(ResourceDeclaration::new(ResourceId::new(1), AccessMode::Read));
        fp2.add_write(ResourceDeclaration::new(ResourceId::new(2), AccessMode::Write));

        assert!(!fp1.conflicts_with(&fp2));
    }

    #[test]
    fn test_access_mode_conflicts() {
        assert!(AccessMode::Write.conflicts_with(&AccessMode::Write));
        assert!(AccessMode::Write.conflicts_with(&AccessMode::Read));
        assert!(AccessMode::Read.conflicts_with(&AccessMode::Write));
        assert!(!AccessMode::Read.conflicts_with(&AccessMode::Read));
        assert!(AccessMode::ReadWrite.conflicts_with(&AccessMode::Read));
        assert!(AccessMode::ReadWrite.conflicts_with(&AccessMode::Write));
    }

    #[test]
    fn test_region_overlap() {
        let r1 = Region::new(0x1000, 0x100);
        let r2 = Region::new(0x1080, 0x100);
        let r3 = Region::new(0x2000, 0x100);

        assert!(r1.overlaps(&r2));
        assert!(r2.overlaps(&r1));
        assert!(!r1.overlaps(&r3));
        assert!(r1.contains(0x1050));
        assert!(!r1.contains(0x2000));
    }

    #[test]
    fn test_resource_registry() {
        let mut registry = ResourceRegistry::new();
        let id1 = registry.get_or_create("heap");
        let id2 = registry.get_or_create("stack");
        let id3 = registry.get_or_create("heap");

        assert_eq!(id1, id3);
        assert_ne!(id1, id2);
        assert_eq!(registry.get("heap"), Some(id1));
        assert_eq!(registry.get("unknown"), None);
    }
}