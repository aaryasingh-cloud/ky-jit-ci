// JX-IR Region Container — Phase 3
// Bump-pointer arena for all IR nodes. No individual allocations during compilation.

use std::alloc::{alloc, dealloc, Layout};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Global arena statistics
static ARENA_BYTES_ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static ARENA_COUNT: AtomicUsize = AtomicUsize::new(0);

/// A memory region for bump-pointer allocation
pub struct Region {
    /// Current chunk being allocated from
    current: Chunk,
    /// Previous chunks (for reset)
    chunks: Vec<Chunk>,
    /// Total bytes allocated in this region
    bytes_allocated: usize,
}

struct Chunk {
    ptr: NonNull<u8>,
    layout: Layout,
    offset: usize,
}

impl Region {
    /// Create a new region with default chunk size (64KB)
    pub fn new() -> Self {
        ARENA_COUNT.fetch_add(1, Ordering::Relaxed);
        let chunk = Chunk::new(64 * 1024);
        Self {
            current: chunk,
            chunks: Vec::new(),
            bytes_allocated: 0,
        }
    }

    /// Create a new region with custom initial chunk size
    pub fn with_capacity(capacity: usize) -> Self {
        ARENA_COUNT.fetch_add(1, Ordering::Relaxed);
        let chunk = Chunk::new(capacity);
        Self {
            current: chunk,
            chunks: Vec::new(),
            bytes_allocated: 0,
        }
    }

    /// Allocate `size` bytes with `align` alignment
    pub fn alloc(&mut self, size: usize, align: usize) -> *mut u8 {
        let ptr = self.current.alloc(size, align);
        if ptr.is_null() {
            // Current chunk full, allocate new one
            self.chunks.push(std::mem::replace(&mut self.current, Chunk::new(size.max(64 * 1024))));
            let ptr = self.current.alloc(size, align);
            self.bytes_allocated += size;
            ptr
        } else {
            self.bytes_allocated += size;
            ptr
        }
    }

    /// Allocate a typed value
    pub fn alloc_t<T>(&mut self, value: T) -> *mut T {
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        let ptr = self.alloc(size, align) as *mut T;
        unsafe { ptr.write(value); }
        ptr
    }

    /// Allocate a string in the region. Returns a pointer to the UTF-8 bytes.
    /// The string is not null-terminated; use `alloc_str_nul` if a NUL terminator is needed.
    pub fn alloc_str(&mut self, s: &str) -> *mut u8 {
        let bytes = s.as_bytes();
        let ptr = self.alloc(bytes.len(), 1) as *mut u8;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()); }
        ptr
    }

    /// Allocate a null-terminated string in the region. Returns a pointer to the bytes including the trailing NUL.
    pub fn alloc_str_nul(&mut self, s: &str) -> *mut u8 {
        let bytes = s.as_bytes();
        let size = bytes.len() + 1;
        let ptr = self.alloc(size, 1) as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            ptr.add(bytes.len()).write(0u8);
        }
        ptr
    }

    /// Allocate a slice of values
    pub fn alloc_slice<T: Copy>(&mut self, values: &[T]) -> *mut T {
        let size = std::mem::size_of_val(values);
        let align = std::mem::align_of::<T>();
        let ptr = self.alloc(size, align) as *mut T;
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), ptr, values.len()); }
        ptr
    }

    /// Allocate a zeroed slice
    pub fn alloc_zeroed_slice<T>(&mut self, len: usize) -> *mut T
    where
        T: Default + Copy,
    {
        let size = std::mem::size_of::<T>() * len;
        let align = std::mem::align_of::<T>();
        let ptr = self.alloc(size, align) as *mut T;
        unsafe { std::ptr::write_bytes(ptr, 0, len); }
        ptr
    }

    /// Reset the region - all allocations become invalid
    /// O(1) - just resets pointers, no deallocation.
    /// Chunks are retained for reuse to avoid re-allocation on subsequent compilations.
    pub fn reset(&mut self) {
        // Move current chunk to the chunk pool if it has any data
        if self.current.offset > 0 {
            self.chunks.push(std::mem::replace(&mut self.current, Chunk::new(64 * 1024)));
        }
        // Reset all chunks (including current) for reuse
        for chunk in &mut self.chunks {
            chunk.offset = 0;
        }
        self.current.offset = 0;
        self.bytes_allocated = 0;
    }

    /// Get total bytes allocated (including freed chunks)
    pub fn bytes_allocated(&self) -> usize {
        self.bytes_allocated
    }

    /// Get number of chunks
    pub fn chunk_count(&self) -> usize {
        self.chunks.len() + 1
    }
}

impl Chunk {
    fn new(min_size: usize) -> Self {
        let size = min_size.max(64 * 1024).next_power_of_two();
        let layout = Layout::from_size_align(size, 16).expect("valid layout");
        let ptr = unsafe { alloc(layout) };
        let ptr = NonNull::new(ptr).expect("OOM");
        ARENA_BYTES_ALLOCATED.fetch_add(size, Ordering::Relaxed);
        Self { ptr, layout, offset: 0 }
    }

    fn alloc(&mut self, size: usize, align: usize) -> *mut u8 {
        let offset = self.offset;
        let aligned = (offset + align - 1) & !(align - 1);
        let new_offset = aligned + size;
        
        if new_offset > self.layout.size() {
            return std::ptr::null_mut();
        }
        
        self.offset = new_offset;
        unsafe { self.ptr.as_ptr().add(aligned) }
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        ARENA_COUNT.fetch_sub(1, Ordering::Relaxed);
        // Deallocate all chunks
        unsafe { dealloc(self.current.ptr.as_ptr(), self.current.layout); }
        for chunk in &self.chunks {
            unsafe { dealloc(chunk.ptr.as_ptr(), chunk.layout); }
        }
    }
}

/// A typed arena for a specific type T
pub struct TypedArena<T> {
    region: Region,
    _phantom: std::marker::PhantomData<T>,
}

impl<T> TypedArena<T> {
    pub fn new() -> Self {
        Self { region: Region::new(), _phantom: std::marker::PhantomData }
    }

    pub fn alloc(&mut self, value: T) -> &mut T {
        let ptr = self.region.alloc_t(value);
        unsafe { &mut *ptr }
    }

    pub fn alloc_slice(&mut self, values: &[T]) -> &mut [T]
    where
        T: Copy,
    {
        let ptr = self.region.alloc_slice(values);
        unsafe { std::slice::from_raw_parts_mut(ptr, values.len()) }
    }

    pub fn reset(&mut self) {
        self.region.reset();
    }

    pub fn bytes_allocated(&self) -> usize {
        self.region.bytes_allocated()
    }
}

/// Arena-allocated vector (growable array in region)
pub struct ArenaVec<T> {
    ptr: *mut T,
    len: usize,
    cap: usize,
    region: *mut Region,
}

impl<T> ArenaVec<T> {
    pub fn new(region: &mut Region) -> Self {
        Self { ptr: std::ptr::null_mut(), len: 0, cap: 0, region }
    }

    pub fn push(&mut self, value: T) {
        if self.len == self.cap {
            self.grow();
        }
        unsafe { self.ptr.add(self.len).write(value); }
        self.len += 1;
    }

    fn grow(&mut self) {
        let new_cap = if self.cap == 0 { 4 } else { self.cap * 2 };
        let size = std::mem::size_of::<T>() * new_cap;
        let align = std::mem::align_of::<T>();
        let ptr = unsafe { (*self.region).alloc(size, align) as *mut T };
        
        if !self.ptr.is_null() {
            unsafe { std::ptr::copy_nonoverlapping(self.ptr, ptr, self.len); }
        }
        self.ptr = ptr;
        self.cap = new_cap;
    }

    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    /// The region this vector allocates from.
    ///
    /// A rewrite that has to change a vector's *length* (the inliner splices ops
    /// into a block) cannot truncate an `ArenaVec`, so it builds a fresh one over
    /// the same region. The pointer is valid for as long as the region is, which
    /// is the region's own lifetime contract.
    pub fn region_ptr(&self) -> *mut Region {
        self.region
    }
    /// A freshly created `ArenaVec` has a null pointer until the first `push`,
    /// and `slice::from_raw_parts` requires a non-null, aligned pointer — so an
    /// empty vector must hand out an empty slice instead.
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            return &mut [];
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T> std::ops::Index<usize> for ArenaVec<T> {
    type Output = T;
    fn index(&self, i: usize) -> &T { &self.as_slice()[i] }
}

impl<T> std::ops::IndexMut<usize> for ArenaVec<T> {
    fn index_mut(&mut self, i: usize) -> &mut T { &mut self.as_mut_slice()[i] }
}

impl<T> Drop for ArenaVec<T> {
    fn drop(&mut self) {
        // Region owns memory, no need to deallocate
    }
}

/// Global arena statistics for debugging
pub fn arena_stats() -> (usize, usize) {
    (ARENA_BYTES_ALLOCATED.load(Ordering::Relaxed), ARENA_COUNT.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_region_basic() {
        let mut region = Region::new();
        let a = region.alloc_t(42u32);
        let b = region.alloc_t(100u64);
        unsafe { assert_eq!(*a, 42); assert_eq!(*b, 100); }
    }

    #[test]
    fn test_region_slice() {
        let mut region = Region::new();
        let slice = region.alloc_slice(&[1u32, 2, 3, 4, 5]);
        unsafe { assert_eq!(std::slice::from_raw_parts(slice, 5), &[1,2,3,4,5]); }
    }

    #[test]
    fn test_region_reset() {
        let mut region = Region::with_capacity(1024);
        region.alloc_t(1u32);
        region.alloc_t(2u32);
        let before = region.bytes_allocated();
        region.reset();
        // After reset, we can allocate again
        region.alloc_t(3u32);
        // Note: bytes_allocated is not reset to 0 in our impl, but allocations work
    }

    #[test]
    fn test_typed_arena() {
        let mut arena = TypedArena::<u64>::new();
        let aval = {
            let a = arena.alloc(100);
            *a
        };
        let bval = {
            let b = arena.alloc(200);
            *b
        };
        assert_eq!(aval, 100);
        assert_eq!(bval, 200);
    }

    #[test]
    fn test_arena_vec() {
        let mut region = Region::new();
        let mut vec = ArenaVec::new(&mut region);
        vec.push(1);
        vec.push(2);
        vec.push(3);
        assert_eq!(vec.len(), 3);
        assert_eq!(vec[0], 1);
        assert_eq!(vec[2], 3);
        vec[1] = 20;
        assert_eq!(vec[1], 20);
    }

    #[test]
    fn test_arena_vec_growth() {
        let mut region = Region::new();
        let mut vec = ArenaVec::new(&mut region);
        for i in 0..100 {
            vec.push(i);
        }
        assert_eq!(vec.len(), 100);
        assert_eq!(vec[50], 50);
    }

    #[test]
    fn test_alloc_str() {
        let mut region = Region::new();
        let ptr = region.alloc_str("hello");
        unsafe {
            let bytes = std::slice::from_raw_parts(ptr, 5);
            assert_eq!(bytes, b"hello");
        }
    }

    #[test]
    fn test_alloc_str_nul() {
        let mut region = Region::new();
        let ptr = region.alloc_str_nul("hi");
        unsafe {
            let bytes = std::slice::from_raw_parts(ptr, 3);
            assert_eq!(bytes, b"hi\0");
        }
    }

    #[test]
    fn test_alloc_t_non_copy() {
        // alloc_t works for non-Copy types (String is not Copy)
        let mut region = Region::new();
        let s = String::from("non-copy value");
        let ptr = region.alloc_t(s);
        unsafe {
            let owned = std::ptr::read(ptr);
            assert_eq!(owned, "non-copy value");
        }
    }

    #[test]
    fn test_reset_reuses_chunks() {
        let mut region = Region::with_capacity(1024);
        region.alloc_t(1u32);
        region.alloc_t(2u32);
        region.reset();
        let chunks_after_first = region.chunk_count();
        // Second reset with no new allocations should not increase chunk count
        region.reset();
        let chunks_after_second = region.chunk_count();
        assert_eq!(chunks_after_first, chunks_after_second);
        // Allocations work after reset
        region.alloc_t(3u32);
        // bytes_allocated is properly tracked after reset
        assert!(region.bytes_allocated() > 0);
    }

    #[test]
    fn test_bytes_allocated_tracking() {
        let mut region = Region::new();
        region.alloc_t(42u32);
        let after_first = region.bytes_allocated();
        assert!(after_first > 0);
        region.alloc_t(100u64);
        let after_second = region.bytes_allocated();
        assert!(after_second > after_first);
        region.reset();
        assert_eq!(region.bytes_allocated(), 0);
    }
}

impl<T> std::fmt::Debug for ArenaVec<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArenaVec")
            .field("len", &self.len)
            .field("cap", &self.cap)
            .finish()
    }
}

impl<T> Default for ArenaVec<T> {
    fn default() -> Self {
        Self { ptr: std::ptr::null_mut(), len: 0, cap: 0, region: std::ptr::null_mut() }
    }
}
