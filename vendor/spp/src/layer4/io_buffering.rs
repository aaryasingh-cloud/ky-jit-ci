//! I/O buffering + deferred commit.
//!
//! Non-idempotent side effects cannot be un-done, so a speculative region
//! buffers its writes and flushes them only on commit. [`IoBuffer::flush_deferred`]
//! performs the real `write(2)` calls (in order, with partial-write
//! handling); rollback discards the buffer without writing.

use serde::{Deserialize, Serialize};
use std::sync::Mutex;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IoOperation {
    pub op_type: IoOpType,
    pub fd: i32,
    pub data: Vec<u8>,
    pub deferred: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IoOpType {
    Read,
    Write,
    Sync,
    Close,
}

pub struct IoBuffer {
    buffer: Mutex<Vec<IoOperation>>,
}

impl Default for IoBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl IoBuffer {
    pub fn new() -> Self {
        Self { buffer: Mutex::new(Vec::new()) }
    }

    /// Buffer a write to `fd`. Nothing reaches the descriptor until
    /// [`IoBuffer::flush_deferred`].
    pub fn buffer_write(&self, fd: i32, data: Vec<u8>) {
        self.buffer.lock().unwrap().push(IoOperation {
            op_type: IoOpType::Write,
            fd,
            data,
            deferred: true,
        });
    }

    /// Buffer a sync of `fd` (performed as `fsync` at flush).
    pub fn buffer_sync(&self, fd: i32) {
        self.buffer.lock().unwrap().push(IoOperation {
            op_type: IoOpType::Sync,
            fd,
            data: Vec::new(),
            deferred: true,
        });
    }

    /// Buffer a close of `fd` (performed as `close` at flush).
    pub fn buffer_close(&self, fd: i32) {
        self.buffer.lock().unwrap().push(IoOperation {
            op_type: IoOpType::Close,
            fd,
            data: Vec::new(),
            deferred: true,
        });
    }

    /// Flush: perform every buffered operation in order.
    ///
    /// - `Write` → real `write(2)` with partial-write looping
    /// - `Sync`  → real `fsync(2)`
    /// - `Close` → real `close(2)`
    /// - `Read`  → no-op (reads are not deferred; recorded for audit only)
    pub fn flush_deferred(&self) -> Result<(), std::io::Error> {
        let ops = self.take_ops();
        for op in &ops {
            match op.op_type {
                IoOpType::Write => write_all_fd(op.fd, &op.data)?,
                IoOpType::Sync => {
                    // SAFETY: plain libc call with an owned fd value.
                    if unsafe { libc::fsync(op.fd) } != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                IoOpType::Close => {
                    // SAFETY: plain libc call with an owned fd value.
                    if unsafe { libc::close(op.fd) } != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                IoOpType::Read => {} // documented no-op
            }
        }
        Ok(())
    }

    /// Discard every buffered operation without performing it. This is the
    /// rollback path: deferred side effects never happened.
    pub fn discard_deferred(&self) {
        self.take_ops();
    }

    /// Number of buffered operations (test/inspection aid).
    pub fn buffered_len(&self) -> usize {
        self.buffer.lock().unwrap().len()
    }

    fn take_ops(&self) -> Vec<IoOperation> {
        let mut buffer = self.buffer.lock().unwrap();
        std::mem::take(&mut *buffer)
    }
}

/// `write(2)` with partial-write looping, as `std::io::Write` does.
fn write_all_fd(fd: i32, mut data: &[u8]) -> Result<(), std::io::Error> {
    while !data.is_empty() {
        // SAFETY: plain libc call; the buffer pointer/length are valid for
        // the duration of the call.
        let written = unsafe { libc::write(fd, data.as_ptr() as *const libc::c_void, data.len()) };
        if written < 0 {
            // EINTR: retry. Anything else: fail.
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(std::io::Error::last_os_error());
        }
        data = &data[written as usize..];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Read up to `max` bytes from a pipe fd (test helper).
    fn read_fd(fd: i32, max: usize) -> Vec<u8> {
        let mut out = vec![0u8; max];
        // SAFETY: plain libc read into a valid local buffer.
        let n = unsafe { libc::read(fd, out.as_mut_ptr() as *mut libc::c_void, max) };
        assert!(n >= 0, "pipe read failed");
        out.truncate(n as usize);
        out
    }

    #[test]
    fn buffered_writes_reach_the_fd_in_order() {
        let mut fds = [0i32; 2];
        // SAFETY: plain libc pipe into a valid local array.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let (read_end, write_end) = (fds[0], fds[1]);

        let io = IoBuffer::new();
        io.buffer_write(write_end, b"hello ".to_vec());
        io.buffer_write(write_end, b"world".to_vec());
        assert_eq!(io.buffered_len(), 2);

        io.flush_deferred().unwrap();
        assert_eq!(io.buffered_len(), 0);

        let got = read_fd(read_end, 64);
        assert_eq!(got, b"hello world");

        // SAFETY: closing fds we own.
        unsafe {
            libc::close(read_end);
            libc::close(write_end);
        }
    }

    #[test]
    fn discard_never_writes() {
        let mut fds = [0i32; 2];
        // SAFETY: plain libc pipe into a valid local array.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let (read_end, write_end) = (fds[0], fds[1]);

        let io = IoBuffer::new();
        io.buffer_write(write_end, b"must not appear".to_vec());
        io.discard_deferred();
        assert_eq!(io.buffered_len(), 0);

        // The pipe must be empty: a non-blocking read returns EAGAIN.
        // SAFETY: fcntl on an fd we own. O_NONBLOCK goes on the READ end —
        // a blocking read on an empty pipe would hang forever.
        unsafe { libc::fcntl(read_end, libc::F_SETFL, libc::O_NONBLOCK) };
        let mut probe = [0u8; 16];
        // SAFETY: read into a valid local buffer.
        let n = unsafe { libc::read(read_end, probe.as_mut_ptr() as *mut libc::c_void, 16) };
        assert!(n < 0, "pipe should be empty after discard");

        // SAFETY: closing fds we own.
        unsafe {
            libc::close(read_end);
            libc::close(write_end);
        }
    }

    #[test]
    fn flush_on_bad_fd_reports_the_error() {
        let io = IoBuffer::new();
        // fd -1 is never valid; the write must fail, not vanish.
        io.buffer_write(-1, b"x".to_vec());
        assert!(io.flush_deferred().is_err());
    }
}
