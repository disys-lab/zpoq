//! Stub of the `filetime` crate for the RISC Zero guest. tract pulls in
//! `tar` (for model archives), which depends on `filetime`; the guest never
//! touches files, so these functions only report that they are unsupported.
use std::{fs::File, io, path::Path};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FileTime {
    seconds: i64,
    nanos: u32,
}

impl FileTime {
    pub const fn zero() -> Self {
        FileTime { seconds: 0, nanos: 0 }
    }
    pub const fn from_unix_time(seconds: i64, nanos: u32) -> Self {
        FileTime { seconds, nanos }
    }
    pub const fn unix_seconds(&self) -> i64 {
        self.seconds
    }
    pub const fn nanoseconds(&self) -> u32 {
        self.nanos
    }
}

fn unsupported() -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, "no file system in the zkVM guest")
}

pub fn set_file_mtime<P: AsRef<Path>>(_p: P, _mtime: FileTime) -> io::Result<()> {
    Err(unsupported())
}
pub fn set_file_atime<P: AsRef<Path>>(_p: P, _atime: FileTime) -> io::Result<()> {
    Err(unsupported())
}
pub fn set_file_times<P: AsRef<Path>>(_p: P, _a: FileTime, _m: FileTime) -> io::Result<()> {
    Err(unsupported())
}
pub fn set_symlink_file_times<P: AsRef<Path>>(_p: P, _a: FileTime, _m: FileTime) -> io::Result<()> {
    Err(unsupported())
}
pub fn set_file_handle_times(_f: &File, _a: Option<FileTime>, _m: Option<FileTime>) -> io::Result<()> {
    Err(unsupported())
}
