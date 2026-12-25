#![allow(dead_code)]
use std::collections::HashMap;

#[derive(Debug)]
pub struct FtIndexError;
impl std::fmt::Display for FtIndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("this build has no full-text index engine (feature `full-text`)")
    }
}
impl std::error::Error for FtIndexError {}
pub type Result<T> = std::result::Result<T, FtIndexError>;

pub mod io {
    use std::io;
    pub struct ReadRequest<'a> {
        pub pos: u64,
        pub buf: &'a mut [u8],
    }
    pub trait SeekRead: Send + Sync {
        fn pread(&self, ranges: &mut [ReadRequest<'_>]) -> io::Result<()>;
    }
    pub struct SliceReader(Vec<u8>);
    impl SliceReader {
        pub fn new(data: Vec<u8>) -> Self {
            Self(data)
        }
    }
    impl SeekRead for SliceReader {
        fn pread(&self, _: &mut [ReadRequest<'_>]) -> io::Result<()> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                super::FtIndexError,
            ))
        }
    }
    pub trait SeekWrite: Send {}
    pub struct PosWriter<W>(W);
    impl<W> PosWriter<W> {
        pub fn new(inner: W) -> Self {
            Self(inner)
        }
    }
    impl<W: io::Write + Send> SeekWrite for PosWriter<W> {}
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FullTextIndexConfig {}
impl FullTextIndexConfig {
    pub fn from_options(_: &HashMap<String, String>) -> Result<Self> {
        Err(FtIndexError)
    }
}

#[derive(Debug, Clone)]
pub struct FullTextSearchResult {
    pub row_ids: Vec<i64>,
    pub scores: Vec<f32>,
}

pub enum FullTextIndexWriter {}
impl FullTextIndexWriter {
    pub fn new(_: FullTextIndexConfig) -> Result<Self> {
        Err(FtIndexError)
    }
    pub fn add_document(&mut self, _: i64, _: impl Into<String>) -> Result<()> {
        match *self {}
    }
    pub fn write<W: io::SeekWrite>(&mut self, _: &mut W) -> Result<()> {
        match *self {}
    }
}

pub struct FullTextIndexReader<R> {
    never: std::convert::Infallible,
    _reader: std::marker::PhantomData<R>,
}
impl<R: io::SeekRead + 'static> FullTextIndexReader<R> {
    pub fn open(_: R) -> Result<Self> {
        Err(FtIndexError)
    }
    pub fn search<Q: AsRef<str>>(&self, _: Q, _: usize) -> Result<FullTextSearchResult> {
        match self.never {}
    }
    pub fn search_with_roaring_filter<Q: AsRef<str>>(
        &self,
        _: Q,
        _: usize,
        _: &[u8],
    ) -> Result<FullTextSearchResult> {
        match self.never {}
    }
}
