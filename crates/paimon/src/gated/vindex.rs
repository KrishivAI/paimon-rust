#![allow(dead_code)]

fn unsupported<T>() -> std::io::Result<T> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "this build has no vector index engine (feature `vector`)",
    ))
}

pub mod autotune {
    pub fn default_training_vector_count(_: usize, _: usize) -> std::io::Result<usize> {
        super::unsupported()
    }
}
pub mod diskann_io {
    pub const DISKANN_HEADER_SIZE: usize = 256;
}
pub mod blas {
    /// `c = alpha * a * b^T + beta * c`, row-major, `a` is m x k and `b` is n x k.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_a_bt(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
    ) {
        for i in 0..m {
            for j in 0..n {
                let row = &a[i * k..(i + 1) * k];
                let col = &b[j * k..(j + 1) * k];
                let dot: f32 = row.iter().zip(col).map(|(x, y)| x * y).sum();
                let out = &mut c[i * n + j];
                *out = alpha * dot + if beta == 0.0 { 0.0 } else { beta * *out };
            }
        }
    }
}
pub mod distance {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum MetricType {
        L2,
        InnerProduct,
        Cosine,
    }
    impl MetricType {
        pub fn as_str(self) -> &'static str {
            match self {
                Self::L2 => "l2",
                Self::InnerProduct => "inner_product",
                Self::Cosine => "cosine",
            }
        }
    }
}
pub mod io {
    use std::io;
    pub struct ReadRequest<'a> {
        pub pos: u64,
        pub buf: &'a mut [u8],
    }
    impl<'a> ReadRequest<'a> {
        pub fn new(pos: u64, buf: &'a mut [u8]) -> Self {
            Self { pos, buf }
        }
    }
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct SeekReadCapabilities {
        pub estimated_random_read_latency_nanos: u64,
        pub preferred_window_bytes: usize,
        pub max_ranges_per_pread: usize,
    }
    pub trait SeekRead: Send {
        fn pread(&mut self, ranges: &mut [ReadRequest<'_>]) -> io::Result<()>;
        fn try_clone_reader(&self) -> io::Result<Option<Self>>
        where
            Self: Sized,
        {
            Ok(None)
        }
        fn read_capabilities(&self) -> SeekReadCapabilities {
            SeekReadCapabilities::default()
        }
    }
    impl<T: io::Read + io::Seek + Send> SeekRead for T {
        fn pread(&mut self, _: &mut [ReadRequest<'_>]) -> io::Result<()> {
            super::unsupported()
        }
    }
    pub trait SeekWrite: Send {}
    pub struct PosWriter<W: io::Write>(W);
    impl<W: io::Write> PosWriter<W> {
        pub fn new(inner: W) -> Self {
            Self(inner)
        }
    }
    impl<W: io::Write + Send> SeekWrite for PosWriter<W> {}
}
pub mod index {
    use super::distance::MetricType;
    use super::io::{SeekRead, SeekWrite};
    use super::unsupported;
    use std::collections::HashMap;
    use std::convert::Infallible;
    use std::io;
    use std::marker::PhantomData;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum IndexType {
        IvfFlat,
        IvfPq,
        IvfRq,
        DiskAnn,
        IvfSq,
    }
    impl IndexType {
        pub fn as_str(self) -> &'static str {
            match self {
                Self::IvfFlat => "ivf_flat",
                Self::IvfPq => "ivf_pq",
                Self::IvfRq => "ivf_rq",
                Self::DiskAnn => "diskann",
                Self::IvfSq => "ivf_sq",
            }
        }
    }

    #[derive(Debug, Clone)]
    pub enum VectorIndexConfig {}
    impl VectorIndexConfig {
        pub fn from_options(_: &HashMap<String, String>) -> io::Result<Self> {
            unsupported()
        }
        pub fn dimension(&self) -> usize {
            match *self {}
        }
        pub fn nlist(&self) -> usize {
            match *self {}
        }
        pub fn index_type(&self) -> IndexType {
            match *self {}
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum SearchWidth {
        Auto,
        IvfNProbe,
        DiskAnnLSearch,
    }
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct VectorSearchParams {
        pub top_k: usize,
        pub search_width: SearchWidth,
        pub width: usize,
        pub max_initial_filter_expansion_factor: Option<usize>,
    }
    impl VectorSearchParams {
        fn with(top_k: usize, search_width: SearchWidth, width: usize) -> Self {
            Self {
                top_k,
                search_width,
                width,
                max_initial_filter_expansion_factor: None,
            }
        }
        pub fn new(top_k: usize, nprobe: usize) -> Self {
            Self::with(top_k, SearchWidth::IvfNProbe, nprobe)
        }
        pub fn with_l_search(top_k: usize, l_search: usize) -> Self {
            Self::with(top_k, SearchWidth::DiskAnnLSearch, l_search)
        }
        pub fn automatic(top_k: usize) -> Self {
            Self::with(top_k, SearchWidth::Auto, 0)
        }
        pub fn with_max_initial_filter_expansion_factor(mut self, factor: usize) -> Self {
            self.max_initial_filter_expansion_factor = Some(factor);
            self
        }
        pub fn configured_ivf_nprobe(&self) -> Option<usize> {
            matches!(self.search_width, SearchWidth::IvfNProbe).then_some(self.width)
        }
        pub fn configured_diskann_l_search(&self) -> Option<usize> {
            matches!(self.search_width, SearchWidth::DiskAnnLSearch).then_some(self.width)
        }
    }

    #[derive(Debug, Clone)]
    pub struct VectorIndexMetadata {
        pub index_type: IndexType,
        pub dimension: usize,
        pub nlist: usize,
        pub metric: MetricType,
        pub total_vectors: i64,
        pub pq_m: Option<usize>,
        pub pq_bits: Option<usize>,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct VectorIndexReaderOptions {
        pub memory_budget_bytes: usize,
    }
    impl VectorIndexReaderOptions {
        pub fn new(memory_budget_bytes: usize) -> Self {
            Self {
                memory_budget_bytes,
            }
        }
    }

    pub enum VectorIndexTraining {}
    pub enum VectorIndexTrainer {}
    impl VectorIndexTrainer {
        pub fn new(_: VectorIndexConfig) -> io::Result<Self> {
            unsupported()
        }
        pub fn train(_: VectorIndexConfig, _: &[f32], _: usize) -> io::Result<VectorIndexTraining> {
            unsupported()
        }
        pub fn add_training_vectors_mut(&mut self, _: &[f32], _: usize) -> io::Result<&mut Self> {
            match *self {}
        }
        pub fn finish(self) -> io::Result<VectorIndexTraining> {
            match self {}
        }
    }
    pub enum VectorIndexWriter {}
    impl VectorIndexWriter {
        pub fn new(training: VectorIndexTraining) -> Self {
            match training {}
        }
        pub fn add_vectors(&mut self, _: &[i64], _: &[f32], _: usize) -> io::Result<()> {
            match *self {}
        }
        pub fn write(&mut self, _: &mut dyn SeekWrite) -> io::Result<()> {
            match *self {}
        }
    }

    pub struct VectorIndexReader<R: SeekRead> {
        never: Infallible,
        _reader: PhantomData<R>,
    }
    type Hits = io::Result<(Vec<i64>, Vec<f32>)>;
    impl<R: SeekRead> VectorIndexReader<R> {
        pub fn open(_: R) -> io::Result<Self> {
            unsupported()
        }
        pub fn open_with_options(_: R, _: VectorIndexReaderOptions) -> io::Result<Self> {
            unsupported()
        }
        pub fn metadata(&self) -> VectorIndexMetadata {
            match self.never {}
        }
        pub fn dimension(&self) -> usize {
            match self.never {}
        }
        pub fn total_vectors(&self) -> i64 {
            match self.never {}
        }
        pub fn optimize_for_search(&mut self) -> io::Result<()> {
            match self.never {}
        }
        pub fn search(&mut self, _: &[f32], _: VectorSearchParams) -> Hits {
            match self.never {}
        }
        pub fn search_with_roaring_filter(
            &mut self,
            _: &[f32],
            _: VectorSearchParams,
            _: &[u8],
        ) -> Hits {
            match self.never {}
        }
        pub fn search_batch(&mut self, _: &[f32], _: usize, _: VectorSearchParams) -> Hits {
            match self.never {}
        }
        pub fn search_batch_with_roaring_filter(
            &mut self,
            _: &[f32],
            _: usize,
            _: VectorSearchParams,
            _: &[u8],
        ) -> Hits {
            match self.never {}
        }
    }
}
