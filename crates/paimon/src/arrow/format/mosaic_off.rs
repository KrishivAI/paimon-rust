//! Mosaic read options, for builds without the `mosaic` feature.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct MosaicPrefetchOptions {
    pub row_groups: usize,
    pub max_bytes: usize,
}
