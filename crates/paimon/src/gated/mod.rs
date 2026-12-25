//! Stand-ins for the optional index engines (`vector`, `full-text`): same names, every entry point fails.
#[cfg(not(feature = "full-text"))]
pub(crate) mod ftindex;
#[cfg(feature = "full-text")]
pub(crate) use paimon_ftindex_core as ftindex;
#[cfg(not(feature = "vector"))]
pub(crate) mod vindex;
#[cfg(feature = "vector")]
pub(crate) use paimon_vindex_core as vindex;
