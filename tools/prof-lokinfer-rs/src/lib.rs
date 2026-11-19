//! prof-lokinfer: the profiler (docs/prof-lokinfer.md), a Rust port of the Python tool, now prof-lokinfer-legacy
//! (python/lokinfer/prof/), whose outputs it reproduces; every module here mirrors one of its modules, with Python's numeric and
//! JSON formatting reproduced (pyfmt, stats, pyrandom) so the outputs are identical.
pub mod analysis;
pub mod argp;
pub mod cli;
pub mod commands_metal;
pub mod collect;
pub mod engine;
pub mod paths;
pub mod pyfmt;
pub mod probes;
pub mod power;
pub mod pyrandom;
pub mod report;
pub mod viewer;
pub mod stats;
pub mod lines;
pub mod metal;
pub mod overhead;
pub mod tune;
