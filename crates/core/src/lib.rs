//! The formula core. A formula is written once, as a [`program::Program`]; everything else reads it.
//!
//! ```text
//!  Rust operators ─┐                 ┌─ wgsl: text for the GPU (f32)
//!                  ├─ Program ───────┤
//!  WGSL via naga ──┘  (typed)        └─ Tape ─┬─ f64 on the CPU
//!                                    (scalar) ├─ intervals over boxes
//!                                             └─ a shorter tape for one box
//! ```
pub mod build;
pub mod exec;
pub mod interval;
pub mod lower;
pub mod naga_in;
pub mod ops;
pub mod program;
pub mod sample;
pub mod shape;
pub mod special;
pub mod tape;
pub mod wgsl;
