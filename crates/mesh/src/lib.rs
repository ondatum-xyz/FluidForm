//! Mesh kernels. No Python and no GPU: they compile to WebAssembly as they are.
pub mod grid;
#[rustfmt::skip]
#[allow(clippy::all)]
mod luts;
#[allow(clippy::all)]
pub mod mc;
pub mod simplify;
pub mod stl;
