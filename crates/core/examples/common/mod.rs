//! The benchmark shapes `bench/dump_shapes.py` wrote.
#![allow(dead_code)]
use ff_core::{lower::{lower, Flat}, naga_in, tape::{compile, Tape}};

pub struct Shape {
    pub flat: Flat,
    pub tape: Tape,
    pub params: Vec<f64>,
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    pub lipschitz: f64,
}

pub fn floats(name: &str) -> Vec<f64> {
    let p = format!("{}/../../bench/data/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}")).chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
}

pub fn load(name: &str) -> Shape {
    let text = |part: &str| {
        let p = format!("{}/../../bench/data/{name}.{part}.wgsl", env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
    };
    let v = floats(&format!("{name}.f64"));
    let params = v[7..].to_vec();
    let p = naga_in::parse(&text("body"), &text("helpers"), params.len() as u32).unwrap_or_else(|e| panic!("{e}"));
    let flat = lower(&p);
    let tape = compile(&flat);
    Shape { flat, tape, params, lo: v[1..4].try_into().unwrap(), hi: v[4..7].try_into().unwrap(), lipschitz: v[0] }
}
