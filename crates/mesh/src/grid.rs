//! A sampled grid read with plain trilinear interpolation.

/// Distance samples in C order (`shape[2]` fastest), cubic cells of side `step`.
#[derive(Clone, Copy)]
pub struct Grid<'a> {
    data: &'a [f32],
    shape: [usize; 3],
    origin: [f64; 3],
    step: f64,
}

impl<'a> Grid<'a> {
    pub fn new(data: &'a [f32], shape: [usize; 3], origin: [f64; 3], step: f64) -> Result<Self, String> {
        let n = shape.iter().try_fold(1usize, |a, &s| a.checked_mul(s)).ok_or("grid too large")?;
        if shape.iter().any(|&s| s < 2) {
            return Err(format!("a grid needs at least 2 samples along each axis, got {shape:?}"));
        }
        if data.len() != n {
            return Err(format!("grid has {} samples, its shape {shape:?} needs {n}", data.len()));
        }
        if !(step > 0.0 && step.is_finite() && origin.iter().all(|o| o.is_finite())) {
            return Err("grid step must be positive, and step and origin finite".into());
        }
        Ok(Grid { data, shape, origin, step })
    }

    /// The value at a world point, clamped to the grid. The same operations in
    /// the same order as FluidForm's `marching_cubes._trilinear`.
    #[inline]
    pub fn at(&self, p: [f64; 3]) -> f64 {
        let mut i = [0usize; 3];
        let mut t = [0f64; 3];
        for a in 0..3 {
            let x = (p[a] - self.origin[a]) / self.step;
            // A float-to-int cast saturates and sends NaN to 0; t then stays NaN.
            let c = (x.floor() as i64).clamp(0, self.shape[a] as i64 - 2);
            i[a] = c as usize;
            t[a] = (x - c as f64).clamp(0.0, 1.0);
        }
        let row = self.shape[2];
        let slab = row * self.shape[1];
        let o = i[0] * slab + i[1] * row + i[2];
        let g = |k: usize| self.data[k] as f64;
        let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let c00 = mix(g(o), g(o + slab), t[0]);
        let c10 = mix(g(o + row), g(o + slab + row), t[0]);
        let c01 = mix(g(o + 1), g(o + slab + 1), t[0]);
        let c11 = mix(g(o + row + 1), g(o + slab + row + 1), t[0]);
        mix(mix(c00, c10, t[1]), mix(c01, c11, t[1]), t[2])
    }
}
