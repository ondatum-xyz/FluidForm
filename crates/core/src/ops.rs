//! The scalar operations, each defined once. The CPU runs them on f64 lanes, the
//! WGSL printer names them, and `interval` bounds them.
//!
//! Where NumPy and IEEE leave room (NaN, signed zeros), these follow NumPy.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Op {
    // one operand
    Copy, Neg, Abs, Sqrt, Sin, Cos, Tan, Asin, Acos, Atan, Exp, Log, Floor, Ceil, Trunc, RoundEven, Sign, Not,
    ToU32, ToI32,
    // two
    Add, Sub, Mul, Div, Min, Max, Hypot, Atan2, Pow, Lt, Le, Gt, Ge, Eq, Ne, And, Or,
    UAdd, USub, UMul, UDiv, URem, IAdd, ISub, IMul, IDiv, IRem, BitAnd, BitOr, BitXor, Shl, Shr,
    // three
    /// `Select(f, t, c)`: t where c
    Select,
    /// Smooth blends, kept whole: `(d1, d2, k)`. See [`blend`].
    Union, Subtract, Intersect,
}

impl Op {
    pub fn arity(self) -> usize {
        match self {
            o if o <= Op::ToI32 => 1,
            o if o <= Op::Shr => 2,
            _ => 3,
        }
    }
}

/// `np.minimum`: NaN if either is, and -0 below +0.
#[inline(always)]
pub fn min(a: f64, b: f64) -> f64 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        vget_lane_f64::<0>(vmin_f64(vdup_n_f64(a), vdup_n_f64(b)))
    }
    #[cfg(not(target_arch = "aarch64"))]
    if a.is_nan() || b.is_nan() { f64::NAN } else if a < b || (a == b && a.is_sign_negative()) { a } else { b }
}

/// `np.maximum`: NaN if either is, and +0 above -0.
#[inline(always)]
pub fn max(a: f64, b: f64) -> f64 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        vget_lane_f64::<0>(vmax_f64(vdup_n_f64(a), vdup_n_f64(b)))
    }
    #[cfg(not(target_arch = "aarch64"))]
    if a.is_nan() || b.is_nan() { f64::NAN } else if a > b || (a == b && a.is_sign_positive()) { a } else { b }
}

#[inline(always)]
pub fn truth(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

#[inline(always)]
pub fn sign(x: f64) -> f64 {
    if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { x }
}

#[inline(always)]
pub fn select(f: f64, t: f64, c: f64) -> f64 {
    if c != 0.0 { t } else { f }
}

#[inline(always)]
fn u(x: f64) -> u32 {
    x as u32
}
#[inline(always)]
fn i(x: f64) -> i32 {
    x as i32
}

/// One operand. Integers are held as f64, which represents every 32-bit value exactly.
#[inline(always)]
pub fn op1(op: Op, x: f64) -> f64 {
    match op {
        Op::Copy => x,
        Op::Neg => -x,
        Op::Abs => x.abs(),
        Op::Sqrt => x.sqrt(),
        Op::Sin => x.sin(),
        Op::Cos => x.cos(),
        Op::Tan => x.tan(),
        Op::Asin => x.asin(),
        Op::Acos => x.acos(),
        Op::Atan => x.atan(),
        Op::Exp => x.exp(),
        Op::Log => x.ln(),
        Op::Floor => x.floor(),
        Op::Ceil => x.ceil(),
        Op::Trunc => x.trunc(),
        Op::RoundEven => x.round_ties_even(),
        Op::Sign => sign(x),
        Op::Not => truth(x == 0.0),
        Op::ToU32 => u(x) as f64,
        Op::ToI32 => i(x) as f64,
        _ => unreachable!("{op:?} is not unary"),
    }
}

#[inline(always)]
pub fn op2(op: Op, a: f64, b: f64) -> f64 {
    match op {
        Op::Add => a + b,
        Op::Sub => a - b,
        Op::Mul => a * b,
        Op::Div => a / b,
        Op::Min => min(a, b),
        Op::Max => max(a, b),
        Op::Hypot => a.hypot(b),
        Op::Atan2 => a.atan2(b),
        Op::Pow => a.powf(b),
        Op::Lt => truth(a < b),
        Op::Le => truth(a <= b),
        Op::Gt => truth(a > b),
        Op::Ge => truth(a >= b),
        Op::Eq => truth(a == b),
        Op::Ne => truth(a != b),
        Op::And => truth(a != 0.0 && b != 0.0),
        Op::Or => truth(a != 0.0 || b != 0.0),
        Op::UAdd => u(a).wrapping_add(u(b)) as f64,
        Op::USub => u(a).wrapping_sub(u(b)) as f64,
        Op::UMul => u(a).wrapping_mul(u(b)) as f64,
        // WGSL: x / 0 is x, x % 0 is 0
        Op::UDiv => u(a).checked_div(u(b)).unwrap_or(u(a)) as f64,
        Op::URem => u(a).checked_rem(u(b)).unwrap_or(0) as f64,
        Op::IAdd => i(a).wrapping_add(i(b)) as f64,
        Op::ISub => i(a).wrapping_sub(i(b)) as f64,
        Op::IMul => i(a).wrapping_mul(i(b)) as f64,
        Op::IDiv => i(a).checked_div(i(b)).unwrap_or(i(a)) as f64,
        Op::IRem => i(a).checked_rem(i(b)).unwrap_or(0) as f64,
        Op::BitAnd => (a as i64 & b as i64) as f64,
        Op::BitOr => (a as i64 | b as i64) as f64,
        Op::BitXor => (a as i64 ^ b as i64) as f64,
        Op::Shl => (u(a) << (u(b) & 31)) as f64,
        Op::Shr => (u(a) >> (u(b) & 31)) as f64,
        _ => unreachable!("{op:?} is not binary"),
    }
}

#[inline(always)]
pub fn op3(op: Op, a: f64, b: f64, c: f64) -> f64 {
    match op {
        Op::Select => select(a, b, c),
        Op::Union | Op::Subtract | Op::Intersect => blend(op, a, b, c),
        _ => unreachable!("{op:?} is not ternary"),
    }
}

/// What a blend's formula needs: f64 to run it, a symbol to print it. One
/// formula below serves both, and intervals run it at the ends of the range.
pub trait Real: Copy {
    fn c(self, v: f64) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn neg(self) -> Self;
    fn min(self, o: Self) -> Self;
    fn max(self, o: Self) -> Self;
    /// `a` where `self > 0`, else `b`
    fn if_positive(self, a: Self, b: Self) -> Self;
}

/// Hard when k <= 0, Quilez's polynomial over k otherwise. Never decreasing in
/// d1 and d2 (Subtract: never increasing in d2), which is what lets an interval
/// be bounded by the ends.
#[inline(always)]
pub fn blend<T: Real>(op: Op, d1: T, d2: T, k: T) -> T {
    let (zero, half, one) = (k.c(0.0), k.c(0.5), k.c(1.0));
    let mix = |a: T, b: T, t: T| a.mul(one.sub(t)).add(b.mul(t));
    let clamp = |x: T| x.max(zero).min(one);
    match op {
        Op::Union => {
            let h = clamp(half.add(half.mul(d2.sub(d1)).div(k)));
            let smooth = mix(d2, d1, h).sub(k.mul(h).mul(one.sub(h)));
            k.if_positive(smooth, d1.min(d2))
        }
        Op::Subtract => {
            let h = clamp(half.sub(half.mul(d1.add(d2)).div(k)));
            let smooth = mix(d1, d2.neg(), h).add(k.mul(h).mul(one.sub(h)));
            k.if_positive(smooth, d1.max(d2.neg()))
        }
        Op::Intersect => {
            let h = clamp(half.sub(half.mul(d2.sub(d1)).div(k)));
            let smooth = mix(d2, d1, h).add(k.mul(h).mul(one.sub(h)));
            k.if_positive(smooth, d1.max(d2))
        }
        _ => unreachable!("{op:?} is not a blend"),
    }
}

impl Real for f64 {
    #[inline(always)]
    fn c(self, v: f64) -> f64 { v }
    #[inline(always)]
    fn add(self, o: f64) -> f64 { self + o }
    #[inline(always)]
    fn sub(self, o: f64) -> f64 { self - o }
    #[inline(always)]
    fn mul(self, o: f64) -> f64 { self * o }
    #[inline(always)]
    fn div(self, o: f64) -> f64 { self / o }
    #[inline(always)]
    fn neg(self) -> f64 { -self }
    #[inline(always)]
    fn min(self, o: f64) -> f64 { min(self, o) }
    #[inline(always)]
    fn max(self, o: f64) -> f64 { max(self, o) }
    #[inline(always)]
    fn if_positive(self, a: f64, b: f64) -> f64 { if self > 0.0 { a } else { b } }
}
