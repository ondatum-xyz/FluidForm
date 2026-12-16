//! Binary STL, byte for byte as trimesh writes it.
use std::io::{self, Write};

pub fn write(w: &mut impl Write, vertices: &[[f64; 3]], faces: &[[u32; 3]]) -> io::Result<()> {
    let n = u32::try_from(faces.len()).map_err(|_| io::Error::other("too many triangles for an STL"))?;
    let mut buf = Vec::with_capacity(50 * 4096);
    buf.extend([0u8; 80]);
    buf.extend(n.to_le_bytes());
    for t in faces {
        let [a, b, c] = t.map(|i| vertices[i as usize]);
        let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        let mut n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        n = if l > 0.0 { n.map(|x| x / l) } else { [0.0; 3] };
        for x in [n, a, b, c].as_flattened() {
            buf.extend((*x as f32).to_le_bytes());
        }
        buf.extend([0u8; 2]);
        if buf.len() > 50 * 4000 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    w.write_all(&buf)
}
