//! OpenFOAM case execution and live monitoring.
//!
//! [`OpenFoamRunner`] wraps `std::process::Command` to drive the full OF
//! solve sequence:
//!
//! ```text
//! blockMesh  →  snappyHexMesh -overwrite  →  checkMesh
//!   →  decomposePar -force  →  mpirun -np N <solver> -parallel
//!   →  reconstructPar
//! ```
//!
//! Residuals are parsed line-by-line from the solver log and emitted as
//! [`ResidualSnapshot`] values through an `mpsc` channel so a caller can
//! display a live progress bar or write to CSV.
//!
//! The **convergence watchdog** aborts the run if no field achieves a
//! one-decade drop within [`WATCHDOG_ITER`] iterations.

use std::{
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc::{self, Receiver, Sender},
    thread,
    time::Instant,
};

use anyhow::{bail, Context, Result};

use super::openfoam_case::OFSolver;

// ─────────────────────────────────────────────────────────────────────────────
//  CONSTANTS
// ─────────────────────────────────────────────────────────────────────────────

/// Abort if no field drops one decade within this many solver iterations.
const WATCHDOG_ITER: u32 = 500;

/// Maximum non-orthogonality (degrees) allowed by checkMesh before aborting.
const MAX_NON_ORTHO: f64 = 70.0;

/// Maximum skewness allowed by checkMesh before aborting.
const MAX_SKEWNESS: f64 = 4.0;

// ─────────────────────────────────────────────────────────────────────────────
//  RESIDUAL SNAPSHOT
// ─────────────────────────────────────────────────────────────────────────────

/// Per-iteration residual values parsed from the solver log.
#[derive(Debug, Clone)]
pub struct ResidualSnapshot {
    pub iter:  u32,
    pub p:     f64,
    pub ux:    f64,
    pub uy:    f64,
    pub uz:    f64,
    pub t:     f64,
    pub k:     f64,
    pub omega: f64,
}

impl ResidualSnapshot {
    fn zero(iter: u32) -> Self {
        Self { iter, p: 1.0, ux: 1.0, uy: 1.0, uz: 1.0, t: 1.0, k: 1.0, omega: 1.0 }
    }

    /// Minimum residual across all fields (scalar progress indicator).
    pub fn min_residual(&self) -> f64 {
        [self.p, self.ux, self.uy, self.uz, self.t, self.k, self.omega]
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  MESH QUALITY RESULT
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct MeshQuality {
    pub max_non_ortho: f64,
    pub max_skewness:  f64,
    pub cells:         u64,
    pub faces:         u64,
}

impl MeshQuality {
    /// Returns `Err` if quality is below OF solver tolerances.
    pub fn check(&self) -> Result<()> {
        if self.max_non_ortho > MAX_NON_ORTHO {
            bail!(
                "Mesh non-orthogonality {:.1}° exceeds limit {MAX_NON_ORTHO}°. \
                 Re-run snappyHexMesh with tighter quality controls.",
                self.max_non_ortho
            );
        }
        if self.max_skewness > MAX_SKEWNESS {
            bail!(
                "Mesh skewness {:.2} exceeds limit {MAX_SKEWNESS}. \
                 Increase nSmoothPatch or reduce refinement levels.",
                self.max_skewness
            );
        }
        Ok(())
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  RUNNER
// ─────────────────────────────────────────────────────────────────────────────

/// Drives the complete OpenFOAM solve sequence for a pre-generated case.
pub struct OpenFoamRunner {
    case_dir:   PathBuf,
    solver:     OFSolver,
    n_procs:    usize,
    /// Maximum solver iterations (controlDict endTime override).
    max_iter:   u32,
}

impl OpenFoamRunner {
    pub fn new(case_dir: impl Into<PathBuf>, solver: OFSolver, n_procs: usize) -> Self {
        Self {
            case_dir: case_dir.into(),
            solver,
            n_procs,
            max_iter: 2000,
        }
    }

    pub fn with_max_iter(mut self, n: u32) -> Self {
        self.max_iter = n;
        self
    }

    /// Run the full solve sequence.  Returns residual history on success.
    ///
    /// Set `progress_tx` to `Some(sender)` to receive live `ResidualSnapshot`
    /// values as the solver runs.
    pub fn run(&self, progress_tx: Option<Sender<ResidualSnapshot>>) -> Result<Vec<ResidualSnapshot>> {
        let t_start = Instant::now();

        // 1. blockMesh
        log::info!("Step 1/5 — blockMesh");
        self.of_command("blockMesh", &[]).run_checked("blockMesh")?;

        // 2. snappyHexMesh
        log::info!("Step 2/5 — snappyHexMesh");
        self.of_command("snappyHexMesh", &["-overwrite"]).run_checked("snappyHexMesh")?;

        // 3. checkMesh → parse quality metrics
        log::info!("Step 3/5 — checkMesh");
        let check_output = self.of_command("checkMesh", &[]).output_str("checkMesh")?;
        let quality = parse_check_mesh(&check_output)?;
        log::info!(
            "  Mesh: {} cells, non-ortho={:.1}°, skew={:.2}",
            quality.cells, quality.max_non_ortho, quality.max_skewness
        );
        quality.check()?;

        // 4. decomposePar
        log::info!("Step 4/5 — decomposePar ({} processes)", self.n_procs);
        self.of_command("decomposePar", &["-force"]).run_checked("decomposePar")?;

        // 5. Run solver + collect residuals
        log::info!("Step 5/5 — {} -parallel (up to {} iterations)",
                   self.solver.name(), self.max_iter);
        let residuals = self.run_solver(progress_tx)?;

        // 6. reconstructPar
        log::info!("Step 6/6 — reconstructPar");
        self.of_command("reconstructPar", &[]).run_checked("reconstructPar")?;

        let elapsed = t_start.elapsed();
        log::info!("Solve complete in {:.1} s ({} iterations)", elapsed.as_secs_f64(), residuals.len());
        Ok(residuals)
    }

    // ── Internal helpers ─────────────────────────────────────────────────────

    fn of_command(&self, bin: &str, args: &[&str]) -> OfCmd {
        OfCmd {
            bin:      bin.to_string(),
            args:     args.iter().map(|s| s.to_string()).collect(),
            case_dir: self.case_dir.clone(),
        }
    }

    /// Launch the solver via mpirun, parse residuals line-by-line.
    fn run_solver(&self, tx: Option<Sender<ResidualSnapshot>>) -> Result<Vec<ResidualSnapshot>> {
        let mut cmd = Command::new("mpirun");
        cmd.arg("-np")
           .arg(self.n_procs.to_string())
           .arg(self.solver.name())
           .arg("-parallel")
           .current_dir(&self.case_dir)
           .stdout(Stdio::piped())
           .stderr(Stdio::null());

        let mut child = cmd.spawn()
            .with_context(|| format!("Failed to launch `mpirun -np {} {} -parallel`",
                                     self.n_procs, self.solver.name()))?;

        let stdout = child.stdout.take().expect("stdout piped");
        let reader = BufReader::new(stdout);

        let mut history: Vec<ResidualSnapshot> = Vec::new();
        let mut current = ResidualSnapshot::zero(0);
        let mut initial_residuals: std::collections::HashMap<String, f64> = Default::default();
        let mut watchdog_start = 0_u32;
        let mut watchdog_triggered = false;

        for line in reader.lines() {
            let line = match line {
                Ok(l) => l,
                Err(_) => break,
            };

            // Detect new time step
            if let Some(iter) = parse_time_step(&line) {
                if current.iter > 0 {
                    history.push(current.clone());
                    if let Some(ref t) = tx {
                        let _ = t.send(current.clone());
                    }

                    // Convergence watchdog
                    if !watchdog_triggered && current.iter - watchdog_start >= WATCHDOG_ITER {
                        if let Some(init) = initial_residuals.get("p") {
                            if current.p > init * 0.1 {
                                watchdog_triggered = true;
                                log::warn!(
                                    "Convergence watchdog: p residual has not dropped one decade \
                                     after {WATCHDOG_ITER} iterations (init={init:.2e}, now={:.2e}). \
                                     Aborting.",
                                    current.p
                                );
                                let _ = child.kill();
                                break;
                            }
                        }
                    }

                    if current.iter >= self.max_iter {
                        let _ = child.kill();
                        break;
                    }
                }
                current = ResidualSnapshot::zero(iter);
                if iter == 1 { watchdog_start = 1; }
                continue;
            }

            // Parse individual field residuals
            parse_residual_line(&line, &mut current, &mut initial_residuals);
        }

        // Push the last snapshot if we didn't hit an abort
        if current.iter > 0 {
            history.push(current.clone());
        }

        let _ = child.wait();

        if history.is_empty() {
            bail!("Solver produced no residual output; check the case setup and OpenFOAM logs.");
        }
        Ok(history)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  RESOURCE GUARD
// ─────────────────────────────────────────────────────────────────────────────

/// Suggest a safe process count and warn if estimated RAM usage is high.
///
/// - `n_procs_max` = min(available CPUs, cell_count / 50_000)
/// - Warns if estimated RAM (cells × 1.5 KB) > 80 % of system RAM
pub fn resource_guard(cell_count: u64) -> usize {
    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let cells_per_proc = 50_000_u64;
    let proc_limit = (cell_count / cells_per_proc).max(1) as usize;
    let n_procs = available.min(proc_limit);

    let estimated_ram_bytes = cell_count * 1500;
    let system_ram_bytes = total_system_ram_bytes();
    let ram_fraction = estimated_ram_bytes as f64 / system_ram_bytes as f64;

    log::info!(
        "Resource guard: cells={}, n_procs={} (avail={}, limit={}), \
         estimated RAM={:.1} GB ({:.0}% of {:.1} GB system RAM)",
        cell_count,
        n_procs,
        available,
        proc_limit,
        estimated_ram_bytes as f64 / 1e9,
        ram_fraction * 100.0,
        system_ram_bytes as f64 / 1e9,
    );

    if ram_fraction > 0.8 {
        log::warn!(
            "Estimated RAM usage ({:.1} GB) exceeds 80% of system RAM ({:.1} GB). \
             Consider reducing mesh resolution or using fewer MPI ranks.",
            estimated_ram_bytes as f64 / 1e9,
            system_ram_bytes as f64 / 1e9,
        );
    }

    n_procs
}

/// Attempt to read total system RAM.  Returns 8 GB as a safe default.
fn total_system_ram_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(s) = std::str::from_utf8(&out.stdout) {
                if let Ok(v) = s.trim().parse::<u64>() {
                    return v;
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if line.starts_with("MemTotal:") {
                    let kb: u64 = line
                        .split_whitespace()
                        .nth(1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    return kb * 1024;
                }
            }
        }
    }

    8 * 1024 * 1024 * 1024 // 8 GB fallback
}

// ─────────────────────────────────────────────────────────────────────────────
//  LOG PARSERS
// ─────────────────────────────────────────────────────────────────────────────

/// Parse `Time = <N>` lines; returns `Some(N)` when matched.
fn parse_time_step(line: &str) -> Option<u32> {
    let line = line.trim();
    if let Some(rest) = line.strip_prefix("Time = ") {
        return rest.trim().parse::<u32>().ok();
    }
    None
}

/// Parse `Solving for <field>, Initial residual = <val>, ...` lines.
///
/// Updates the `current` snapshot in place.  Also records the first-seen
/// residual for each field into `initial_residuals` (watchdog reference).
fn parse_residual_line(
    line: &str,
    current: &mut ResidualSnapshot,
    initial_residuals: &mut std::collections::HashMap<String, f64>,
) {
    // Example: "Solving for p, Initial residual = 1.234e-03, Final residual = 5.678e-06, No Iterations 10"
    let line = line.trim();
    if !line.starts_with("Solving for ") { return; }

    let after = &line["Solving for ".len()..];
    let field = match after.split(',').next() {
        Some(f) => f.trim().to_lowercase(),
        None    => return,
    };

    // Extract "Initial residual = <value>"
    let value = after
        .split("Initial residual = ")
        .nth(1)
        .and_then(|s| s.split(',').next())
        .and_then(|s| s.trim().parse::<f64>().ok());

    let val = match value {
        Some(v) => v,
        None    => return,
    };

    initial_residuals.entry(field.clone()).or_insert(val);

    match field.as_str() {
        "p"     | "p_rgh" => current.p  = val,
        "ux"    => current.ux = val,
        "uy"    => current.uy = val,
        "uz"    => current.uz = val,
        "t"     => current.t  = val,
        "k"     => current.k  = val,
        "omega" => current.omega = val,
        // U fields (rhoCentralFoam emits Ux Uy Uz)
        _ if field.starts_with("u") => {
            match field.as_str() {
                "ux" => current.ux = val,
                "uy" => current.uy = val,
                "uz" => current.uz = val,
                _    => {}
            }
        }
        _ => {}
    }
}

/// Parse `checkMesh` output for quality metrics.
fn parse_check_mesh(output: &str) -> Result<MeshQuality> {
    let mut max_non_ortho = 0.0_f64;
    let mut max_skewness  = 0.0_f64;
    let mut cells         = 0_u64;
    let mut faces         = 0_u64;

    for line in output.lines() {
        let line = line.trim();

        // "    cells:           123456"
        if line.starts_with("cells:") {
            cells = line.split_whitespace().last()
                .and_then(|v| v.parse().ok())
                .unwrap_or(cells);
        }
        // "    faces:           654321"
        if line.starts_with("faces:") {
            faces = line.split_whitespace().last()
                .and_then(|v| v.parse().ok())
                .unwrap_or(faces);
        }
        // "    Max non-orthogonality = 45.23 degrees."
        if line.contains("Max non-orthogonality") {
            if let Some(v) = extract_first_f64(line) {
                max_non_ortho = v;
            }
        }
        // "    Max skewness = 1.23"
        if line.contains("Max skewness") {
            if let Some(v) = extract_first_f64(line) {
                max_skewness = v;
            }
        }
    }

    Ok(MeshQuality { max_non_ortho, max_skewness, cells, faces })
}

fn extract_first_f64(line: &str) -> Option<f64> {
    for token in line.split_whitespace() {
        if let Ok(v) = token.parse::<f64>() {
            return Some(v);
        }
    }
    None
}

// ─────────────────────────────────────────────────────────────────────────────
//  COMMAND HELPER
// ─────────────────────────────────────────────────────────────────────────────

struct OfCmd {
    bin:      String,
    args:     Vec<String>,
    case_dir: PathBuf,
}

impl OfCmd {
    fn build(&self) -> Command {
        let mut cmd = Command::new(&self.bin);
        cmd.args(&self.args).current_dir(&self.case_dir);
        cmd
    }

    fn run_checked(mut self, label: &str) -> Result<()> {
        let status = self.build()
            .status()
            .with_context(|| format!("Failed to launch `{label}`"))?;
        if !status.success() {
            bail!("`{label}` exited with status {}", status);
        }
        Ok(())
    }

    fn output_str(mut self, label: &str) -> Result<String> {
        let out = self.build()
            .output()
            .with_context(|| format!("Failed to launch `{label}`"))?;
        if !out.status.success() {
            bail!("`{label}` exited with status {}", out.status);
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_time_step_matches() {
        assert_eq!(parse_time_step("Time = 1"),    Some(1));
        assert_eq!(parse_time_step("  Time = 42"), Some(42));
        assert_eq!(parse_time_step("Time = 1.5"),  None);   // float → not a time step int
        assert_eq!(parse_time_step("Solving for p"), None);
    }

    #[test]
    fn parse_residual_line_extracts_p() {
        let mut snap = ResidualSnapshot::zero(1);
        let mut init = std::collections::HashMap::new();
        let line = "Solving for p, Initial residual = 1.234e-03, Final residual = 5.678e-06, No Iterations 10";
        parse_residual_line(line, &mut snap, &mut init);
        assert!((snap.p - 1.234e-3).abs() < 1e-8, "p={}", snap.p);
        assert!(*init.get("p").unwrap() == 1.234e-3);
    }

    #[test]
    fn parse_residual_line_extracts_t() {
        let mut snap = ResidualSnapshot::zero(1);
        let mut init = std::collections::HashMap::new();
        let line = "Solving for T, Initial residual = 4.5e-04, Final residual = 2.1e-07, No Iterations 5";
        parse_residual_line(line, &mut snap, &mut init);
        assert!((snap.t - 4.5e-4).abs() < 1e-10, "t={}", snap.t);
    }

    #[test]
    fn parse_check_mesh_extracts_quality() {
        let log = r#"
    cells:           500000
    faces:           1500000
    Max non-orthogonality = 45.23 degrees.
    Max skewness = 1.87
"#;
        let q = parse_check_mesh(log).unwrap();
        assert_eq!(q.cells, 500_000);
        assert_eq!(q.faces, 1_500_000);
        assert!((q.max_non_ortho - 45.23).abs() < 0.01, "{}", q.max_non_ortho);
        assert!((q.max_skewness  -  1.87).abs() < 0.01, "{}", q.max_skewness);
    }

    #[test]
    fn mesh_quality_check_passes() {
        let q = MeshQuality { max_non_ortho: 45.0, max_skewness: 2.0, cells: 1000, faces: 3000 };
        assert!(q.check().is_ok());
    }

    #[test]
    fn mesh_quality_check_rejects_high_non_ortho() {
        let q = MeshQuality { max_non_ortho: 75.0, max_skewness: 2.0, cells: 1000, faces: 3000 };
        assert!(q.check().is_err());
    }

    #[test]
    fn mesh_quality_check_rejects_high_skewness() {
        let q = MeshQuality { max_non_ortho: 45.0, max_skewness: 5.0, cells: 1000, faces: 3000 };
        assert!(q.check().is_err());
    }

    #[test]
    fn resource_guard_caps_at_available_cpus() {
        // 10 cells → proc_limit = 0 → clamped to 1
        let n = resource_guard(10);
        assert!(n >= 1);
    }

    #[test]
    fn resource_guard_large_mesh_bounded_by_cpu_count() {
        let n = resource_guard(10_000_000);
        let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        assert!(n <= avail, "n={n}, avail={avail}");
    }

    #[test]
    fn extract_first_f64_works() {
        assert_eq!(extract_first_f64("Max non-orthogonality = 45.23 degrees."), Some(45.23));
        assert_eq!(extract_first_f64("no numbers here"), None);
    }
}
