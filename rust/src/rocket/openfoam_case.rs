//! OpenFOAM case generation for rocket engine CFD simulation.
//!
//! Generates a complete directory tree consumed by `rhoCentralFoam` (supersonic)
//! or `rhoSimpleFoam` (subsonic/transsonic).  No OpenFOAM installation is needed
//! to generate the case; the solver is invoked separately by `runner.rs`.
//!
//! Directory layout produced by [`OpenFoamCase::write`]:
//!
//! ```text
//! <output_dir>/
//!   0/
//!     p       U       T       k       omega
//!   constant/
//!     thermophysicalProperties
//!     turbulenceProperties
//!     triSurface/
//!       fluid_domain.stl
//!   system/
//!     blockMeshDict
//!     snappyHexMeshDict
//!     controlDict
//!     fvSchemes
//!     fvSolution
//!     decomposeParDict
//! ```

use std::path::Path;
use anyhow::{Context, Result};
use std::fs;

use super::engine::{DivergentProfileParams, EngineParams};
use super::RocketEngine;

// ─────────────────────────────────────────────────────────────────────────────
//  SOLVER SELECTION
// ─────────────────────────────────────────────────────────────────────────────

/// Solver chosen based on the isentropic exit Mach number.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OFSolver {
    /// Compressible; used when Ma_exit > 1.0.
    RhoCentralFoam,
    /// Steady-state compressible RANS; used when Ma_exit ≤ 1.0.
    RhoSimpleFoam,
}

impl OFSolver {
    pub fn name(self) -> &'static str {
        match self {
            Self::RhoCentralFoam => "rhoCentralFoam",
            Self::RhoSimpleFoam  => "rhoSimpleFoam",
        }
    }
}

/// Select solver from engine params; computes isentropic Ma_exit from
/// area ratio and specific-heat ratio γ.
pub fn select_solver(params: &EngineParams) -> OFSolver {
    let area_ratio = (params.exit_radius / params.throat_radius).powi(2);
    let ma_exit = isentropic_mach(area_ratio, params.gamma, 50);
    if ma_exit > 1.0 {
        OFSolver::RhoCentralFoam
    } else {
        OFSolver::RhoSimpleFoam
    }
}

/// Iterative Newton solver for the isentropic area–Mach relation:
/// `A/A* = (2/(γ+1) * (1 + (γ-1)/2 * Ma²)) ^ ((γ+1)/(2(γ-1))) / Ma`
fn isentropic_mach(area_ratio: f32, gamma: f32, max_iter: u32) -> f32 {
    let g = gamma;
    let exp = (g + 1.0) / (2.0 * (g - 1.0));
    let k   = 2.0 / (g + 1.0);
    // Start from Ma=2 (supersonic branch)
    let mut ma = 2.0_f32;
    for _ in 0..max_iter {
        let a_over_astar = (k * (1.0 + (g - 1.0) / 2.0 * ma * ma)).powf(exp) / ma;
        let f  = a_over_astar - area_ratio;
        // Derivative dF/dMa
        let da = (k * (1.0 + (g - 1.0) / 2.0 * ma * ma)).powf(exp - 1.0)
                 * k * (g - 1.0) * ma
                 * exp / ma
                 - a_over_astar / ma;
        let step = f / da;
        ma -= step;
        if step.abs() < 1e-6 { break; }
    }
    ma.max(0.1)
}

/// Sutherland viscosity coefficients from chamber temperature and molecular weight.
fn sutherland_coeffs(t_c_k: f32, mol_weight: f32) -> (f32, f32) {
    // Estimate from air-like correlation scaled by molecular weight ratio
    let as_ref = 1.458e-6_f32;   // kg/(m·s·K^0.5) for air
    let ts_ref = 110.4_f32;      // K  Sutherland temp for air
    let mw_air = 0.029_f32;      // kg/mol
    let scale = (mw_air / mol_weight).sqrt();
    let ts = ts_ref * (t_c_k / 300.0).sqrt(); // rough scaling
    (as_ref * scale, ts)
}

// ─────────────────────────────────────────────────────────────────────────────
//  CASE BUILDER
// ─────────────────────────────────────────────────────────────────────────────

pub struct OpenFoamCase<'a> {
    pub params:  &'a EngineParams,
    pub engine:  &'a RocketEngine,
    pub solver:  OFSolver,
    /// Number of MPI processes (0 = auto from available CPUs).
    pub n_procs: usize,
    /// Path to the fluid_domain.stl (already exported by Phase 2).
    pub stl_path: String,
    /// Ambient pressure (Pa) for nozzle exit boundary condition.
    pub p_ambient_pa: f32,
}

impl<'a> OpenFoamCase<'a> {
    pub fn new(params: &'a EngineParams, engine: &'a RocketEngine, stl_path: &str) -> Self {
        let solver = select_solver(params);
        let n_procs = num_cpus();
        Self {
            params,
            engine,
            solver,
            n_procs,
            stl_path: stl_path.to_string(),
            p_ambient_pa: 101_325.0,
        }
    }

    /// Write the full case directory tree to `output_dir`.
    ///
    /// Creates all subdirectories and files.  Copies (or symlinks) the STL into
    /// `constant/triSurface/fluid_domain.stl`.
    pub fn write(&self, output_dir: &Path) -> Result<()> {
        // Probe OpenFOAM version
        check_openfoam_version()?;

        let dirs = [
            output_dir.join("0"),
            output_dir.join("constant/triSurface"),
            output_dir.join("system"),
        ];
        for d in &dirs {
            fs::create_dir_all(d)
                .with_context(|| format!("Failed to create directory {:?}", d))?;
        }

        // ── Copy STL ────────────────────────────────────────────────────────
        let stl_dest = output_dir.join("constant/triSurface/fluid_domain.stl");
        fs::copy(&self.stl_path, &stl_dest)
            .with_context(|| format!("Failed to copy STL from '{}' to {:?}", self.stl_path, stl_dest))?;

        // ── 0/ ───────────────────────────────────────────────────────────────
        self.write_file(output_dir, "0/p",     &self.gen_p())?;
        self.write_file(output_dir, "0/U",     &self.gen_u())?;
        self.write_file(output_dir, "0/T",     &self.gen_t())?;
        self.write_file(output_dir, "0/k",     &self.gen_k())?;
        self.write_file(output_dir, "0/omega", &self.gen_omega())?;

        // ── constant/ ────────────────────────────────────────────────────────
        self.write_file(output_dir, "constant/thermophysicalProperties",
                        &self.gen_thermo_props())?;
        self.write_file(output_dir, "constant/turbulenceProperties",
                        &self.gen_turbulence_props())?;

        // ── system/ ──────────────────────────────────────────────────────────
        self.write_file(output_dir, "system/blockMeshDict",      &self.gen_block_mesh_dict())?;
        self.write_file(output_dir, "system/snappyHexMeshDict",  &self.gen_snappy_dict())?;
        self.write_file(output_dir, "system/controlDict",        &self.gen_control_dict())?;
        self.write_file(output_dir, "system/fvSchemes",          &self.gen_fv_schemes())?;
        self.write_file(output_dir, "system/fvSolution",         &self.gen_fv_solution())?;
        self.write_file(output_dir, "system/decomposeParDict",   &self.gen_decompose_par_dict())?;

        log::info!("OpenFOAM case written to {:?}", output_dir);
        log::info!("  Solver:  {}", self.solver.name());
        log::info!("  nProcs:  {}", self.n_procs);
        log::info!("  STL:     constant/triSurface/fluid_domain.stl");
        Ok(())
    }

    fn write_file(&self, base: &Path, rel: &str, content: &str) -> Result<()> {
        let path = base.join(rel);
        fs::write(&path, content)
            .with_context(|| format!("Failed to write {:?}", path))
    }

    // ── OF header boilerplate ────────────────────────────────────────────────

    fn of_header(&self, class: &str, object: &str) -> String {
        format!(
r#"FoamFile
{{
    version     2.0;
    format      ascii;
    class       {};
    object      {};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
"#,
            class, object
        )
    }

    // ── 0/p ─────────────────────────────────────────────────────────────────

    fn gen_p(&self) -> String {
        let p_c = self.params.p_c_pa;
        let p_a = self.p_ambient_pa;
        format!(
            "{}\ndimensions      [1 -1 -2 0 0 0 0];\n\ninternalField   uniform {p_c};\n\nboundaryField\n{{\n    inlet\n    {{\n        type            totalPressure;\n        p0              uniform {p_c};\n    }}\n    outlet\n    {{\n        type            waveTransmissive;\n        field           p;\n        psi             thermo:psi;\n        gamma           {};\n        fieldInf        {p_a};\n        lInf            0.1;\n        value           uniform {p_a};\n    }}\n    nozzleWall\n    {{\n        type            zeroGradient;\n    }}\n}}\n",
            self.of_header("volScalarField", "p"),
            self.params.gamma,
        )
    }

    // ── 0/U ─────────────────────────────────────────────────────────────────

    fn gen_u(&self) -> String {
        // Estimate inlet velocity from continuity: U = m_dot / (rho * A_inlet)
        let a_inlet = std::f32::consts::PI * self.params.chamber_radius.powi(2);
        let rho_c = self.params.p_c_pa / (self.params.r_gas * self.params.t_c_k);
        let u_inlet = self.params.mass_flow_kg_s / (rho_c * a_inlet);
        format!(
            "{}\ndimensions      [0 1 -1 0 0 0 0];\n\ninternalField   uniform (0 {u_inlet:.3} 0);\n\nboundaryField\n{{\n    inlet\n    {{\n        type            pressureInletVelocity;\n        value           uniform (0 {u_inlet:.3} 0);\n    }}\n    outlet\n    {{\n        type            inletOutlet;\n        inletValue      uniform (0 0 0);\n        value           uniform (0 0 0);\n    }}\n    nozzleWall\n    {{\n        type            noSlip;\n    }}\n}}\n",
            self.of_header("volVectorField", "U"),
        )
    }

    // ── 0/T ─────────────────────────────────────────────────────────────────

    fn gen_t(&self) -> String {
        let t_c = self.params.t_c_k;
        format!(
            "{}\ndimensions      [0 0 0 1 0 0 0];\n\ninternalField   uniform {t_c};\n\nboundaryField\n{{\n    inlet\n    {{\n        type            fixedValue;\n        value           uniform {t_c};\n    }}\n    outlet\n    {{\n        type            zeroGradient;\n    }}\n    nozzleWall\n    {{\n        type            zeroGradient;\n    }}\n}}\n",
            self.of_header("volScalarField", "T"),
        )
    }

    // ── 0/k ─────────────────────────────────────────────────────────────────

    fn gen_k(&self) -> String {
        let a_inlet = std::f32::consts::PI * self.params.chamber_radius.powi(2);
        let rho_c = self.params.p_c_pa / (self.params.r_gas * self.params.t_c_k);
        let u_ref = self.params.mass_flow_kg_s / (rho_c * a_inlet);
        // k = 1.5 * (I * U)^2  where I = 0.05 (5% turbulent intensity)
        let k_inlet = 1.5 * (0.05 * u_ref).powi(2);
        format!(
            "{}\ndimensions      [0 2 -2 0 0 0 0];\n\ninternalField   uniform {k_inlet:.6};\n\nboundaryField\n{{\n    inlet\n    {{\n        type            turbulentIntensityKineticEnergyInlet;\n        intensity       0.05;\n        value           uniform {k_inlet:.6};\n    }}\n    outlet\n    {{\n        type            zeroGradient;\n    }}\n    nozzleWall\n    {{\n        type            kqRWallFunction;\n        value           uniform {k_inlet:.6};\n    }}\n}}\n",
            self.of_header("volScalarField", "k"),
        )
    }

    // ── 0/omega ──────────────────────────────────────────────────────────────

    fn gen_omega(&self) -> String {
        // omega = k^0.5 / (C_mu^0.25 * L)  where L = 0.07 * D_chamber
        let d_c = 2.0 * self.params.chamber_radius;
        let l_t = 0.07 * d_c;
        let a_inlet = std::f32::consts::PI * self.params.chamber_radius.powi(2);
        let rho_c = self.params.p_c_pa / (self.params.r_gas * self.params.t_c_k);
        let u_ref = self.params.mass_flow_kg_s / (rho_c * a_inlet);
        let k_inlet = 1.5 * (0.05 * u_ref).powi(2);
        let omega_inlet = k_inlet.sqrt() / (0.09_f32.powf(0.25) * l_t);
        format!(
            "{}\ndimensions      [0 0 -1 0 0 0 0];\n\ninternalField   uniform {omega_inlet:.3};\n\nboundaryField\n{{\n    inlet\n    {{\n        type            turbulentMixingLengthFrequencyInlet;\n        mixingLength    {l_t:.6};\n        value           uniform {omega_inlet:.3};\n    }}\n    outlet\n    {{\n        type            zeroGradient;\n    }}\n    nozzleWall\n    {{\n        type            omegaWallFunction;\n        value           uniform {omega_inlet:.3};\n    }}\n}}\n",
            self.of_header("volScalarField", "omega"),
        )
    }

    // ── constant/thermophysicalProperties ────────────────────────────────────

    fn gen_thermo_props(&self) -> String {
        let mol_weight_g = 1000.0 * self.params.r_gas.recip() * 8.314; // M = R_universal / R_specific
        let (as_, ts) = sutherland_coeffs(self.params.t_c_k, mol_weight_g / 1000.0);
        // Cp from gamma and R: Cp = gamma * R / (gamma - 1)
        let cp = self.params.gamma * self.params.r_gas / (self.params.gamma - 1.0);
        format!(
            "{}\nthermophysicalProperties\n{{\n    thermoType\n    {{\n        type            hePsiThermo;\n        mixture         pureMixture;\n        transport       sutherland;\n        thermo          janaf;\n        equationOfState perfectGas;\n        specie          specie;\n        energy          sensibleEnthalpy;\n    }}\n\n    mixture\n    {{\n        specie\n        {{\n            nMoles          1;\n            molWeight       {mol_weight_g:.2};\n        }}\n        thermodynamics\n        {{\n            Tlow            200;\n            Thigh           6000;\n            Tcommon         1000;\n            // NASA 9-coeff Cp(T) — simplified 2-piece polynomial\n            // Low range  (200–1000 K)\n            lowCpCoeffs     ( {:.6e} 0 0 0 0 0 0 );\n            // High range (1000–6000 K)\n            highCpCoeffs    ( {:.6e} 0 0 0 0 0 0 );\n        }}\n        transport\n        {{\n            As              {as_:.4e};\n            Ts              {ts:.2};\n        }}\n    }}\n}}\n",
            self.of_header("dictionary", "thermophysicalProperties"),
            cp / self.params.r_gas,  // scaled for janaf format (Cp/R)
            cp / self.params.r_gas,
        )
    }

    // ── constant/turbulenceProperties ────────────────────────────────────────

    fn gen_turbulence_props(&self) -> String {
        format!(
            "{}\nsimulationType  RAS;\n\nRAS\n{{\n    RASModel        kOmegaSST;\n    turbulence      on;\n    printCoeffs     on;\n}}\n",
            self.of_header("dictionary", "turbulenceProperties"),
        )
    }

    // ── system/blockMeshDict ─────────────────────────────────────────────────

    fn gen_block_mesh_dict(&self) -> String {
        // Build a background Cartesian hex mesh that encloses the engine AABB + 20%
        let (bb_lo, bb_hi) = self.engine.aabb();
        let margin = 0.2;
        let lo = bb_lo - (bb_hi - bb_lo) * margin;
        let hi = bb_hi + (bb_hi - bb_lo) * margin;
        // ~50 cells per axis (snappyHexMesh refines further)
        let nx = 50_u32;
        let ny = 50_u32;
        let nz = 50_u32;
        format!(
            "{}\nconvertToMeters 1;\n\nvertices\n(\n    ({:.4} {:.4} {:.4})\n    ({:.4} {:.4} {:.4})\n    ({:.4} {:.4} {:.4})\n    ({:.4} {:.4} {:.4})\n    ({:.4} {:.4} {:.4})\n    ({:.4} {:.4} {:.4})\n    ({:.4} {:.4} {:.4})\n    ({:.4} {:.4} {:.4})\n);\n\nblocks\n(\n    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1)\n);\n\nedges ();\n\nboundary\n(\n    background\n    {{\n        type patch;\n        faces ( (0 3 2 1) (4 5 6 7) (0 1 5 4) (2 3 7 6) (0 4 7 3) (1 2 6 5) );\n    }}\n);\n\nmergePatchPairs ();\n",
            self.of_header("dictionary", "blockMeshDict"),
            lo.x, lo.y, lo.z,
            hi.x, lo.y, lo.z,
            hi.x, hi.y, lo.z,
            lo.x, hi.y, lo.z,
            lo.x, lo.y, hi.z,
            hi.x, lo.y, hi.z,
            hi.x, hi.y, hi.z,
            lo.x, hi.y, hi.z,
        )
    }

    // ── system/snappyHexMeshDict ──────────────────────────────────────────────

    fn gen_snappy_dict(&self) -> String {
        format!(
            "{}\ncastellatedMesh true;\nsnap            true;\naddLayers       true;\n\ngeometry\n{{\n    fluidDomain\n    {{\n        type triSurfaceMesh;\n        file \"fluid_domain.stl\";\n    }}\n}}\n\ncastellatedMeshControls\n{{\n    maxLocalCells       1000000;\n    maxGlobalCells      2000000;\n    minRefinementCells  0;\n    nCellsBetweenLevels 3;\n    features            ();\n    refinementSurfaces\n    {{\n        fluidDomain\n        {{\n            level (3 4);\n            patchInfo {{ type wall; }}\n        }}\n    }}\n    refinementRegions\n    {{\n        fluidDomain\n        {{\n            mode inside;\n            levels ((4 4));\n        }}\n    }}\n    locationInMesh ({:.6} {:.6} {:.6});\n    allowFreeStandingZoneFaces true;\n}}\n\nsnapControls\n{{\n    nSmoothPatch        3;\n    tolerance           2.0;\n    nSolveIter          30;\n    nRelaxIter          5;\n}}\n\naddLayersControls\n{{\n    relativeSizes       true;\n    layers\n    {{\n        nozzleWall {{ nSurfaceLayers 5; }}\n    }}\n    expansionRatio      1.3;\n    finalLayerThickness 0.3;\n    minThickness        0.1;\n    nGrow               0;\n    featureAngle        60;\n    nRelaxIter          3;\n    nSmoothSurfaceNormals 1;\n    nSmoothNormals      3;\n    nSmoothThickness    10;\n    maxFaceThicknessRatio 0.5;\n    maxThicknessToMedialRatio 0.3;\n    minMedianAxisAngle  90;\n    nBufferCellsNoExtrude 0;\n    nLayerIter          50;\n}}\n\nmeshQualityControls\n{{\n    maxNonOrtho         70;\n    maxBoundarySkewness 20;\n    maxInternalSkewness 4;\n    maxConcave          80;\n    minVol              1e-13;\n    minTetQuality       1e-30;\n    minArea             -1;\n    minTwist            0.02;\n    minDeterminant      0.001;\n    minFaceWeight       0.05;\n    minVolRatio         0.01;\n    minTriangleTwist    -1;\n    nSmoothScale        4;\n    errorReduction      0.75;\n}}\n\nwriteFlags ( scalarLevels layerSets layerFields );\nmergeToleranceFraction 1e-6;\n",
            self.of_header("dictionary", "snappyHexMeshDict"),
            // Seed point: chamber centreline (inside flow path)
            0.0_f32,
            self.engine.chamber.y_bottom * 0.5 + self.engine.chamber.y_top * 0.5,
            0.0_f32,
        )
    }

    // ── system/controlDict ───────────────────────────────────────────────────

    fn gen_control_dict(&self) -> String {
        format!(
            "{}\napplication     {};\n\nstartFrom       startTime;\nstartTime       0;\nstopAt          endTime;\nendTime         2000;\n\ndeltaT          1;\n\nwriteControl    timeStep;\nwriteInterval   100;\n\npurgeWrite      3;\nwriteFormat     binary;\nwritePrecision  8;\nwriteCompression off;\n\ntimeFormat      general;\ntimePrecision   6;\n\nrunTimeModifiable true;\n\nfunctions\n{{\n    residuals\n    {{\n        type            residuals;\n        libs            ( utilityFunctionObjects );\n        writeControl    timeStep;\n        writeInterval   1;\n        fields          ( p U T );\n    }}\n    flowRatePatch\n    {{\n        type            surfaceFieldValue;\n        libs            ( fieldFunctionObjects );\n        writeControl    timeStep;\n        writeInterval   10;\n        regionType      patch;\n        name            inlet;\n        operation       sum;\n        fields          ( phi );\n    }}\n    exitPatchData\n    {{\n        type            surfaceFieldValue;\n        libs            ( fieldFunctionObjects );\n        writeControl    timeStep;\n        writeInterval   10;\n        regionType      patch;\n        name            outlet;\n        operation       areaAverage;\n        fields          ( p U T );\n    }}\n}}\n",
            self.of_header("dictionary", "controlDict"),
            self.solver.name(),
        )
    }

    // ── system/fvSchemes ─────────────────────────────────────────────────────

    fn gen_fv_schemes(&self) -> String {
        let (ddtScheme, divScheme) = match self.solver {
            OFSolver::RhoCentralFoam => (
                "Euler",
                "Gauss limitedLinear 1",
            ),
            OFSolver::RhoSimpleFoam => (
                "steadyState",
                "Gauss linearUpwind grad(U)",
            ),
        };
        format!(
            "{}\nddtSchemes     {{ default {ddtScheme}; }}\n\ngradSchemes\n{{\n    default         Gauss linear;\n    grad(U)         cellLimited Gauss linear 1;\n}}\n\ndivSchemes\n{{\n    default         none;\n    div(phi,U)      {divScheme};\n    div(phi,e)      Gauss limitedLinear 1;\n    div(phi,k)      Gauss limitedLinear 1;\n    div(phi,omega)  Gauss limitedLinear 1;\n    div(phiv,p)     Gauss limitedLinear 1;\n    div((muEff*dev2(T(grad(U))))) Gauss linear;\n}}\n\nlaplacianSchemes {{ default Gauss linear corrected; }}\n\ninterpolationSchemes {{ default linear; }}\n\nsnGradSchemes {{ default corrected; }}\n",
            self.of_header("dictionary", "fvSchemes"),
        )
    }

    // ── system/fvSolution ────────────────────────────────────────────────────

    fn gen_fv_solution(&self) -> String {
        format!(
            "{}\nsolvers\n{{\n    p\n    {{\n        solver          GAMG;\n        tolerance       1e-7;\n        relTol          0.01;\n        smoother        GaussSeidel;\n    }}\n    U\n    {{\n        solver          PBiCGStab;\n        preconditioner  DILU;\n        tolerance       1e-7;\n        relTol          0.1;\n    }}\n    \"(T|k|omega)\"\n    {{\n        solver          PBiCGStab;\n        preconditioner  DILU;\n        tolerance       1e-7;\n        relTol          0.1;\n    }}\n}}\n\nSIMPLE\n{{\n    nNonOrthogonalCorrectors 1;\n    consistent               yes;\n    residualControl\n    {{\n        p    1e-4;\n        U    1e-4;\n        T    1e-4;\n    }}\n}}\n\nrelaxationFactors\n{{\n    equations\n    {{\n        U       0.9;\n        T       0.9;\n        k       0.7;\n        omega   0.7;\n    }}\n}}\n",
            self.of_header("dictionary", "fvSolution"),
        )
    }

    // ── system/decomposeParDict ──────────────────────────────────────────────

    fn gen_decompose_par_dict(&self) -> String {
        format!(
            "{}\nnumberOfSubdomains {};\n\nmethod          scotch;\n\nscotchCoeffs\n{{\n    processorWeights ();\n}}\n\ndistributed     no;\nroots           ();\n",
            self.of_header("dictionary", "decomposeParDict"),
            self.n_procs,
        )
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  HELPERS
// ─────────────────────────────────────────────────────────────────────────────

/// Returns the available logical CPU count (for decomposeParDict).
fn num_cpus() -> usize {
    // Use std::thread::available_parallelism (stable since Rust 1.59)
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

/// Probe `$FOAM_API` environment variable; return `Err` if < 2212.
///
/// Silently succeeds if OpenFOAM is not installed (variable not set), since
/// the case generation itself doesn't require OF to be present.
pub fn check_openfoam_version() -> Result<()> {
    if let Ok(api) = std::env::var("FOAM_API") {
        let version: u32 = api.trim().parse().unwrap_or(0);
        if version > 0 && version < 2212 {
            anyhow::bail!(
                "OpenFOAM version {} detected (FOAM_API={api}); version ≥ 2212 is required",
                version
            );
        }
        log::info!("OpenFOAM FOAM_API={api}");
    } else {
        log::debug!("FOAM_API not set — assuming OpenFOAM is not installed (case generation only)");
    }
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocket::{EngineParams, RocketEngine};

    // Helper: build case without copying STL (use /dev/null as dummy)
    fn build_case<'a>(params: &'a EngineParams, engine: &'a RocketEngine) -> OpenFoamCase<'a> {
        OpenFoamCase {
            params,
            engine,
            solver:       select_solver(params),
            n_procs:      4,
            stl_path:     "/dev/null".to_string(),
            p_ambient_pa: 101_325.0,
        }
    }

    #[test]
    fn solver_selection_supersonic() {
        let params = EngineParams::one_kilonewton();
        // exit/throat area ratio = (0.050/0.012)^2 ≈ 17.4 → supersonic
        assert_eq!(select_solver(&params), OFSolver::RhoCentralFoam);
    }

    #[test]
    fn all_expected_files_written() {
        let params = EngineParams::one_kilonewton();
        let engine = RocketEngine::from_params(&params);
        let tmp    = tempfile::TempDir::new().unwrap();

        let case = build_case(&params, &engine);
        // Write without STL copy (use a real dummy file)
        let stl_path = tmp.path().join("dummy.stl");
        std::fs::write(&stl_path, b"").unwrap();
        let case = OpenFoamCase {
            stl_path: stl_path.to_string_lossy().to_string(),
            ..case
        };

        case.write(tmp.path()).unwrap();

        for rel in &[
            "0/p", "0/U", "0/T", "0/k", "0/omega",
            "constant/thermophysicalProperties",
            "constant/turbulenceProperties",
            "constant/triSurface/fluid_domain.stl",
            "system/blockMeshDict",
            "system/snappyHexMeshDict",
            "system/controlDict",
            "system/fvSchemes",
            "system/fvSolution",
            "system/decomposeParDict",
        ] {
            let p = tmp.path().join(rel);
            assert!(p.exists(), "Missing expected file: {rel}");
        }
    }

    #[test]
    fn block_mesh_dict_encloses_engine_aabb() {
        let params = EngineParams::one_kilonewton();
        let engine = RocketEngine::from_params(&params);
        let case   = build_case(&params, &engine);

        let dict = case.gen_block_mesh_dict();

        let (bb_lo, bb_hi) = engine.aabb();
        // Check that AABB min/max coordinates appear in the dict (with 20% margin)
        let margin = 0.2;
        let lo = bb_lo - (bb_hi - bb_lo) * margin;
        let hi = bb_hi + (bb_hi - bb_lo) * margin;

        // All 8 vertices should encode lo.x, lo.y, lo.z, hi.x, hi.y, hi.z
        // Quick sanity: string contains expected x values
        assert!(dict.contains(&format!("{:.4}", lo.x)),
                "blockMeshDict missing lo.x = {:.4}", lo.x);
        assert!(dict.contains(&format!("{:.4}", hi.x)),
                "blockMeshDict missing hi.x = {:.4}", hi.x);
    }

    #[test]
    fn snappy_stl_path_correct() {
        let params = EngineParams::one_kilonewton();
        let engine = RocketEngine::from_params(&params);
        let case   = build_case(&params, &engine);

        let dict = case.gen_snappy_dict();
        assert!(dict.contains("fluid_domain.stl"),
                "snappyHexMeshDict must reference fluid_domain.stl");
    }

    #[test]
    fn openfoam_version_check_passes_without_env() {
        // FOAM_API not set → should succeed
        std::env::remove_var("FOAM_API");
        assert!(check_openfoam_version().is_ok());
    }

    #[test]
    fn openfoam_version_check_fails_old_version() {
        std::env::set_var("FOAM_API", "2106");
        let result = check_openfoam_version();
        std::env::remove_var("FOAM_API");
        assert!(result.is_err(), "should reject FOAM_API=2106 (< 2212)");
    }
}
