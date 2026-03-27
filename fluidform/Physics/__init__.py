"""
FluidForm Physics layer — analytical thermodynamics and fluid mechanics models.

Modules (implement in dependency order):
  gas_models        — CaloricallyPerfectGas, Van der Waals, Peng-Robinson EOS
  isentropic_flow   — Mach ratios, A/A*, throat sizing, CF, Isp
  shock_models      — Normal shock, oblique shock, Prandtl-Meyer expansion
  heat_transfer     — Bartz correlation, Dittus-Boelter, 1-D wall resistance
  pipe_hydraulics   — Darcy-Weisbach, Colebrook-White, choked orifice, injector
  combustion        — Frozen equilibrium, O/F sweep, propellant library
  nozzle_design     — Rao parabolic bell, conical, full [(r,z)] contour
"""
