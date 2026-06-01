"""
raytrace_chords_stark_bins.py

Focused comparison of the StarkBroadenedLine model between:
  1. CHERAB raytracing  (total spectrum + Ti temperature-bin decomposition)
  2. Direct triangular-mesh integration with the same Stark-Zeeman-Doppler physics

CHERAB temperature masking strategy:
  For each Ti bin we temporarily replace the neutral D0 species' number_density
  Function3D on the existing plasma object with a masked interpolator built from
  sim_custom's TriangularMeshInterpolator.  The original plasma stays in the world
  the whole time — only the density function is swapped, so no plasma is
  created/destroyed per bin.

Chord: horizontal at Z = -1.0 m,  R in [1.2, 2.45] m,  looking in +R direction.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import h, c

# Ensure parent directory is in sys.path so we can import solps_tools.solps as solps, atomic, emission_profile
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(script_dir))

from raysect.optical import World, Ray, Point3D, Vector3D
from cherab.solps import load_solps_from_raw_output
from cherab.core.atomic import Line
from cherab.core.atomic.elements import deuterium
from cherab.core.model import ExcitationLine, StarkBroadenedLine
from cherab.openadas import OpenADAS

# Raysect helpers for wrapping a Python callable as a Function3D
try:
    from raysect.core.math.function.float.function2d.autowrap import PythonFunction2D
    from raysect.core.math.function.float.function3d.transform.cylindrical import AxisymmetricMapper
    _CHERAB_BINS_AVAILABLE = True
except ImportError:
    _CHERAB_BINS_AVAILABLE = False
    print("WARNING: PythonFunction2D / AxisymmetricMapper not importable — "
          "CHERAB temperature-bin traces will be skipped.")

from solps_tools.solps import SOLPS, TriangularMeshInterpolator
from solps_tools.emission_profile import gwidth, StarkHa, stark_zeeman_angle, _SIGMA2FWHM

# =============================================================================
# PATHS
# =============================================================================
mesh_file   = os.path.join(script_dir, 'data', 'example', 'b2fgmtry')
state_file  = os.path.join(script_dir, 'data', 'example', 'b2fstate')
fort44_file = os.path.join(script_dir, 'data', 'example', 'fort.44')
fort33_file = os.path.join(script_dir, 'data', 'example', 'fort.33')
fort34_file = os.path.join(script_dir, 'data', 'example', 'fort.34')

# =============================================================================
# TEMPERATURE BINS  (Ion Temperature Ti in eV)
# =============================================================================
TI_BINS = [
    (0,   10,      'Ti < 10 eV',        '#e03131'),
    (10,  30,      '10 ≤ Ti < 30 eV',  '#f76707'),
    (30,  100,     '30 ≤ Ti < 100 eV', '#1971c2'),
    (100, np.inf,  'Ti ≥ 100 eV',      '#2f9e44'),
]

# =============================================================================
# 1.  CHERAB SETUP
# =============================================================================
print("Loading CHERAB SOLPS data...")
sim = load_solps_from_raw_output(
    mesh_file_path=mesh_file,
    b2_state_file_path=state_file,
    eirene_fort44_file_path=fort44_file,
)

adas = OpenADAS(permit_extrapolation=True)
d_alpha = Line(deuterium, 0, (3, 2))

d_alpha_wavelength = 656.101          # nm (CHERAB Deuterium D-alpha)
min_wavelength     = d_alpha_wavelength - 2.5
max_wavelength     = d_alpha_wavelength + 2.5
spectral_bins      = 501

# Horizontal chord at Z = -1.0 m, looking in +R direction from R = 1.2
ray = Ray(
    origin=Point3D(1.2, 0.0, -1.0),
    direction=Vector3D(1.0, 0.0, 0.0),
    min_wavelength=min_wavelength,
    max_wavelength=max_wavelength,
    bins=spectral_bins,
)

# Build scene
world = World()
print("Creating total CHERAB plasma...")
plasma = sim.create_plasma()
plasma.atomic_data = adas
plasma.parent = world
plasma.models = [ExcitationLine(d_alpha, lineshape=StarkBroadenedLine)]

# --- Total CHERAB trace ---
print("Running CHERAB total StarkBroadenedLine raytrace...")
spec_total = ray.trace(world)
wavelengths    = spec_total.wavelengths
E_photon_arr   = h * c / (wavelengths * 1e-9)
ph_cherab_total = spec_total.samples / E_photon_arr
int_cherab_total = np.trapezoid(ph_cherab_total, wavelengths)

# =============================================================================
# 2.  CUSTOM SOLPS LOADING
# =============================================================================
print("Loading custom SOLPS class...")
sim_custom = SOLPS(mesh_file, state_file, fort44_file=fort44_file,
                   fort33_file=fort33_file, fort34_file=fort34_file)

ne_solps   = np.nan_to_num(sim_custom.electron_density,           nan=0.0)
Te_solps   = np.nan_to_num(sim_custom.electron_temperature,        nan=0.1)
Ti_solps   = np.nan_to_num(sim_custom.ion_temperature,             nan=0.1)
nD_solps   = np.nan_to_num(sim_custom.species_density[0],          nan=0.0)
b_tot_solps = np.nan_to_num(sim_custom.mesh.b_tot,                 nan=0.1)
b_R_solps  = np.nan_to_num(sim_custom.b_field_cylindrical[0],      nan=0.0)
# Neutral R-velocity (LOS component for a +R chord)
vD_R_solps = np.nan_to_num(sim_custom.velocities_cylindrical[0, 0, :, :], nan=0.0)

# PEC and excitation emissivity on the quad grid
print("Evaluating ADAS PEC on the quad grid...")
pec_fn     = adas.impact_excitation_pec(deuterium, 0, (3, 2))
pec_fn_vec = np.vectorize(lambda ne, te: pec_fn(ne, te))
pec_solps  = pec_fn_vec(ne_solps, Te_solps)
E_phot_cen = h * c / (d_alpha_wavelength * 1e-9)
emiss_ph   = pec_solps * ne_solps * nD_solps / E_phot_cen   # photons/m³/s

# =============================================================================
# 3.  CHERAB TEMPERATURE-BIN TRACES
#
#  Strategy: replace plasma.get_species(deuterium,0).number_density with a
#  masked TriangularMeshInterpolator wrapped as a raysect Function3D.
#  The original plasma stays in the world — only the density function is swapped.
# =============================================================================
print("Running CHERAB temperature-bin traces...")
ph_cherab_bins  = []
int_cherab_bins = []

if _CHERAB_BINS_AVAILABLE:
    d0_species       = plasma.get_species(deuterium, 0)
    original_nd_func = d0_species.number_density     # save original Function3D

    for ti_min, ti_max, label, color in TI_BINS:
        print(f"  CHERAB bin: {label}")
        # Mask nD using sim_custom Ti (full grid, guard cells intact)
        ti_mask  = (Ti_solps >= ti_min) & (Ti_solps < ti_max)
        nD_masked = np.where(ti_mask, nD_solps, 0.0)
        print(f"    mask cells: {ti_mask.sum()} / {ti_mask.size},  "
              f"nD_masked max: {nD_masked.max():.3e}")

        # Create masked interpolator on the sim_custom triangular mesh
        masked_interp = TriangularMeshInterpolator(
            grid_data=nD_masked, kind='linear', **sim_custom._common_interp_kwargs
        )

        # Wrap as a raysect Function3D via PythonFunction2D + AxisymmetricMapper.
        # AxisymmetricMapper converts (x,y,z) → (R=√(x²+y²), Z=z) before calling
        # the 2D function, which is what we need for a toroidally symmetric plasma.
        def _make_func3d(interp):
            def _nd_rz(r, z):
                v = interp.evaluate(np.array([r]), np.array([z]))[0]
                return float(0.0 if (np.isnan(v) or v < 0.0) else v)
            return AxisymmetricMapper(PythonFunction2D(_nd_rz))

        d0_species.number_density = _make_func3d(masked_interp)

        # Trace with the modified plasma (still in world)
        plasma.models = [ExcitationLine(d_alpha, lineshape=StarkBroadenedLine)]
        spec_bin = ray.trace(world)
        ph_bin   = spec_bin.samples / E_photon_arr
        ph_cherab_bins.append(ph_bin)
        int_cherab_bins.append(np.trapezoid(ph_bin, wavelengths))

    # Restore original number_density function
    d0_species.number_density = original_nd_func
    plasma.models = [ExcitationLine(d_alpha, lineshape=StarkBroadenedLine)]
else:
    # Fallback: fill with zeros so the rest of the script still runs
    ph_cherab_bins  = [np.zeros_like(ph_cherab_total) for _ in TI_BINS]
    int_cherab_bins = [0.0] * len(TI_BINS)

# =============================================================================
# 4.  DIRECT MESH CHORD INTERSECTIONS
# =============================================================================
print("Computing direct mesh chord intersections at Z = -1.0 m...")
Z_target = -1.0
R_start  =  1.2
R_end    =  2.45

triangles           = sim_custom.mesh.triangles
vertex_coords       = sim_custom.mesh.vertex_coords
triangle_to_grid_map = sim_custom.mesh.triangle_to_grid_map

segments = []
for tri_idx in range(len(triangles)):
    v0, v1, v2 = triangles[tri_idx]
    Z0 = vertex_coords[v0, 1]
    Z1 = vertex_coords[v1, 1]
    Z2 = vertex_coords[v2, 1]
    if min(Z0, Z1, Z2) > Z_target or max(Z0, Z1, Z2) < Z_target:
        continue
    R0 = vertex_coords[v0, 0]
    R1 = vertex_coords[v1, 0]
    R2 = vertex_coords[v2, 0]

    pts = []
    for Za, Zb, Ra, Rb in [(Z0, Z1, R0, R1), (Z1, Z2, R1, R2), (Z2, Z0, R2, R0)]:
        if (Za - Z_target) * (Zb - Z_target) < 0:
            pts.append(Ra + (Rb - Ra) * (Z_target - Za) / (Zb - Za))
        if Za == Z_target:
            pts.append(Ra)
        if Zb == Z_target:
            pts.append(Rb)

    unique_pts = []
    for p in sorted(pts):
        if not unique_pts or (p - unique_pts[-1]) > 1e-11:
            unique_pts.append(p)

    if len(unique_pts) == 2:
        R_min = max(R_start, unique_pts[0])
        R_max = min(R_end,   unique_pts[1])
        if R_max > R_min:
            iy, ix = triangle_to_grid_map[tri_idx]
            segments.append({'ds': R_max - R_min,
                              'R_mid': 0.5 * (R_min + R_max),
                              'iy': iy, 'ix': ix})

segments.sort(key=lambda s: s['R_mid'])
print(f"  Found {len(segments)} intersection segments.")

# Vectorise segment data
iy_vals  = np.array([s['iy']    for s in segments], dtype=int)
ix_vals  = np.array([s['ix']    for s in segments], dtype=int)
ds_vals  = np.array([s['ds']    for s in segments])
r_mids   = np.array([s['R_mid'] for s in segments])

ne_seg    = ne_solps[iy_vals,   ix_vals]
Ti_seg    = Ti_solps[iy_vals,   ix_vals]
b_tot_seg = b_tot_solps[iy_vals, ix_vals]
b_R_seg   = b_R_solps[iy_vals,  ix_vals]
vD_R_seg  = vD_R_solps[iy_vals,  ix_vals]
E_seg     = emiss_ph[iy_vals,   ix_vals]

# =============================================================================
# 5.  DIRECT MESH SPECTRAL INTEGRATION  (total + Ti bins)
# =============================================================================
print("Integrating direct mesh spectral profiles...")
dlam = np.linspace(-2.5, 2.5, 401)

def integrate_segments(mask):
    """Integrate the Stark-Zeeman-Doppler profile over a boolean mask of segments."""
    spectrum = np.zeros_like(dlam)
    for i in np.where(mask)[0]:
        if ne_seg[i] <= 0 or E_seg[i] <= 0:
            continue
        # Bulk Doppler shift: neutral R-velocity projected on LOS (+R direction)
        x0 = d_alpha_wavelength * vD_R_seg[i] / c
        sigma = gwidth(Ti_seg[i], d_alpha_wavelength)
        gamma = StarkHa(ne_seg[i])
        contrib = E_seg[i] * ds_vals[i] / (4.0 * np.pi)
        B = b_tot_seg[i]
        cos_theta = np.clip(b_R_seg[i] / B if B > 0 else 0.0, -1.0, 1.0)
        spectrum += stark_zeeman_angle(
            dlam, contrib, x0,
            _SIGMA2FWHM * sigma, 2.0 * gamma,
            B, cos_theta**2,
        )
    return spectrum

direct_total    = integrate_segments(np.ones(len(segments), dtype=bool))
int_direct_total = np.trapezoid(direct_total, dlam)

direct_bins     = []
int_direct_bins = []
for ti_min, ti_max, label, color in TI_BINS:
    seg_mask = (Ti_seg >= ti_min) & (Ti_seg < ti_max)
    prof     = integrate_segments(seg_mask)
    direct_bins.append(prof)
    int_direct_bins.append(np.trapezoid(prof, dlam))

# =============================================================================
# 6.  COMPARISON TABLE
# =============================================================================
print("\n" + "="*72)
print("  STARKBROADENEDLINE – Ti TEMPERATURE BIN DECOMPOSITION")
print("="*72)
print(f"{'Bin':<24} {'CHERAB (ph/s/sr/m²)':>22} {'Direct Mesh':>22} {'Ratio':>8}")
print("-"*72)
def _pct(a, b):
    return a / b if b > 0 else float('nan')
print(f"{'TOTAL':<24} {int_cherab_total:>22.4e} {int_direct_total:>22.4e} "
      f"{_pct(int_direct_total, int_cherab_total):>8.4f}")
for i, (_, _, label, _) in enumerate(TI_BINS):
    r = _pct(int_direct_bins[i], int_cherab_bins[i])
    print(f"  {label:<22} {int_cherab_bins[i]:>22.4e} {int_direct_bins[i]:>22.4e} {r:>8.4f}")
print("="*72 + "\n")

# =============================================================================
# 7.  PLOT
# =============================================================================
print("Generating 2-panel comparison plot...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), layout='constrained',
                                sharey=True, sharex=True)

# --- Panel 1: CHERAB ---
ax1.plot(wavelengths - d_alpha_wavelength, ph_cherab_total,
         color='black', lw=2.5, label='Total', zorder=5)
for i, (_, _, label, color) in enumerate(TI_BINS):
    ax1.plot(wavelengths - d_alpha_wavelength, ph_cherab_bins[i],
             color=color, lw=1.8, linestyle='--', label=label)
ax1.set_yscale('log')
ax1.set_xlim(-2.5, 2.5)
ax1.set_ylim(1e10, 1e19)
ax1.set_xlabel('Wavelength Shift (nm)', fontsize=11)
ax1.set_ylabel('Spectral Brightness  (photons / s / m² / sr / nm)', fontsize=11)
ax1.set_title('CHERAB  –  StarkBroadenedLine\n'
              'Chord: Z = −1.0 m  (nD masked per Ti bin)', fontsize=11, fontweight='bold')
ax1.grid(True, which='both', ls=':', alpha=0.5)
ax1.legend(fontsize=9)

# --- Panel 2: Direct Mesh ---
ax2.plot(dlam, direct_total,
         color='black', lw=2.5, label='Total', zorder=5)
for i, (_, _, label, color) in enumerate(TI_BINS):
    ax2.plot(dlam, direct_bins[i],
             color=color, lw=1.8, linestyle='--', label=label)
ax2.set_yscale('log')
ax2.set_xlabel('Wavelength Shift (nm)', fontsize=11)
ax2.set_title('Direct Mesh  –  Stark-Zeeman-Doppler\n'
              'Chord: Z = −1.0 m  (Ti bin via segment Ti)', fontsize=11, fontweight='bold')
ax2.grid(True, which='both', ls=':', alpha=0.5)
ax2.legend(fontsize=9)

plt.show()
