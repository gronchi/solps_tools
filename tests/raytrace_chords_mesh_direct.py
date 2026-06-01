import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.collections import LineCollection
from scipy.constants import h, c

# Ensure parent directory is in sys.path so we can import solps_tools.solps as solps, atomic, emission_profile
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(script_dir))

from raysect.optical import World, Ray, Point3D, Vector3D
from cherab.solps import load_solps_from_raw_output
from cherab.core.atomic import Line
from cherab.core.atomic.elements import deuterium
from cherab.core.model import ExcitationLine, StarkBroadenedLine, ParametrisedZeemanTriplet
from cherab.openadas import OpenADAS

# Import from our custom SOLPS class and physics functions
from solps_tools.solps import SOLPS, TriangularMeshInterpolator
from solps_tools.atomic import Line as CustomLine
from solps_tools.emission_profile import ParametrisedZeemanTriplet as custom_ParametrisedZeemanTriplet, StarkBroadenedProfile

# Paths to raw SOLPS output files
mesh_file = os.path.join(script_dir, 'data', 'example', 'b2fgmtry')
state_file = os.path.join(script_dir, 'data', 'example', 'b2fstate')
fort44_file = os.path.join(script_dir, 'data', 'example', 'fort.44')
fort33_file = os.path.join(script_dir, 'data', 'example', 'fort.33')
fort34_file = os.path.join(script_dir, 'data', 'example', 'fort.34')

# ==========================================================================
# 1. CHERAB HIGH-FIDELITY REFERENCE RAYTRACING RUNS
# ==========================================================================
print("Loading raw SOLPS data using cherab-solps...")
sim = load_solps_from_raw_output(
    mesh_file_path=mesh_file,
    b2_state_file_path=state_file,
    eirene_fort44_file_path=fort44_file
)

print("Creating plasma model...")
plasma = sim.create_plasma()
plasma.atomic_data = OpenADAS(permit_extrapolation=True)
d_alpha = Line(deuterium, 0, (3, 2))

print("Setting up Raysect scene world...")
world = World()
plasma.parent = world

d_alpha_wavelength = 656.101
min_wavelength = d_alpha_wavelength - 2.5
max_wavelength = d_alpha_wavelength + 2.5
spectral_bins = 501

print("Setting up Raysect Ray along Z = -1.0 m horizontal chord...")
# Define Ray from R = 1.2 to R = 2.45
ray = Ray(
    origin=Point3D(1.2, 0.0, -1.0),
    direction=Vector3D(-1.0, 0.0, 0.0),
    min_wavelength=min_wavelength,
    max_wavelength=max_wavelength,
    bins=spectral_bins
)

# A. Doppler & Zeeman Raytrace
print("Running CHERAB Doppler & Zeeman raytrace...")
plasma.models = [ExcitationLine(d_alpha, lineshape=ParametrisedZeemanTriplet)]
spectrum_zeeman = ray.trace(world)
wavelengths = spectrum_zeeman.wavelengths
radiance_zeeman = spectrum_zeeman.samples

# B. Stark Broadened Raytrace (Doppler + Zeeman + Stark convolved)
print("Running CHERAB Stark convolved raytrace...")
plasma.models = [ExcitationLine(d_alpha, lineshape=StarkBroadenedLine)]
spectrum_stark = ray.trace(world)
radiance_stark = spectrum_stark.samples

# Convert radiances to photons/s/sr/m^2/nm using central wavelength energy
E_photon_central = h * c / (d_alpha_wavelength * 1e-9)
photon_radiance_zeeman = radiance_zeeman / E_photon_central
photon_radiance_stark = radiance_stark / E_photon_central

# Calculate integrated intensities (area under curves in photons/s/sr/m^2)
integrated_intensity_photons_zeeman = np.sum((photon_radiance_zeeman[:-1] + photon_radiance_zeeman[1:]) * 0.5 * np.diff(wavelengths))
integrated_intensity_photons_stark = np.sum((photon_radiance_stark[:-1] + photon_radiance_stark[1:]) * 0.5 * np.diff(wavelengths))

# ==========================================================================
# 2. CUSTOM SOLPS GEOMETRY LOADING AND EMISSIVITY CALCULATIONS
# ==========================================================================
print("Loading SOLPS and EIRENE data using custom SOLPS class...")
sim_custom = SOLPS(mesh_file, state_file, fort44_file=fort44_file, fort33_file=fort33_file, fort34_file=fort34_file)

# Extract raw densities, temperatures, and magnetic fields from custom class
ne_solps = np.nan_to_num(sim_custom.electron_density, nan=0.0)
Te_solps = np.nan_to_num(sim_custom.electron_temperature, nan=0.1)
nD_solps = np.nan_to_num(sim_custom.species_density[0], nan=0.0)
Ti_solps = np.nan_to_num(sim_custom.ion_temperature, nan=0.1)
b_tot_solps = np.nan_to_num(sim_custom.mesh.b_tot, nan=0.1)
b_R_solps = np.nan_to_num(sim_custom.b_field_cylindrical[0], nan=0.0)
# Neutral (D0) bulk R-velocity from B2 neutral flux / EIRENE neutral density (m/s)
# velocities_cylindrical shape: (ns, 3=[R,phi,Z], ny, nx). Species 0 = D0 neutral.
vD_R_solps = np.nan_to_num(sim_custom.velocities_cylindrical[0, 0, :, :], nan=0.0)

# Evaluate OpenADAS PEC directly on the original quad grid cells
print("Evaluating ADAS PEC on the original quad grid cells...")
pec_fn = plasma.atomic_data.impact_excitation_pec(deuterium, 0, (3, 2))
pec_fn_vec = np.vectorize(lambda n_e, t_e: pec_fn(n_e, t_e))
pec_solps = pec_fn_vec(ne_solps, Te_solps)

# emissivity = PEC (W*m^3) * ne * nD (W/m^3) -> convert to absolute photons/m^3/s
emissivity_w = pec_solps * ne_solps * nD_solps
E_photon_central = h * c / (d_alpha_wavelength * 1e-9)
excitation_emissivity_photons = emissivity_w / E_photon_central

# ==========================================================================
# 3. EXACT CHORD-MESH GEOMETRIC INTERSECTION MATH
# ==========================================================================
print("Finding precise geometric intersections of the chord with the triangular mesh...")
Z_target = -1.0
R_start = 1.2
R_end = 2.45

triangles = sim_custom.mesh.triangles  # (nT, 3)
vertex_coords = sim_custom.mesh.vertex_coords  # (nV, 2)
triangle_to_grid_map = sim_custom.mesh.triangle_to_grid_map  # (nT, 2)

segments = []
for tri_idx in range(len(triangles)):
    v0, v1, v2 = triangles[tri_idx]
    coord0 = vertex_coords[v0]
    coord1 = vertex_coords[v1]
    coord2 = vertex_coords[v2]
    
    Z0, Z1, Z2 = coord0[1], coord1[1], coord2[1]
    
    # Bounding-box filter in Z to quickly reject non-intersected elements
    if min(Z0, Z1, Z2) > Z_target or max(Z0, Z1, Z2) < Z_target:
        continue
        
    R0, R1, R2 = coord0[0], coord1[0], coord2[0]
    
    # Collect edge intersections
    pts = []
    
    # Edge 0 (v0 -> v1)
    if (Z0 - Z_target) * (Z1 - Z_target) < 0:
        r_int = R0 + (R1 - R0) * (Z_target - Z0) / (Z1 - Z0)
        pts.append(r_int)
    if Z0 == Z_target:
        pts.append(R0)
    if Z1 == Z_target:
        pts.append(R1)
        
    # Edge 1 (v1 -> v2)
    if (Z1 - Z_target) * (Z2 - Z_target) < 0:
        r_int = R1 + (R2 - R1) * (Z_target - Z1) / (Z2 - Z1)
        pts.append(r_int)
    if Z1 == Z_target:
        pts.append(R1)
    if Z2 == Z_target:
        pts.append(R2)
        
    # Edge 2 (v2 -> v0)
    if (Z2 - Z_target) * (Z0 - Z_target) < 0:
        r_int = R2 + (R0 - R2) * (Z_target - Z2) / (Z0 - Z2)
        pts.append(r_int)
    if Z2 == Z_target:
        pts.append(R2)
    if Z0 == Z_target:
        pts.append(R0)
        
    if len(pts) > 0:
        # Deduplicate points within float tolerance
        unique_pts = []
        for p in sorted(pts):
            if not unique_pts or (p - unique_pts[-1]) > 1e-11:
                unique_pts.append(p)
                
        # A straight line segment crossing a triangle yields exactly 2 unique boundary points
        if len(unique_pts) == 2:
            R_min = max(R_start, unique_pts[0])
            R_max = min(R_end, unique_pts[1])
            if R_max > R_min:
                ds = R_max - R_min
                R_mid = 0.5 * (R_min + R_max)
                iy, ix = triangle_to_grid_map[tri_idx]
                segments.append({
                    'tri_idx': tri_idx,
                    'iy': iy,
                    'ix': ix,
                    'ds': ds,
                    'R_mid': R_mid,
                    'R_min': R_min,
                    'R_max': R_max
                })

# Sort all intersection segments along the ray direction (increasing R)
segments.sort(key=lambda s: s['R_mid'])
print(f"Successfully calculated and sorted {len(segments)} chord-mesh intersection segments.")

# Vectorize segment information
r_mids = np.array([seg['R_mid'] for seg in segments])
z_mids = np.full_like(r_mids, Z_target)
ds_vals = np.array([seg['ds'] for seg in segments])
iy_vals = np.array([seg['iy'] for seg in segments])
ix_vals = np.array([seg['ix'] for seg in segments])

# ==========================================================================
# 4. DATA LOOKUP & INTERPOLATION SETUP FOR BOTH METHODS
# ==========================================================================
print("Setting up dual-lookup methods (Constant and Interpolated)...")

# A. DIRECT MESH CONSTANT (piece-wise constant lookup on original grid cells)
ne_const_vals = ne_solps[iy_vals, ix_vals]
Te_const_vals = Te_solps[iy_vals, ix_vals]
Ti_const_vals = Ti_solps[iy_vals, ix_vals]
nD_const_vals = nD_solps[iy_vals, ix_vals]
b_tot_const_vals = b_tot_solps[iy_vals, ix_vals]
b_R_const_vals = b_R_solps[iy_vals, ix_vals]
emissivity_const_vals = excitation_emissivity_photons[iy_vals, ix_vals]
vD_R_const_vals = vD_R_solps[iy_vals, ix_vals]

# B. DIRECT MESH INTERPOLATED (linear triangular interpolation at R_mid)
ne_interp = sim_custom.get_interpolator('ne', kind='linear')
Te_interp = sim_custom.get_interpolator('Te', kind='linear')
Ti_interp = sim_custom.get_interpolator('ti', kind='linear')
nD_interp = sim_custom.get_interpolator('nD', kind='linear')
b_tot_interp = TriangularMeshInterpolator(
    grid_data=sim_custom.mesh.b_tot, kind='linear', **sim_custom._common_interp_kwargs
)
b_R_interp = TriangularMeshInterpolator(
    grid_data=sim_custom.b_field_cylindrical[0], kind='linear', **sim_custom._common_interp_kwargs
)
emissivity_interp = TriangularMeshInterpolator(
    grid_data=excitation_emissivity_photons, kind='linear', **sim_custom._common_interp_kwargs
)
vD_R_interp = TriangularMeshInterpolator(
    grid_data=vD_R_solps, kind='linear', **sim_custom._common_interp_kwargs
)

# Evaluate interpolators on the segment centers
ne_interp_vals = np.nan_to_num(ne_interp.evaluate(r_mids, z_mids), nan=0.0)
Te_interp_vals = np.nan_to_num(Te_interp.evaluate(r_mids, z_mids), nan=0.1)
Ti_interp_vals = np.nan_to_num(Ti_interp.evaluate(r_mids, z_mids), nan=0.1)
nD_interp_vals = np.nan_to_num(nD_interp.evaluate(r_mids, z_mids), nan=0.0)
b_tot_interp_vals = np.nan_to_num(b_tot_interp.evaluate(r_mids, z_mids), nan=0.1)
b_R_interp_vals = np.nan_to_num(b_R_interp.evaluate(r_mids, z_mids), nan=0.0)
emissivity_interp_vals = np.nan_to_num(emissivity_interp.evaluate(r_mids, z_mids), nan=0.0)
vD_R_interp_vals = np.nan_to_num(vD_R_interp.evaluate(r_mids, z_mids), nan=0.0)

# ==========================================================================
# 5. INTEGRATING THE SPECTRAL PROFILES
# ==========================================================================
print("Integrating spectral profiles along sorted segments...")
dlam_vals = np.linspace(-2.5, 2.5, 201)

d_alpha_custom = CustomLine('deuterium', 0, (3, 2))

# --- Vectorized piece-wise constant integration along segments ---
# Filter valid core plasma locations (where density and emissivity are positive)
valid_const_mask = (ne_const_vals > 0) & (emissivity_const_vals > 0)
vc_idx = np.where(valid_const_mask)[0]

ds_vc = ds_vals[vc_idx]
ne_vc = ne_const_vals[vc_idx]
Te_vc = Te_const_vals[vc_idx]
Ti_vc = Ti_const_vals[vc_idx]
B_vc = b_tot_const_vals[vc_idx]
B_R_vc = b_R_const_vals[vc_idx]
E_vc = emissivity_const_vals[vc_idx]

contrib_vc = E_vc * ds_vc / (4.0 * np.pi)

cos_theta_vc = np.divide(B_R_vc, B_vc, out=np.zeros_like(B_R_vc), where=B_vc > 0)
cos_theta_vc = np.clip(cos_theta_vc, -1.0, 1.0)
cos2_theta_vc = cos_theta_vc**2

manual_zeeman_const = custom_ParametrisedZeemanTriplet(
    dlam_vals, contrib_vc, d_alpha_custom, ne_vc, Te_vc, Ti_vc, B_vc, cos2_theta_vc, x0=0.0
).sum(axis=0)

manual_stark_const = StarkBroadenedProfile(
    dlam_vals, contrib_vc, d_alpha_custom, ne_vc, Te_vc, Ti_vc, B_vc, cos2_theta_vc, x0=0.0
).sum(axis=0)


# --- Vectorized interpolated integration along segments ---
valid_interp_mask = (ne_interp_vals > 0) & (emissivity_interp_vals > 0)
vi_idx = np.where(valid_interp_mask)[0]

ds_vi = ds_vals[vi_idx]
ne_vi = ne_interp_vals[vi_idx]
Te_vi = Te_interp_vals[vi_idx]
Ti_vi = Ti_interp_vals[vi_idx]
B_vi = b_tot_interp_vals[vi_idx]
B_R_vi = b_R_interp_vals[vi_idx]
E_vi = emissivity_interp_vals[vi_idx]
vD_R_vi = vD_R_interp_vals[vi_idx]

# Bulk Doppler shift due to neutral R-velocity along the LOS (evaluated at segment centers)
x0_shift_vi = d_alpha_wavelength * vD_R_vi / c  # nm
contrib_vi = E_vi * ds_vi / (4.0 * np.pi)

cos_theta_vi = np.divide(B_R_vi, B_vi, out=np.zeros_like(B_R_vi), where=B_vi > 0)
cos_theta_vi = np.clip(cos_theta_vi, -1.0, 1.0)
cos2_theta_vi = cos_theta_vi**2

manual_zeeman_interp = custom_ParametrisedZeemanTriplet(
    dlam_vals, contrib_vi, d_alpha_custom, ne_vi, Te_vi, Ti_vi, B_vi, cos2_theta_vi, x0=x0_shift_vi
).sum(axis=0)

manual_stark_interp = StarkBroadenedProfile(
    dlam_vals, contrib_vi, d_alpha_custom, ne_vi, Te_vi, Ti_vi, B_vi, cos2_theta_vi, x0=x0_shift_vi
).sum(axis=0)

# Calculate integrated intensities of manual profiles (photons/s/sr/m^2)
integrated_manual_zeeman_const = np.sum((manual_zeeman_const[:-1] + manual_zeeman_const[1:]) * 0.5 * np.diff(dlam_vals))
integrated_manual_stark_const = np.sum((manual_stark_const[:-1] + manual_stark_const[1:]) * 0.5 * np.diff(dlam_vals))

integrated_manual_zeeman_interp = np.sum((manual_zeeman_interp[:-1] + manual_zeeman_interp[1:]) * 0.5 * np.diff(dlam_vals))
integrated_manual_stark_interp = np.sum((manual_stark_interp[:-1] + manual_stark_interp[1:]) * 0.5 * np.diff(dlam_vals))

# ==========================================================================
# 6. PRINTING COMPARATIVE DIAGNOSTIC TABLE
# ==========================================================================
print("\n" + "="*75)
print("      DIRECT MESH RAYTRACING vs CHERAB COMPARISON SUMMARY")
print("="*75)
print("TOTAL INTEGRATED RADIANCE / PHOTON COMPONENT COMPARISON (photons/s/sr/m^2)")
print("-"*75)
print(f"CHERAB Zeeman Raytrace:             {integrated_intensity_photons_zeeman:.5e}")
print(f"Direct Mesh Zeeman (Constant):      {integrated_manual_zeeman_const:.5e}")
print(f"Direct Mesh Zeeman (Interpolated):  {integrated_manual_zeeman_interp:.5e}")
print(f"Zeeman Ratio (Constant / CHERAB):   {integrated_manual_zeeman_const / integrated_intensity_photons_zeeman:.5f}")
print(f"Zeeman Ratio (Interp / CHERAB):     {integrated_manual_zeeman_interp / integrated_intensity_photons_zeeman:.5f}")
print("-"*75)
print(f"CHERAB Stark Raytrace:              {integrated_intensity_photons_stark:.5e}")
print(f"Direct Mesh Stark (Constant):       {integrated_manual_stark_const:.5e}")
print(f"Direct Mesh Stark (Interpolated):   {integrated_manual_stark_interp:.5e}")
print(f"Stark Ratio (Constant / CHERAB):    {integrated_manual_stark_const / integrated_intensity_photons_stark:.5f}")
print(f"Stark Ratio (Interp / CHERAB):      {integrated_manual_stark_interp / integrated_intensity_photons_stark:.5f}")
print("="*75 + "\n")

# ==========================================================================
# 7. GENERATING THE 3-PANEL COMPARISON PLOT
# ==========================================================================
print("Generating premium 3-panel comparison plots...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), layout='constrained')

# Panel 1: 2D local excitation emissivity map on the custom SOLPS mesh
sim_custom.plot_spatial(
    excitation_emissivity_photons,
    ax=axes[0],
    log_scale=True,
    cmap='inferno',
    vmin=1e12,
    vmax=np.max(excitation_emissivity_photons),
    title="2D Local Excitation Emissivity Map",
    colorbar_label="Excitation Emissivity (photons/m^3/s)",
    show_separatrix=False
)

# Overlay EIRENE Limiter if available
if sim_custom.limiter is not None:
    limiter_lc = LineCollection(sim_custom.limiter, colors='black', linewidths=1.5, label='Limiter')
    axes[0].add_collection(limiter_lc)

# Overlay the ray chord path
axes[0].plot([R_start, R_end], [Z_target, Z_target], color='cyan', linestyle='--', linewidth=2.5, label='Ray Chord (Z = -1.0 m)')
axes[0].plot(R_end, Z_target, marker='o', color='gold', markersize=8, label='Ray Origin')

# Configure Panel 1 aesthetics (zoomed in on divertor region)
axes[0].set_xlim(1.3, 1.75)
axes[0].set_ylim(-1.5, -0.9)
axes[0].set_xlabel("Major Radius R [m]", fontsize=11)
axes[0].set_ylabel("Vertical Position Z [m]", fontsize=11)
axes[0].legend(loc='upper right', fontsize=9)

# Panel 2: Doppler & Zeeman Profile at Z = -1.0m
axes[1].plot(wavelengths - d_alpha_wavelength, photon_radiance_zeeman, label='Total (CHERAB Raytrace)', color='black', lw=3)
axes[1].plot(dlam_vals, manual_zeeman_const, label='Direct Mesh (Constant)', color='crimson', lw=2, linestyle='--')
axes[1].plot(dlam_vals, manual_zeeman_interp, label='Direct Mesh (Interpolated)', color='blue', lw=1.5, linestyle='-.')

axes[1].set_yscale('log')
axes[1].set_xlim(-2.5, 2.5)
axes[1].set_ylim(1e10, 1e19)
axes[1].set_xlabel("Wavelength Shift (nm)", fontsize=11)
axes[1].set_ylabel("Spectral Brightness (photons / s / m^2 / sr / nm)", fontsize=11)
axes[1].set_title("Doppler & Zeeman Profile at Z = -1.0 m", fontsize=12, fontweight='bold')
axes[1].grid(True, which='both', ls=':', alpha=0.6)
axes[1].legend(fontsize=9, loc='upper right')

# Panel 3: Stark Broadened Profile at Z = -1.0m
axes[2].plot(wavelengths - d_alpha_wavelength, photon_radiance_stark, label='Total (CHERAB Raytrace)', color='black', lw=3)
axes[2].plot(dlam_vals, manual_stark_const, label='Direct Mesh (Constant)', color='crimson', lw=2, linestyle='--')
axes[2].plot(dlam_vals, manual_stark_interp, label='Direct Mesh (Interpolated)', color='blue', lw=1.5, linestyle='-.')

axes[2].set_yscale('log')
axes[2].set_xlim(-2.5, 2.5)
axes[2].set_ylim(1e10, 1e19)
axes[2].set_xlabel("Wavelength Shift (nm)", fontsize=11)
axes[2].set_ylabel("Spectral Brightness (photons / s / m^2 / sr / nm)", fontsize=11)
axes[2].set_title("Stark Broadened Profile at Z = -1.0 m", fontsize=12, fontweight='bold')
axes[2].grid(True, which='both', ls=':', alpha=0.6)
axes[2].legend(fontsize=9, loc='upper right')
if os.environ.get("SAVE_PLOTS", "false").lower() == "true":
    plt.savefig(os.path.join(script_dir, 'solps_mesh_direct_comparison.png'), dpi=300)
    print("Plot saved to solps_mesh_direct_comparison.png")
plt.show()