import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.collections import PolyCollection, LineCollection
from scipy.constants import h, c

# Ensure parent directory is in sys.path so we can import solps_tools.solps as solps, atomic, emission_profile
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(script_dir))

from raysect.optical import World, Ray, Point3D, Vector3D
from cherab.solps import load_solps_from_raw_output
from cherab.core.atomic import Line
from cherab.core.atomic.elements import deuterium
from cherab.core.model import ExcitationLine, RecombinationLine, ZeemanTriplet, ParametrisedZeemanTriplet, ZeemanMultiplet
from cherab.core.model import StarkBroadenedLine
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

print("Setting up Raysect Ray along Z = -1.0 m horizontal chord...")
d_alpha_wavelength = 656.101
min_wavelength = d_alpha_wavelength - 2.5
max_wavelength = d_alpha_wavelength + 2.5
spectral_bins = 501

# Define Ray (origin = R=2.45, Y=0.0, Z=-1.0; direction = negative X-axis (-1.0, 0.0, 0.0))
ray = Ray(
    origin=Point3D(1.2, 0.0, -1),
    direction=Vector3D(1., 0.0, 0.0),
    min_wavelength=min_wavelength,
    max_wavelength=max_wavelength,
    bins=spectral_bins
)

# 1. First Raytrace: Doppler & Zeeman (no Stark convolved)
plasma.models = [ExcitationLine(d_alpha, lineshape=ParametrisedZeemanTriplet)]
spectrum_zeeman = ray.trace(world)
wavelengths = spectrum_zeeman.wavelengths
radiance_zeeman = spectrum_zeeman.samples

# 2. Second Raytrace: Stark Broadened (Doppler + Zeeman + Stark convolved)
plasma.models = [ExcitationLine(d_alpha, lineshape=StarkBroadenedLine)]
spectrum_stark = ray.trace(world)
radiance_stark = spectrum_stark.samples

# Convert radiances to photons/s/sr/m^2/nm
E_photon = h * c / (wavelengths * 1e-9)
photon_radiance_zeeman = radiance_zeeman / E_photon
photon_radiance_stark = radiance_stark / E_photon

# Calculate integrated intensities (area under curves)
integrated_intensity_zeeman = np.sum((radiance_zeeman[:-1] + radiance_zeeman[1:]) * 0.5 * np.diff(wavelengths))
integrated_intensity_stark = np.sum((radiance_stark[:-1] + radiance_stark[1:]) * 0.5 * np.diff(wavelengths))

integrated_intensity_photons_zeeman = np.sum((photon_radiance_zeeman[:-1] + photon_radiance_zeeman[1:]) * 0.5 * np.diff(wavelengths))
integrated_intensity_photons_stark = np.sum((photon_radiance_stark[:-1] + photon_radiance_stark[1:]) * 0.5 * np.diff(wavelengths))



# ==========================================================================
# CUSTOM SOLPS GEOMETRY AND EMISSIVITY CALCULATIONS (For panel 1 & 2/3 bins)
# ==========================================================================
print("Loading SOLPS and EIRENE data using custom SOLPS class...")
sim_custom = SOLPS(mesh_file, state_file, fort44_file=fort44_file, fort33_file=fort33_file, fort34_file=fort34_file)

# Query OpenADAS PEC directly from CHERAB's atomic database
pec_fn = plasma.atomic_data.impact_excitation_pec(deuterium, 0, (3, 2))
pec_fn_vec = np.vectorize(lambda n_e, t_e: pec_fn(n_e, t_e))
E_photon_central = h * c / (d_alpha_wavelength * 1e-9)

# Calculate 2D local H-alpha Excitation Emissivity on the custom SOLPS quad grid
ne_solps_custom = sim_custom.get_data('ne')
Te_solps_custom = sim_custom.get_data('Te')
nD_solps_custom = sim_custom.get_data('nD')

ne_solps_clean = np.nan_to_num(ne_solps_custom, nan=0.0)
Te_solps_clean = np.nan_to_num(Te_solps_custom, nan=0.01)
nD_solps_clean = np.nan_to_num(nD_solps_custom, nan=0.0)

pec_solps_custom = pec_fn_vec(ne_solps_clean, Te_solps_clean)
emissivity_solps_custom_w = pec_solps_custom * ne_solps_clean * nD_solps_clean
excitation_emissivity_photons = emissivity_solps_custom_w / E_photon_central

# ==========================================================================
# MANUAL SPECTRUM CHORD INTEGRATION & ION TEMPERATURE BINNING
# ==========================================================================
print("Running manual integration along the chord to get temperature bins...")
# 1. Define regular line of sight coordinates along Z = -1.0 m (near X-point)
target_z = -1.0
nr = 500
r_los = np.linspace(1.25, 2.45, nr)
z_los = np.full_like(r_los, target_z)
dr = r_los[1] - r_los[0]
real_z = target_z

ne_interp = sim_custom.get_interpolator('ne', kind='linear')
Te_interp = sim_custom.get_interpolator('Te', kind='linear')
Ti_interp = sim_custom.get_interpolator('ti', kind='linear')
nD_interp = sim_custom.get_interpolator('nD', kind='linear')
b_tot_interp = TriangularMeshInterpolator(
    grid_data=sim_custom.mesh.b_tot, kind='linear', **sim_custom._common_interp_kwargs
)

# Calculate magnetic field radial projections
x_coord = sim_custom.mesh.x
y_coord = sim_custom.mesh.y
dR_dx = np.zeros_like(x_coord)
dZ_dx = np.zeros_like(y_coord)

dR_dx[:, 1:-1] = (x_coord[:, 2:] - x_coord[:, :-2]) / 2.0
dR_dx[:, 0] = x_coord[:, 1] - x_coord[:, 0]
dR_dx[:, -1] = x_coord[:, -1] - x_coord[:, -2]

dZ_dx[:, 1:-1] = (y_coord[:, 2:] - y_coord[:, :-2]) / 2.0
dZ_dx[:, 0] = y_coord[:, 1] - y_coord[:, 0]
dZ_dx[:, -1] = y_coord[:, -1] - y_coord[:, -2]

ds_mesh = np.sqrt(dR_dx**2 + dZ_dx**2)
ok_mesh = ds_mesh > 0
cos_gamma = np.divide(dR_dx, ds_mesh, out=np.zeros_like(dR_dx), where=ok_mesh)
b_R_grid_data = np.abs(sim_custom.mesh.bb[0]) * cos_gamma

b_R_interp = TriangularMeshInterpolator(
    grid_data=b_R_grid_data, kind='linear', **sim_custom._common_interp_kwargs
)

# Evaluate parameters along line of sight (LOS)
print("Evaluating parameters along line of sight...")
cache_key = "los_chords"
ne_los = ne_interp.evaluate(r_los, z_los, cache_key=cache_key)
Te_los = Te_interp.evaluate(r_los, z_los, cache_key=cache_key)
Ti_los = Ti_interp.evaluate(r_los, z_los, cache_key=cache_key)
nD_los = nD_interp.evaluate(r_los, z_los, cache_key=cache_key)
B_los = b_tot_interp.evaluate(r_los, z_los, cache_key=cache_key)
B_R_los = b_R_interp.evaluate(r_los, z_los, cache_key=cache_key)

valid_mask = ~np.isnan(ne_los)

ne_los = np.nan_to_num(ne_los, nan=1e15)
Te_los = np.nan_to_num(Te_los, nan=0.1)
Ti_los = np.nan_to_num(Ti_los, nan=0.1)
nD_los = np.nan_to_num(nD_los, nan=0)
B_los = np.nan_to_num(B_los, nan=0.1)
B_R_los = np.nan_to_num(B_R_los, nan=0.0)

# Local emissivity along line of sight
safe_ne = np.where(valid_mask, ne_los, 1e15)
safe_Te = np.where(valid_mask, Te_los, 0.1)
pec_los_w_m3 = pec_fn_vec(safe_ne, safe_Te)
emissivity_w_m3_los = pec_los_w_m3 * np.nan_to_num(nD_los, nan=0.0) * np.nan_to_num(ne_los, nan=0.0)
emissivity_photons_los = emissivity_w_m3_los / E_photon_central
emissivity_photons_los = np.where(valid_mask, emissivity_photons_los, 0.0)

d_alpha_custom = CustomLine('deuterium', 0, (3, 2))
dlam_vals = np.linspace(-2.5, 2.5, 201)

# Identify which points are inside the valid plasma grid without NaNs
valid_mask = valid_mask & (~np.isnan(ne_los)) & (~np.isnan(Ti_los)) & (~np.isnan(B_los)) & (~np.isnan(emissivity_photons_los))
valid_idx = np.where(valid_mask)[0]

ne_valid = ne_los[valid_idx]
Te_valid = Te_los[valid_idx]
Ti_valid = Ti_los[valid_idx]
B_valid = B_los[valid_idx]
B_R_valid = B_R_los[valid_idx]
E_valid = emissivity_photons_los[valid_idx]

contrib_valid = E_valid * dr / (4.0 * np.pi)

# Angular components relative to local magnetic field direction
cos_theta = np.divide(B_R_valid, B_valid, out=np.zeros_like(B_R_valid), where=B_valid > 0)
cos_theta = np.clip(cos_theta, -1.0, 1.0)
cos2_theta = cos_theta**2

# Vectorized lineshape calculation returning (N, M) matrices, summed over all locations
manual_zeeman = custom_ParametrisedZeemanTriplet(
    dlam_vals, contrib_valid, d_alpha_custom, ne_valid, Te_valid, Ti_valid, B_valid, cos2_theta
).sum(axis=0)

manual_stark = StarkBroadenedProfile(
    dlam_vals, contrib_valid, d_alpha_custom, ne_valid, Te_valid, Ti_valid, B_valid, cos2_theta
).sum(axis=0)

# Calculate integrated intensities of manual profiles
integrated_manual_zeeman = np.sum((manual_zeeman[:-1] + manual_zeeman[1:]) * 0.5 * np.diff(dlam_vals))
integrated_manual_stark = np.sum((manual_stark[:-1] + manual_stark[1:]) * 0.5 * np.diff(dlam_vals))

# Output parameters
peak_idx_zeeman = np.argmax(radiance_zeeman)
peak_idx_stark = np.argmax(radiance_stark)
print("\n" + "="*65)
print("      SPECTRAL DIAGNOSTICS & COMPARISON SUMMARY")
print("="*65)
print(f"Peak Wavelength (Zeeman): {wavelengths[peak_idx_zeeman]:.5f} nm")
print(f"Peak Wavelength (Stark):  {wavelengths[peak_idx_stark]:.5f} nm")
print(f"Peak Radiance (Zeeman):   {radiance_zeeman[peak_idx_zeeman]:.5e} W/sr/m^2/nm")
print(f"Peak Radiance (Stark):    {radiance_stark[peak_idx_stark]:.5e} W/sr/m^2/nm")
print("-"*65)
print("TOTAL INTEGRATED RADIANCE / PHOTON COMPONENT COMPARISON")
print("Units: photons/s/sr/m^2")
print("-"*65)
print(f"CHERAB Zeeman Raytrace:       {integrated_intensity_photons_zeeman:.5e}")
print(f"Manual Zeeman Integration:    {integrated_manual_zeeman:.5e}")
print(f"Zeeman Ratio (CHERAB/Manual): {integrated_intensity_photons_zeeman/integrated_manual_zeeman:.5f}")
print()
print(f"CHERAB Stark Raytrace:        {integrated_intensity_photons_stark:.5e}")
print(f"Manual Stark Integration:     {integrated_manual_stark:.5e}")
print(f"Stark Ratio (CHERAB/Manual):  {integrated_intensity_photons_stark/integrated_manual_stark:.5f}")
print("="*65 + "\n")

# ==========================================================================
# PLOTTING THE 3-PANEL DIAGNOSTIC GRAPH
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
axes[0].plot([1.2, 2.45], [-1.0, -1.0], color='cyan', linestyle='--', linewidth=2.5, label='Ray Chord (Z = -1.0 m)')
axes[0].plot(2.45, -1.0, marker='o', color='gold', markersize=8, label='Ray Origin')

# Configure Panel 1 aesthetics (zoomed in on divertor region)
axes[0].set_xlim(1.3, 1.75)
axes[0].set_ylim(-1.5, -0.9)
axes[0].set_xlabel("Major Radius R [m]", fontsize=11)
axes[0].set_ylabel("Vertical Position Z [m]", fontsize=11)
axes[0].legend(loc='upper right', fontsize=9)

# Panel 2: Doppler & Zeeman Profile at Z = -1.0m
axes[1].plot(wavelengths - d_alpha_wavelength, photon_radiance_zeeman, label='Total (CHERAB Raytrace)', color='black', lw=3)
axes[1].plot(dlam_vals, manual_zeeman, label='Total (Manual Chord Integration)', color='crimson', lw=2, linestyle='--')

axes[1].set_yscale('log')
axes[1].set_xlim(-2.5, 2.5)
axes[1].set_ylim(1e10, 1e19)
axes[1].set_xlabel("Wavelength Shift (nm)", fontsize=11)
axes[1].set_ylabel("Spectral Brightness (photons / s / m^2 / sr / nm)", fontsize=11)
axes[1].set_title(f"Doppler & Zeeman Profile at Z = {real_z:.2f} m", fontsize=12, fontweight='bold')
axes[1].grid(True, which='both', ls=':', alpha=0.6)
axes[1].legend(fontsize=9, loc='upper right')

# Panel 3: Stark Broadened Profile at Z = -1.0m
axes[2].plot(wavelengths - d_alpha_wavelength, photon_radiance_stark, label='Total (CHERAB Raytrace)', color='black', lw=3)
axes[2].plot(dlam_vals, manual_stark, label='Total (Manual Chord Integration)', color='crimson', lw=2, linestyle='--')

axes[2].set_yscale('log')
axes[2].set_xlim(-2.5, 2.5)
axes[2].set_ylim(1e10, 1e19)
axes[2].set_xlabel("Wavelength Shift (nm)", fontsize=11)
axes[2].set_ylabel("Spectral Brightness (photons / s / m^2 / sr / nm)", fontsize=11)
axes[2].set_title(f"Stark Broadened Profile at Z = {real_z:.2f} m", fontsize=12, fontweight='bold')
axes[2].grid(True, which='both', ls=':', alpha=0.6)
axes[2].legend(fontsize=9, loc='upper right')
if os.environ.get("SAVE_PLOTS", "false").lower() == "true":
    plt.savefig(os.path.join(script_dir, 'cherab_solps_halpha_raytrace_chords_3panel.png'), dpi=300)
    print("Plot saved to cherab_solps_halpha_raytrace_chords_3panel.png")
plt.show()
