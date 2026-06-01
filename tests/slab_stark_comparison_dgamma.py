"""
slab_stark_comparison.py
========================

Apples-to-apples comparison of the CHERAB StarkBroadenedLine model and the
manual (emission_profile.py) raytracing for a uniform 10 cm slab plasma.

Plasma parameters (fixed everywhere inside the slab):
    Te = Ti = 10 eV
    ne = 5e20 m⁻³
    nD =  1e17 m⁻³  (neutral deuterium ground state)
    no flows  (v = 0)
    B = 8 T  (perpendicular to line of sight)

The chord runs in the +X direction through the slab (Cartesian geometry).
Both sides use the same OpenADAS PEC for the D-alpha excitation emissivity.

Expected result:
    Both profiles must be identical (same shape AND same absolute amplitude).
    Any discrepancy reveals a normalisation or lineshape bug in one of the paths.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import h, c

# Add the parent directory to sys.path so we can import emission_profile
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(script_dir))

# ---------------------------------------------------------------------------
# CHERAB / Raysect imports
# ---------------------------------------------------------------------------
from raysect.optical import World, Ray, Point3D, Vector3D
from raysect.primitive import Box
from raysect.optical.material import AbsorbingSurface

from cherab.core import Plasma, Species, Maxwellian
from cherab.core.atomic import Line
from cherab.core.atomic.elements import deuterium, hydrogen
from cherab.core.model import ExcitationLine, StarkBroadenedLine
from cherab.openadas import OpenADAS

from raysect.core.math.function.float import Constant3D

# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------
from solps_tools.emission_profile import (
    gwidth, StarkHa_cherab, stark_zeeman_angle,
    _SIGMA2FWHM,
)

# ===========================================================================
# SLAB PARAMETERS
# ===========================================================================
SLAB_THICKNESS = 0.10          # metres  (10 cm)
TE = 10.0                      # eV
TI = 10.0                      # eV
NE = 5e20                      # m⁻³
ND = 1e17                      # m⁻³  (neutral D, charge = 0)
B_FIELD = 8.0                  # Tesla

D_ALPHA_WL = 656.101           # nm  (CHERAB deuterium D-alpha)
MIN_WL = D_ALPHA_WL - 2.5     # nm
MAX_WL = D_ALPHA_WL + 2.5     # nm
N_BINS  = 1001

# ===========================================================================
# 1. CHERAB SCENE
# ===========================================================================
world = World()

# --- atomic data ---
adas = OpenADAS(permit_extrapolation=True)

# --- plasma ---
plasma = Plasma(parent=world)
plasma.atomic_data = adas
plasma.geometry = Box(
    lower=Point3D(-SLAB_THICKNESS / 2, -1.0, -1.0),
    upper=Point3D( SLAB_THICKNESS / 2,  1.0,  1.0),
)
plasma.geometry_transform = None

# Constant distribution functions
ne_func  = Constant3D(NE)
te_func  = Constant3D(TE)
ti_func  = Constant3D(TI)
nd_func  = Constant3D(ND)
vx_func  = Constant3D(0.0)
vy_func  = Constant3D(0.0)
vz_func  = Constant3D(0.0)

# electron distribution
from scipy.constants import electron_mass, atomic_mass
from cherab.core import Maxwellian

bulk_velocity = Vector3D(0, 0, 0)
electron_dist = Maxwellian(
    NE, TE, bulk_velocity, electron_mass
)
plasma.electron_distribution = electron_dist

# neutral deuterium (charge = 0)
d0_dist = Maxwellian(
    ND, TI, bulk_velocity, deuterium.atomic_weight * atomic_mass
)
d0 = Species(deuterium, 0, d0_dist)
plasma.composition = [d0]

# --- magnetic field ---
from raysect.core.math.function.vector3d import Constant3D as ConstantVector3D
plasma.b_field = ConstantVector3D(Vector3D(0.0, 0.0, B_FIELD))

# --- emission model ---
d_alpha_line = Line(deuterium, 0, (3, 2))
plasma.models = [ExcitationLine(d_alpha_line, lineshape=StarkBroadenedLine)]

# --- ray  (horizontal, through the slab centre) ---
cherab_ray = Ray(
    origin=Point3D(-SLAB_THICKNESS / 2 - 0.001, 0.0, 0.0),
    direction=Vector3D(1.0, 0.0, 0.0),
    min_wavelength=MIN_WL,
    max_wavelength=MAX_WL,
    bins=N_BINS,
)

print("Running CHERAB ray...")
spec = cherab_ray.trace(world)
wavelengths  = spec.wavelengths                      # nm
dlam_cherab  = wavelengths - D_ALPHA_WL             # nm  shift
E_photon_arr = h * c / (wavelengths * 1e-9)         # J
# spec.samples is in W/m²/sr/nm  →  convert to photons/s/m²/sr/nm
ph_cherab = spec.samples / E_photon_arr

# ===========================================================================
# 2. MANUAL RAY (single uniform slab segment)
# ===========================================================================
# Retrieve the PEC from OpenADAS (same object used by CHERAB)
pec_fn = adas.impact_excitation_pec(deuterium, 0, (3, 2))
pec_val_W = pec_fn(NE, TE)        # W m³

E_phot_cen = h * c / (D_ALPHA_WL * 1e-9)           # J
pec_val_ph = pec_val_W / E_phot_cen                # m³ s⁻¹ (photons)

# Volume emissivity in photons/m³/s
emiss_ph = pec_val_ph * NE * ND                    # ph m⁻³ s⁻¹

# Spectral lineshape parameters
fwhm_g = _SIGMA2FWHM * gwidth(TI, D_ALPHA_WL)      # Gaussian FWHM  [nm]
fwhm_cherab = StarkHa_cherab(NE, TE)               # Stark FWHM     [nm]

print(f"\nManual lineshape parameters:")
print(f"  PEC         = {pec_val_ph:.4e}  m³/s (photons)")
print(f"  Emissivity  = {emiss_ph:.4e}  ph/m³/s")
print(f"  Gauss FWHM  = {fwhm_g:.6f}  nm")
print(f"  Stark FWHM  = {fwhm_cherab:.6f}  nm")

# Integration contribution  (isotropic → divide by 4π; ds = slab thickness)
ds = SLAB_THICKNESS            # m
contrib = emiss_ph * ds / (4.0 * np.pi)             # ph/m²/sr

# Evaluate spectral profile on the same wavelength grid as CHERAB
# Line of sight is in X direction, B field is in Z direction.
# They are perpendicular, so angle theta = 90 deg -> cos(theta) = 0.
cos2_theta = 0.0
ph_manual = stark_zeeman_angle(dlam_cherab, contrib, 0.0, fwhm_g, fwhm_cherab, B_FIELD, cos2_theta)

# ===========================================================================
# 3. COMPARISON TABLE
# ===========================================================================
int_cherab = np.trapezoid(ph_cherab, wavelengths)
int_manual = np.trapezoid(ph_manual, wavelengths)

print("\n" + "=" * 60)
print("  SLAB COMPARISON  –  StarkBroadenedLine  vs  Manual")
print("=" * 60)
print(f"  PEC(ne={NE:.1e}, Te={TE} eV)  =  {pec_val_ph:.4e}  m³/s (photons)")
print(f"  Emissivity                    =  {emiss_ph:.4e}  ph/m³/s")
print(f"  Slab thickness                =  {ds*100:.1f} cm")
print(f"  {'Integrated brightness':<30}  CHERAB  :  {int_cherab:.4e}")
print(f"  {'Integrated brightness':<30}  Manual  :  {int_manual:.4e}")
ratio = int_manual / int_cherab if int_cherab > 0 else float('nan')
print(f"  Ratio (Manual / CHERAB)       =  {ratio:.6f}")
print("=" * 60)

# ===========================================================================
# 4. PLOT
# ===========================================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout='constrained',
                         sharex=True)

for ax, yscale in zip(axes, ['linear', 'log']):
    ax.plot(dlam_cherab, ph_cherab, color='#1971c2', lw=2.5,
            label=f'CHERAB  StarkBroadenedLine\n(integrated: {int_cherab:.3e} ph/s/m²/sr)')
    ax.plot(dlam_cherab, ph_manual, color='#e03131', lw=1.8, linestyle='--',
            label=f'Manual  StarkBroadenedProfile\n(integrated: {int_manual:.3e} ph/s/m²/sr)')
    ax.set_xlabel('Wavelength shift  Δλ  (nm)', fontsize=11)
    ax.set_ylabel('Spectral brightness  (ph / s / m² / sr / nm)', fontsize=10)
    ax.set_yscale(yscale)
    ax.grid(True, which='both', ls=':', alpha=0.5)
    ax.legend(fontsize=9)

axes[0].set_title('Linear scale', fontsize=11, fontweight='bold')
axes[1].set_title('Log scale', fontsize=11, fontweight='bold')

param_text = (
    f"Uniform slab  {SLAB_THICKNESS*100:.0f} cm\n"
    f"Te = Ti = {TE} eV\n"
    f"ne = {NE:.1e} m⁻³\n"
    f"nD = {ND:.1e} m⁻³\n"
    f"B = {B_FIELD} T,  v = 0\n"
    f"Ratio = {ratio:.5f}"
)
axes[0].text(0.97, 0.97, param_text, transform=axes[0].transAxes,
             fontsize=8, va='top', ha='right',
             bbox=dict(boxstyle='round,pad=0.4', fc='lightyellow', ec='gray', alpha=0.9))

fig.suptitle('StarkBroadenedLine: CHERAB vs Manual  –  10 cm uniform slab',
             fontsize=13, fontweight='bold')

if os.environ.get("SAVE_PLOTS", "false").lower() == "true":
    out = os.path.join(script_dir, 'slab_stark_comparison.png')
    plt.savefig(out, dpi=150)
    print(f"\nPlot saved to:  {out}")
plt.show()
