import os
import sys
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.special import voigt_profile
from scipy.interpolate import RegularGridInterpolator
from scipy.constants import m_u, eV, c

# Ensure parent directory is in sys.path so we can import solps_tools.solps as solps, atomic, emission_profile
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(script_dir))

from solps_tools.solps import SOLPS, TriangularMeshInterpolator

# Constants
mD = m_u * 2  # Deuterium mass (kg)
kb = eV       # J/eV
# c is imported directly from scipy.constants (m/s)

def gauss(x, A, x0, w):
    return A / (np.sqrt(2 * np.pi) * w) * np.exp(-((x-x0) / w)**2 / 2)

def gwidth(T, lam0):
    vwidth = np.sqrt(kb * T / mD)
    return lam0 * vwidth / c

def voigt(x, A, x0, sigma, gamma):
    return A * voigt_profile(x - x0, sigma, gamma)

def voigt_zeeman_angle(x, A, x0, sigma, gamma, B, cos2_theta):
    shift = 0.02 * B  # 0.02 nm per Tesla splitting for D-alpha
    sin2_theta = 1.0 - cos2_theta
    return sin2_theta * voigt(x, A, x0, sigma, gamma) + \
           0.5 * (1.0 + cos2_theta) * voigt(x, A, x0 + shift, sigma, gamma) + \
           0.5 * (1.0 + cos2_theta) * voigt(x, A, x0 - shift, sigma, gamma)

def StarkHa(ne):
    """ Stark half-width at half-maximum (HWHM) in nm. """
    return 0.5 * (1.098 * (ne / 1e23)**0.680)

# Main script execution
mesh_file = os.path.join(script_dir, 'data', 'example', 'b2fgmtry')
state_file = os.path.join(script_dir, 'data', 'example', 'b2fstate')
fort44_file = os.path.join(script_dir, 'data', 'example', 'fort.44')
fort33_file = os.path.join(script_dir, 'data', 'example', 'fort.33')
fort34_file = os.path.join(script_dir, 'data', 'example', 'fort.34')

print("Loading SOLPS and EIRENE data...")
sim = SOLPS(mesh_file, state_file, fort44_file=fort44_file, fort33_file=fort33_file, fort34_file=fort34_file)

# 1. Define regular grid for interpolation (fine resolution)
# R from 1.25 to 2.45 m, Z from -1.65 to 1.65 m
nr, nz = 500, 600
r_grid = np.linspace(1.25, 2.45, nr)
z_grid = np.linspace(-1.65, 1.65, nz)
R_mesh, Z_mesh = np.meshgrid(r_grid, z_grid)

# 2. Setup ADAS PEC Data
ne_text = ''' 5.00E+07 1.00E+08 2.00E+08 5.00E+08 1.00E+09 2.00E+09 5.00E+09 1.00E+10
 2.00E+10 5.00E+10 1.00E+11 2.00E+11 5.00E+11 1.00E+12 2.00E+12 5.00E+12
 1.00E+13 2.00E+13 5.00E+13 1.00E+14 2.00E+14 5.00E+14 1.00E+15 2.00E+15'''
Te_text = ''' 2.00E-01 3.00E-01 5.00E-01 7.00E-01 1.00E+00 1.50E+00 2.00E+00 3.00E+00
 5.00E+00 7.00E+00 1.00E+01 1.50E+01 2.00E+01 3.00E+01 5.00E+01 7.00E+01
 1.00E+02 1.50E+02 2.00E+02 3.00E+02 5.00E+02 7.00E+02 1.00E+03 1.50E+03
 2.00E+03 3.00E+03 5.00E+03 7.00E+03 1.00E+04'''
pec_text = ''' 5.13E-35 2.40E-26 1.96E-19 1.78E-16 2.92E-14 1.52E-12 1.08E-11 7.68E-11
 3.67E-10 7.15E-10 1.17E-09 1.69E-09 2.01E-09 2.37E-09 2.70E-09 2.81E-09
 2.85E-09 2.81E-09 2.75E-09 2.61E-09 2.39E-09 2.23E-09 2.05E-09 1.85E-09
 1.70E-09 1.51E-09 1.29E-09 1.16E-09 1.03E-09
 5.13E-35 2.40E-26 1.96E-19 1.78E-16 2.92E-14 1.51E-12 1.08E-11 7.67E-11
 3.67E-10 7.13E-10 1.17E-09 1.69E-09 2.01E-09 2.37E-09 2.69E-09 2.80E-09
 2.84E-09 2.81E-09 2.74E-09 2.61E-09 2.39E-09 2.23E-09 2.05E-09 1.84E-09
 1.70E-09 1.51E-09 1.29E-09 1.16E-09 1.03E-09
 5.13E-35 2.40E-26 1.96E-19 1.78E-16 2.92E-14 1.51E-12 1.08E-11 7.65E-11
 3.66E-10 7.12E-10 1.16E-09 1.68E-09 2.00E-09 2.36E-09 2.68E-09 2.80E-09
 2.84E-09 2.80E-09 2.74E-09 2.60E-09 2.39E-09 2.22E-09 2.04E-09 1.84E-09
 1.70E-09 1.51E-09 1.29E-09 1.15E-09 1.02E-09
 5.13E-35 2.39E-26 1.96E-19 1.78E-16 2.91E-14 1.51E-12 1.08E-11 7.63E-11
 3.65E-10 7.09E-10 1.16E-09 1.68E-09 2.00E-09 2.35E-09 2.67E-09 2.79E-09
 2.83E-09 2.79E-09 2.73E-09 2.60E-09 2.38E-09 2.22E-09 2.04E-09 1.84E-09
 1.70E-09 1.51E-09 1.29E-09 1.15E-09 1.02E-09
 5.13E-35 2.39E-26 1.96E-19 1.78E-16 2.91E-14 1.51E-12 1.07E-11 7.61E-11
 3.63E-10 7.07E-10 1.15E-09 1.67E-09 1.99E-09 2.34E-09 2.66E-09 2.78E-09
 2.82E-09 2.79E-09 2.72E-09 2.59E-09 2.37E-09 2.21E-09 2.04E-09 1.83E-09
 1.69E-09 1.50E-09 1.28E-09 1.15E-09 1.02E-09
 5.13E-35 2.39E-26 1.96E-19 1.77E-16 2.90E-14 1.50E-12 1.07E-11 7.58E-11
 3.62E-10 7.04E-10 1.15E-09 1.66E-09 1.98E-09 2.33E-09 2.65E-09 2.77E-09
 2.81E-09 2.78E-09 2.71E-09 2.58E-09 2.37E-09 2.21E-09 2.03E-09 1.83E-09
 1.69E-09 1.50E-09 1.28E-09 1.15E-09 1.02E-09
 5.13E-35 2.39E-26 1.95E-19 1.77E-16 2.90E-14 1.50E-12 1.07E-11 7.54E-11
 3.60E-10 6.99E-10 1.14E-09 1.65E-09 1.97E-09 2.32E-09 2.63E-09 2.75E-09
 2.79E-09 2.76E-09 2.70E-09 2.57E-09 2.36E-09 2.20E-09 2.02E-09 1.82E-09
 1.68E-09 1.49E-09 1.28E-09 1.14E-09 1.02E-09
 5.13E-35 2.39E-26 1.95E-19 1.77E-16 2.89E-14 1.49E-12 1.06E-11 7.50E-11
 3.58E-10 6.95E-10 1.13E-09 1.64E-09 1.95E-09 2.30E-09 2.62E-09 2.73E-09
 2.77E-09 2.74E-09 2.68E-09 2.55E-09 2.34E-09 2.19E-09 2.01E-09 1.81E-09
 1.68E-09 1.49E-09 1.27E-09 1.14E-09 1.01E-09
 5.13E-35 2.39E-26 1.95E-19 1.77E-16 2.88E-14 1.49E-12 1.06E-11 7.46E-11
 3.55E-10 6.90E-10 1.13E-09 1.63E-09 1.94E-09 2.28E-09 2.60E-09 2.71E-09
 2.75E-09 2.72E-09 2.66E-09 2.54E-09 2.33E-09 2.17E-09 2.00E-09 1.81E-09
 1.67E-09 1.48E-09 1.27E-09 1.14E-09 1.01E-09
 5.13E-35 2.39E-26 1.95E-19 1.76E-16 2.87E-14 1.48E-12 1.05E-11 7.39E-11
 3.52E-10 6.82E-10 1.11E-09 1.61E-09 1.91E-09 2.25E-09 2.56E-09 2.67E-09
 2.72E-09 2.69E-09 2.63E-09 2.51E-09 2.31E-09 2.15E-09 1.98E-09 1.79E-09
 1.66E-09 1.47E-09 1.26E-09 1.13E-09 1.00E-09
 5.13E-35 2.39E-26 1.95E-19 1.76E-16 2.86E-14 1.47E-12 1.04E-11 7.32E-11
 3.48E-10 6.74E-10 1.10E-09 1.59E-09 1.89E-09 2.22E-09 2.53E-09 2.64E-09
 2.68E-09 2.66E-09 2.60E-09 2.48E-09 2.28E-09 2.13E-09 1.97E-09 1.78E-09
 1.64E-09 1.46E-09 1.25E-09 1.12E-09 9.99E-10
 5.13E-35 2.39E-26 1.94E-19 1.75E-16 2.85E-14 1.46E-12 1.03E-11 7.23E-11
 3.43E-10 6.65E-10 1.08E-09 1.56E-09 1.86E-09 2.19E-09 2.49E-09 2.60E-09
 2.65E-09 2.62E-09 2.57E-09 2.45E-09 2.26E-09 2.11E-09 1.95E-09 1.76E-09
 1.63E-09 1.45E-09 1.24E-09 1.12E-09 9.92E-10
 5.13E-35 2.39E-26 1.94E-19 1.74E-16 2.82E-14 1.43E-12 1.01E-11 7.08E-11
 3.35E-10 6.47E-10 1.05E-09 1.52E-09 1.81E-09 2.13E-09 2.43E-09 2.53E-09
 2.58E-09 2.56E-09 2.51E-09 2.40E-09 2.21E-09 2.07E-09 1.91E-09 1.73E-09
 1.60E-09 1.43E-09 1.22E-09 1.10E-09 9.80E-10
 5.13E-35 2.39E-26 1.93E-19 1.73E-16 2.79E-14 1.41E-12 9.91E-12 6.91E-11
 3.26E-10 6.29E-10 1.02E-09 1.48E-09 1.76E-09 2.07E-09 2.36E-09 2.47E-09
 2.52E-09 2.50E-09 2.45E-09 2.35E-09 2.17E-09 2.03E-09 1.88E-09 1.70E-09
 1.58E-09 1.41E-09 1.21E-09 1.09E-09 9.68E-10
 5.14E-35 2.39E-26 1.92E-19 1.71E-16 2.74E-14 1.38E-12 9.62E-12 6.67E-11
 3.13E-10 6.03E-10 9.80E-10 1.41E-09 1.68E-09 1.99E-09 2.27E-09 2.38E-09
 2.43E-09 2.42E-09 2.38E-09 2.28E-09 2.11E-09 1.98E-09 1.83E-09 1.66E-09
 1.54E-09 1.38E-09 1.19E-09 1.07E-09 9.52E-10
 5.15E-35 2.39E-26 1.90E-19 1.68E-16 2.64E-14 1.30E-12 9.01E-12 6.17E-11
 2.86E-10 5.49E-10 8.90E-10 1.28E-09 1.53E-09 1.81E-09 2.08E-09 2.19E-09
 2.25E-09 2.25E-09 2.22E-09 2.14E-09 2.00E-09 1.88E-09 1.75E-09 1.59E-09
 1.48E-09 1.33E-09 1.15E-09 1.04E-09 9.25E-10
 5.17E-35 2.38E-26 1.87E-19 1.62E-16 2.51E-14 1.21E-12 8.27E-12 5.57E-11
 2.54E-10 4.85E-10 7.84E-10 1.13E-09 1.35E-09 1.61E-09 1.86E-09 1.97E-09
 2.04E-09 2.06E-09 2.04E-09 1.98E-09 1.86E-09 1.76E-09 1.65E-09 1.51E-09
 1.41E-09 1.27E-09 1.10E-09 9.98E-10 8.94E-10
 5.21E-35 2.37E-26 1.81E-19 1.53E-16 2.30E-14 1.08E-12 7.20E-12 4.73E-11
 2.12E-10 4.00E-10 6.44E-10 9.29E-10 1.11E-09 1.33E-09 1.56E-09 1.67E-09
 1.74E-09 1.78E-09 1.78E-09 1.75E-09 1.67E-09 1.59E-09 1.50E-09 1.39E-09
 1.30E-09 1.18E-09 1.04E-09 9.43E-10 8.50E-10
 5.32E-35 2.34E-26 1.67E-19 1.34E-16 1.89E-14 8.31E-13 5.35E-12 3.38E-11
 1.46E-10 2.74E-10 4.39E-10 6.36E-10 7.66E-10 9.28E-10 1.11E-09 1.20E-09
 1.27E-09 1.32E-09 1.34E-09 1.34E-09 1.31E-09 1.27E-09 1.21E-09 1.14E-09
 1.09E-09 1.00E-09 8.98E-10 8.27E-10 7.54E-10
 5.47E-35 2.31E-26 1.51E-19 1.13E-16 1.51E-14 6.28E-13 3.93E-12 2.41E-11
 1.02E-10 1.90E-10 3.05E-10 4.45E-10 5.39E-10 6.60E-10 8.00E-10 8.75E-10
 9.37E-10 9.85E-10 1.01E-09 1.02E-09 1.01E-09 9.88E-10 9.58E-10 9.15E-10
 8.80E-10 8.26E-10 7.52E-10 7.02E-10 6.48E-10
 5.66E-35 2.25E-26 1.31E-19 9.21E-17 1.15E-14 4.54E-13 2.77E-12 1.66E-11
 6.92E-11 1.29E-10 2.07E-10 3.03E-10 3.69E-10 4.55E-10 5.58E-10 6.16E-10
 6.65E-10 7.06E-10 7.26E-10 7.40E-10 7.40E-10 7.30E-10 7.14E-10 6.90E-10
 6.69E-10 6.36E-10 5.89E-10 5.57E-10 5.22E-10
 5.93E-35 2.16E-26 1.07E-19 6.90E-17 8.01E-15 2.96E-13 1.74E-12 1.00E-11
 4.07E-11 7.48E-11 1.20E-10 1.76E-10 2.15E-10 2.66E-10 3.31E-10 3.68E-10
 4.02E-10 4.32E-10 4.48E-10 4.62E-10 4.67E-10 4.65E-10 4.58E-10 4.47E-10
 4.37E-10 4.20E-10 3.95E-10 3.77E-10 3.58E-10
 6.05E-35 2.09E-26 9.38E-20 5.69E-17 6.26E-15 2.17E-13 1.23E-12 6.76E-12
 2.63E-11 4.77E-11 7.54E-11 1.10E-10 1.34E-10 1.67E-10 2.09E-10 2.34E-10
 2.57E-10 2.80E-10 2.92E-10 3.05E-10 3.12E-10 3.14E-10 3.13E-10 3.08E-10
 3.03E-10 2.94E-10 2.80E-10 2.69E-10 2.58E-10
 6.00E-35 2.00E-26 8.36E-20 4.80E-17 4.91E-15 1.56E-13 8.37E-13 4.34E-12
 1.61E-11 2.86E-11 4.46E-11 6.46E-11 7.87E-11 9.78E-11 1.23E-10 1.38E-10
 1.53E-10 1.68E-10 1.77E-10 1.87E-10 1.95E-10 1.98E-10 2.00E-10 2.00E-10
 1.99E-10 1.96E-10 1.89E-10 1.84E-10 1.78E-10'''

ne_vals = [float(s) for s in ne_text.split() if len(s.strip()) > 0]
Te_vals = [float(s) for s in Te_text.split() if len(s.strip()) > 0]
pec_vals = [float(s) for s in pec_text.split() if len(s.strip()) > 0]

log_ne = np.log10(ne_vals)
log_Te = np.log10(Te_vals)
log_pec = np.log10(np.array(pec_vals).reshape(len(ne_vals), len(Te_vals)))

pec_interpolator = RegularGridInterpolator(
    (log_ne, log_Te), log_pec, bounds_error=False, fill_value=-35.0
)

# 3. Create high-fidelity interpolators for the regular grid
print("Building interpolators for local parameters...")
ne_interp = sim.get_interpolator('ne', kind='linear')
Te_interp = sim.get_interpolator('Te', kind='linear')
Ti_interp = sim.get_interpolator('ti', kind='linear')
nD_interp = sim.get_interpolator('nD', kind='linear')

b_tot_interp = TriangularMeshInterpolator(
    grid_data=sim.mesh.b_tot, kind='linear', **sim._common_interp_kwargs
)

# --- CALCULATE POLOIDAL GRID DIRECTION VECTORS ---
# self.x is (ny, nx), self.y is (ny, nx)
# Compute derivative along the poloidal index (nx, axis 2 of mesh._r)
x_coord = sim.mesh.x
y_coord = sim.mesh.y

dR_dx = np.zeros_like(x_coord)
dZ_dx = np.zeros_like(y_coord)

# Central differences for internal cells, forward/backward for boundaries
dR_dx[:, 1:-1] = (x_coord[:, 2:] - x_coord[:, :-2]) / 2.0
dR_dx[:, 0] = x_coord[:, 1] - x_coord[:, 0]
dR_dx[:, -1] = x_coord[:, -1] - x_coord[:, -2]

dZ_dx[:, 1:-1] = (y_coord[:, 2:] - y_coord[:, :-2]) / 2.0
dZ_dx[:, 0] = y_coord[:, 1] - y_coord[:, 0]
dZ_dx[:, -1] = y_coord[:, -1] - y_coord[:, -2]

# Poloidal unit vector tangent to flux surface
ds = np.sqrt(dR_dx**2 + dZ_dx**2)
ok = ds > 0
cos_gamma = np.divide(dR_dx, ds, out=np.zeros_like(dR_dx), where=ok)

# R-component of the magnetic field: B_pol * cos(gamma)
# bb[0] is B_pol
b_R_grid_data = np.abs(sim.mesh.bb[0]) * cos_gamma

b_R_interp = TriangularMeshInterpolator(
    grid_data=b_R_grid_data, kind='linear', **sim._common_interp_kwargs
)

# Evaluate variables on the 2D regular grid
print("Evaluating parameters on a 200x400 regular grid...")
ne_grid = ne_interp.evaluate(R_mesh, Z_mesh)
Te_grid = Te_interp.evaluate(R_mesh, Z_mesh)
Ti_grid = Ti_interp.evaluate(R_mesh, Z_mesh)
nD_grid = nD_interp.evaluate(R_mesh, Z_mesh)
B_grid = b_tot_interp.evaluate(R_mesh, Z_mesh)
B_R_grid = b_R_interp.evaluate(R_mesh, Z_mesh)

# Identify which points are inside the valid plasma grid
valid_mask = ~np.isnan(ne_grid)

# Clean up NaNs
ne_grid = np.nan_to_num(ne_grid, nan=1e15)
Te_grid = np.nan_to_num(Te_grid, nan=0.1)
Ti_grid = np.nan_to_num(Ti_grid, nan=0.1)
nD_grid = np.nan_to_num(nD_grid, nan=1e11)
B_grid = np.nan_to_num(B_grid, nan=0.1)
B_R_grid = np.nan_to_num(B_R_grid, nan=0.0)

# 4. Calculate local emissivity (SI units: photons / m^3 / s)
# Convert ne from m^-3 to cm^-3 for ADAS lookup
# To avoid log10 of NaNs or zeros in vacuum, we query using safe dummy values in vacuum regions
safe_ne = np.where(valid_mask, ne_grid, 1e15)
safe_Te = np.where(valid_mask, Te_grid, 0.1)

log_ne_query = np.log10(safe_ne * 1e-6)
log_Te_query = np.log10(safe_Te)

query_points = np.stack([log_ne_query, log_Te_query], axis=-1)
log_pec_grid = pec_interpolator(query_points)
pec_grid = 10**log_pec_grid

# E = PEC (cm^3/s) * 1e-6 (m^3/cm^3) * nD (m^-3) * ne (m^-3)
# To avoid NaN propagation, we use safe variables
safe_nD = np.nan_to_num(nD_grid, nan=0.0)
safe_ne_mult = np.nan_to_num(ne_grid, nan=0.0)
emissivity = pec_grid * 1e-6 * safe_nD * safe_ne_mult
# Set emissivity to exactly zero outside the valid plasma grid
emissivity = np.where(valid_mask, emissivity, 0.0)

# 5. Integrate along horizontal lines of sight (chords)
dr = r_grid[1] - r_grid[0]

# Total integrated brightness
integrated_brightness = np.sum(emissivity, axis=1) * dr / (4.0 * np.pi)

# Separate integrated brightness into the 4 ion temperature bins
bin_names = ['[0, 30) eV', '[30, 100) eV', '[100, 300) eV', '[300, 1000) eV']
integrated_brightness_bins = [np.zeros(nz) for _ in range(4)]

for j in range(nz):
    for k in range(nr):
        if not valid_mask[j, k]:
            continue
        local_Ti = Ti_grid[j, k]
        local_E = emissivity[j, k]
        
        if np.isnan(local_Ti) or np.isnan(local_E):
            continue
            
        contrib = local_E * dr / (4.0 * np.pi)
        
        if 0.0 <= local_Ti < 30.0:
            integrated_brightness_bins[0][j] += contrib
        elif 30.0 <= local_Ti < 100.0:
            integrated_brightness_bins[1][j] += contrib
        elif 100.0 <= local_Ti < 300.0:
            integrated_brightness_bins[2][j] += contrib
        elif 300.0 <= local_Ti < 1000.0:
            integrated_brightness_bins[3][j] += contrib
            
# 6. Integrated Spectral Profile along a specific horizontal chord near X-point
target_z = -1.0
z_idx = np.argmin(np.abs(z_grid - target_z))
real_z = z_grid[z_idx]
print(f"Calculating spectral profile at Z = {real_z:.3f} m...")

dlam_vals = np.linspace(-2.5, 2.5, 201)
spectral_gauss = np.zeros_like(dlam_vals)
spectral_stark = np.zeros_like(dlam_vals)

# Neutral temperature contribution bins requested by user
bin_names = ['[0, 30) eV', '[30, 100) eV', '[100, 300) eV', '[300, 1000) eV']
spectral_bins_gauss = [np.zeros_like(dlam_vals) for _ in range(4)]
spectral_bins_stark = [np.zeros_like(dlam_vals) for _ in range(4)]

# Integrate along R for this vertical coordinate
for k in range(nr):
    if not valid_mask[z_idx, k]:
        continue
    R = r_grid[k]
    local_ne = ne_grid[z_idx, k]
    local_Te = Te_grid[z_idx, k]
    local_Ti = Ti_grid[z_idx, k]
    local_B = B_grid[z_idx, k]
    local_B_R = B_R_grid[z_idx, k]
    local_E = emissivity[z_idx, k]
    
    if np.isnan(local_ne) or np.isnan(local_Ti) or np.isnan(local_B) or np.isnan(local_E):
        continue
        
    # Local Doppler width
    sigma = gwidth(local_Ti, 656.279)
    # Local Stark HWHM
    gamma = StarkHa(local_ne)
    
    # Isotropic emission contribution
    contrib = local_E * dr / (4.0 * np.pi)
    
    # Calculate geometric angle components
    # cos(theta) = B_R / B_tot (since LOS vector is along R)
    cos_theta = local_B_R / local_B if local_B > 0 else 0.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    cos2_theta = cos_theta**2
    sin2_theta = 1.0 - cos2_theta
    
    # Doppler & Zeeman with geometric angle dependence
    shift = 0.02 * local_B
    local_shape_gauss = sin2_theta * gauss(dlam_vals, 1.0, 0.0, sigma) + \
                        0.5 * (1.0 + cos2_theta) * gauss(dlam_vals, 1.0, shift, sigma) + \
                        0.5 * (1.0 + cos2_theta) * gauss(dlam_vals, 1.0, -shift, sigma)
    contrib_gauss = contrib * (local_shape_gauss / 2.0) # Normalization factor
    spectral_gauss += contrib_gauss
    
    # Doppler, Zeeman & Stark with geometric angle dependence
    local_shape_stark = voigt_zeeman_angle(dlam_vals, 1.0, 0.0, sigma, gamma, local_B, cos2_theta)
    contrib_stark = contrib * (local_shape_stark / 2.0) # Normalization factor
    spectral_stark += contrib_stark
    
    # Sort into ion temperature bin
    if 0.0 <= local_Ti < 30.0:
        spectral_bins_gauss[0] += contrib_gauss
        spectral_bins_stark[0] += contrib_stark
    elif 30.0 <= local_Ti < 100.0:
        spectral_bins_gauss[1] += contrib_gauss
        spectral_bins_stark[1] += contrib_stark
    elif 100.0 <= local_Ti < 300.0:
        spectral_bins_gauss[2] += contrib_gauss
        spectral_bins_stark[2] += contrib_stark
    elif 300.0 <= local_Ti < 1000.0:
        spectral_bins_gauss[3] += contrib_gauss
        spectral_bins_stark[3] += contrib_stark
        
# 7. Plotting the results
print("Generating raytracing plots...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout='constrained')

# Calculate emissivity directly on the original SOLPS quadrangular grid
ne_solps = sim.get_data('ne')
Te_solps = sim.get_data('Te')
nD_solps = sim.get_data('nD')

ne_solps_clean = np.nan_to_num(ne_solps, nan=0.0)
Te_solps_clean = np.nan_to_num(Te_solps, nan=0.1)
nD_solps_clean = np.nan_to_num(nD_solps, nan=0.0)

log_ne_query = np.log10(np.clip(ne_solps_clean * 1e-6, 10**log_ne[0], 10**log_ne[-1]))
log_Te_query = np.log10(np.clip(Te_solps_clean, 10**log_Te[0], 10**log_Te[-1]))

query_points = np.stack([log_ne_query, log_Te_query], axis=-1)
log_pec_solps = pec_interpolator(query_points)
pec_solps = 10**log_pec_solps
emissivity_solps = pec_solps * 1e-6 * nD_solps_clean * ne_solps_clean

# Left: 2D local emissivity map on the original SOLPS quad grid
from matplotlib.colors import LogNorm
from matplotlib.collections import PolyCollection

polygons = sim.mesh.get_grid_polygons()
emissivity_solps_flat = emissivity_solps.flatten()

# Filter valid cells to prevent warnings in LogNorm
valid_mask_solps = (emissivity_solps_flat > 1e12) & np.isfinite(emissivity_solps_flat)
poly_valid = polygons[valid_mask_solps]
data_valid = emissivity_solps_flat[valid_mask_solps]

im = PolyCollection(poly_valid, array=data_valid, cmap='inferno', norm=LogNorm(vmin=1e12, vmax=np.max(data_valid)), edgecolors='none')
axes[0].add_collection(im)
fig.colorbar(im, ax=axes[0], label='Emissivity (photons/m^3/s)')

# Plot EIRENE limiter boundary if present
if sim.limiter is not None:
    from matplotlib.collections import LineCollection
    limiter_lc = LineCollection(sim.limiter, colors='black', linewidths=1.5, label='Limiter')
    axes[0].add_collection(limiter_lc)

axes[0].set_xlim(1.3, 1.75)
axes[0].set_ylim(-1.5, -0.9)
axes[0].set_xlabel("Major Radius R [m]")
axes[0].set_ylabel("Vertical Position Z [m]")
axes[0].set_title("2D local H-alpha Emissivity Map")
axes[0].set_aspect(1)

# Middle: Doppler & Zeeman only profile at Z = -1.0m (with temperature bin contributions)
axes[1].plot(dlam_vals, spectral_gauss, label='Total Doppler & Zeeman', lw=3, color='black')

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
for idx, name in enumerate(bin_names):
    if np.max(spectral_bins_gauss[idx]) > 0:
        axes[1].plot(dlam_vals, spectral_bins_gauss[idx], label=f'Ti: {name}', lw=2, color=colors[idx], linestyle='--')
        
axes[1].set_yscale('log')
axes[1].set_ylim(1e10, 1e19)
axes[1].set_xlabel("Wavelength Shift (nm)")
axes[1].set_ylabel("Spectral Brightness (photons / s / m^2 / sr / nm)")
axes[1].set_title(f"Doppler & Zeeman Profile (Angle-dep) at Z = {real_z:.2f} m")
axes[1].grid(True, which='both', linestyle=':')
axes[1].legend()

# Right: Line-integrated spectral profile at Z = -1.0m including Stark (with temperature bin contributions)
axes[2].plot(dlam_vals, spectral_stark, label='Total Stark Profile', lw=3, color='black')

for idx, name in enumerate(bin_names):
    if np.max(spectral_bins_stark[idx]) > 0:
        axes[2].plot(dlam_vals, spectral_bins_stark[idx], label=f'Ti: {name}', lw=2, color=colors[idx], linestyle='--')
        
axes[2].set_xlabel("Wavelength Shift (nm)")
axes[2].set_ylim(1e10, 1e19)
axes[2].set_ylabel("Spectral Brightness (photons / s / m^2 / sr / nm)")
axes[2].set_title(f"Stark Broadened Profile (Angle-dep) at Z = {real_z:.2f} m")
axes[2].set_yscale('log')
axes[2].legend()
axes[2].grid(True, which='both', linestyle=':')
plt.show()
