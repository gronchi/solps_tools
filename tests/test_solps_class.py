import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))
from solps_tools.solps import SOLPS, sample2d
from matplotlib.colors import LogNorm

def test_solps_class():
    print("Testing SOLPS class and generating plots...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    b2_mesh = f'{data_dir}/b2fgmtry'
    b2_state = f'{data_dir}/b2fstate'
    fort44 = f'{data_dir}/fort.44'
    
    # Initialize
    solps_sim = SOLPS(b2_mesh, b2_state, fort44_file=fort44)
    
    # Define Resampling Grid (Divertor Region)
    r_lim = (1.3, 2.0)
    z_lim = (-1.5, -0.7)
    nr, nz = 500, 500
    
    r_vec = np.linspace(r_lim[0], r_lim[1], nr)
    z_vec = np.linspace(z_lim[0], z_lim[1], nz)
    R, Z = np.meshgrid(r_vec, z_vec)
    
    # Sample ne and Te
    print(f"Resampling ne and Te on {nr}x{nz} grid...")
    from solps_tools.solps import TriangularMeshInterpolator
    interp_ne = TriangularMeshInterpolator(grid_data=solps_sim.electron_density, kind='linear', **solps_sim._common_interp_kwargs)
    interp_te = TriangularMeshInterpolator(grid_data=solps_sim.electron_temperature, kind='linear', **solps_sim._common_interp_kwargs)
    
    ne_resampled = sample2d(interp_ne, R, Z)
    te_resampled = sample2d(interp_te, R, Z)

    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Electron Density
    im1 = ax1.pcolormesh(R, Z, ne_resampled, cmap='viridis', norm=LogNorm(vmin=1e20, vmax=1e22), shading='auto')
    fig.colorbar(im1, ax=ax1, label='ne (m-3)')
    ax1.set_title('Resampled Electron Density (ne)')
    ax1.set_xlabel('R (m)')
    ax1.set_ylabel('Z (m)')
    ax1.set_aspect('equal')
    
    # Electron Temperature
    im2 = ax2.pcolormesh(R, Z, te_resampled, cmap='viridis', norm=LogNorm(vmin=1e0, vmax=1e3), shading='auto')
    fig.colorbar(im2, ax=ax2, label='Te (eV)')
    ax2.set_title('Resampled Electron Temperature (Te)')
    ax2.set_xlabel('R (m)')
    ax2.set_aspect('equal')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    test_solps_class()
