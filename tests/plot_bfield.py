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

def plot_bfield_vectors():
    print("Initializing SOLPS data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    solps_sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    
    # Define a coarser grid for quiver (to avoid clutter)
    r_lim = (1.2, 2.6)
    z_lim = (-1.5, 1.5)
    nr, nz = 100, 100
    
    r_vec = np.linspace(r_lim[0], r_lim[1], nr)
    z_vec = np.linspace(z_lim[0], z_lim[1], nz)
    R, Z = np.meshgrid(r_vec, z_vec)
    
    from solps_tools.solps import TriangularMeshInterpolator
    # Use the new cylindrical interpolators
    # index 0 is R (Br), index 2 is Z (Bz)
    print("Sampling Br and Bz components...")
    interp_br = TriangularMeshInterpolator(grid_data=solps_sim.b_field_cylindrical[0], kind='linear', **solps_sim._common_interp_kwargs)
    interp_bz = TriangularMeshInterpolator(grid_data=solps_sim.b_field_cylindrical[2], kind='linear', **solps_sim._common_interp_kwargs)
    
    br = sample2d(interp_br, R, Z)
    bz = sample2d(interp_bz, R, Z)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Background: Electron density for context
    interp_ne = TriangularMeshInterpolator(grid_data=solps_sim.electron_density, kind='linear', **solps_sim._common_interp_kwargs)
    ne_resampled = sample2d(interp_ne, R, Z)
    im = ax.pcolormesh(R, Z, ne_resampled, cmap='viridis', norm=LogNorm(vmin=1e18, vmax=1e22), alpha=0.3, shading='auto')
    
    # Quiver plot for Magnetic Field
    print("Generating quiver plot...")
    # Scale might need adjustment depending on the B field magnitude
    q = ax.quiver(R, Z, br, bz, color='red', scale=20, width=0.003, label='B vector')
    
    ax.quiverkey(q, 0.9, 0.9, 1, r'$1\ T$', labelpos='E', coordinates='figure')
    
    ax.set_title('Poloidal Magnetic Field Vectors (Br, Bz)')
    ax.set_xlabel('R (m)')
    ax.set_ylabel('Z (m)')
    ax.set_xlim(r_lim)
    ax.set_ylim(z_lim)
    ax.set_aspect('equal')
    ax.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_bfield_vectors()
