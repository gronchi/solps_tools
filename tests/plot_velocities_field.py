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
from solps_tools.solps import SOLPS, sample2d, TriangularMeshInterpolator
from matplotlib.colors import LogNorm

def plot_velocities_field(species='D_1+'):
    print(f"Initializing SOLPS data for {species} velocity plot...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    solps_sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    
    # Grid limits (using broader view requested by user)
    r_lim = (1.2, 2.6)
    z_lim = (-1.5, 1.5)
    nr, nz = 80, 80 # Slightly coarser for quiver visibility
    
    r_vec = np.linspace(r_lim[0], r_lim[1], nr)
    z_vec = np.linspace(z_lim[0], z_lim[1], nz)
    R, Z = np.meshgrid(r_vec, z_vec)
    
    print(f"Sampling velocity components for {species}...")
    if species not in solps_sim.species_list:
        print(f"Error: Species {species} not found in simulation.")
        return
        
    species_idx = solps_sim.species_list.index(species)
        
    interp_vr = TriangularMeshInterpolator(grid_data=solps_sim.velocities_cylindrical[species_idx, 0], kind='linear', **solps_sim._common_interp_kwargs)
    interp_vz = TriangularMeshInterpolator(grid_data=solps_sim.velocities_cylindrical[species_idx, 2], kind='linear', **solps_sim._common_interp_kwargs)
    
    vr = sample2d(interp_vr, R, Z)
    vz = sample2d(interp_vz, R, Z)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 12))
    
    # Background: Species density for context
    interp_density = TriangularMeshInterpolator(grid_data=solps_sim.species_density[species_idx], kind='linear', **solps_sim._common_interp_kwargs)
    density = sample2d(interp_density, R, Z)
    im = ax.pcolormesh(R, Z, density, cmap='viridis', norm=LogNorm(vmin=1e16, vmax=1e22), alpha=0.3, shading='auto')
    fig.colorbar(im, ax=ax, label=f'{species} Density (m-3)')
    
    # Quiver plot for Velocities
    print("Generating quiver plot...")
    # Velocity magnitude for color or scaling
    v_mag = np.sqrt(vr**2 + vz**2)
    
    q = ax.quiver(R, Z, vr, vz, v_mag, cmap='magma', scale=5e5, width=0.002)
    fig.colorbar(q, ax=ax, label='Velocity Magnitude (m/s)')
    
    ax.set_title(f'Poloidal Velocity Field for {species}')
    ax.set_xlabel('R (m)')
    ax.set_ylabel('Z (m)')
    ax.set_xlim(r_lim)
    ax.set_ylim(z_lim)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_velocities_field(species='D_1+')
