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
from solps_tools.solps import SOLPS

def plot_molecular_density():
    print("Loading SOLPS and EIRENE data...")
    mesh_file = os.path.join(script_dir, 'data', 'example', 'b2fgmtry')
    state_file = os.path.join(script_dir, 'data', 'example', 'b2fstate')
    fort44_file = os.path.join(script_dir, 'data', 'example', 'fort.44')
    sim = SOLPS(mesh_file, state_file, fort44_file=fort44_file)
    
    mesh = sim.mesh
    triangulation = mesh._triangulation
    
    # Use the pre-parsed molecular density from EIRENE
    if sim.density_molecular is None:
        print("Error: Molecular density not found in simulation data.")
        return
        
    # If there are multiple molecule species, take the first one (usually D2)
    dm = sim.density_molecular[0]
    
    # Vertex averaging logic
    def get_vertex_values(cell_data):
        tri_cell_values = cell_data[mesh.triangles_to_grid_map[:, 0], mesh.triangles_to_grid_map[:, 1]]
        nv = mesh.vertex_coords.shape[0]
        verts = mesh.triangles.ravel()
        weights = np.repeat(tri_cell_values, 3)
        sums = np.bincount(verts, weights=weights, minlength=nv)
        cnts = np.bincount(verts, minlength=nv)
        v_vals = np.zeros(nv)
        ok = cnts > 0
        v_vals[ok] = sums[ok] / cnts[ok]
        return v_vals

    v_vals = get_vertex_values(dm)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    r_lim, z_lim = (1.3, 2.0), (-1.5, -0.7)
    from matplotlib.colors import LogNorm
    
    print("Plotting Molecular Density...")
    tpc = ax.tripcolor(triangulation, v_vals, cmap='viridis', 
                       norm=LogNorm(vmin=1e11, vmax=1e22), shading='gouraud')
    
    fig.colorbar(tpc, ax=ax, label='nD2 (m-3)')
    ax.set_title('Molecular Deuterium Density (D2) - Log Scale')
    ax.set_xlabel('R (m)')
    ax.set_ylabel('Z (m)')
    ax.set_xlim(r_lim)
    ax.set_ylim(z_lim)
    ax.set_aspect('equal')
    # Add separatrix
    ax.plot(sim.separatrix_r, sim.separatrix_z, 'k--', lw=0.5, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_molecular_density()
