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

def plot_total_neutrals():
    print("Loading SOLPS and EIRENE data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate", fort44_file=f"{data_dir}/fort.44")
    
    mesh = sim.mesh
    triangulation = mesh._triangulation
    
    # 1. Total D Neutrals (Atoms + 2*Molecules)
    if sim.density_neutral is None or sim.density_molecular is None:
        print("Error: Neutral or molecular data not found.")
        return
        
    d_atoms = sim.density_neutral[0]
    d2_mols = sim.density_molecular[0]
    nd_total = d_atoms + 2 * d2_mols
    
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

    v_atoms = get_vertex_values(d_atoms)
    v_total = get_vertex_values(nd_total)
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
    r_lim, z_lim = (1.3, 2.0), (-1.5, -0.7)
    from matplotlib.colors import LogNorm
    norm = LogNorm(vmin=1e15, vmax=1e22)
    cmap = 'viridis'
    
    # Panel 1: D Atoms
    print("Plotting D Atoms...")
    tpc1 = ax1.tripcolor(triangulation, v_atoms, cmap=cmap, norm=norm, shading='gouraud')
    fig.colorbar(tpc1, ax=ax1, label='Density (m-3)')
    ax1.set_title('D Atoms Only')
    ax1.set_xlim(r_lim); ax1.set_ylim(z_lim); ax1.set_aspect('equal')
    ax1.plot(sim.separatrix_r, sim.separatrix_z, 'k--', lw=0.5, alpha=0.3)
    
    # Panel 2: Total D Neutrals (D + 2*D2)
    print("Plotting Total Neutrals...")
    tpc2 = ax2.tripcolor(triangulation, v_total, cmap=cmap, norm=norm, shading='gouraud')
    fig.colorbar(tpc2, ax=ax2, label='Density (m-3)')
    ax2.set_title('Total D Neutrals (D + 2*D2)')
    ax2.set_xlim(r_lim); ax2.set_ylim(z_lim); ax2.set_aspect('equal')
    ax2.plot(sim.separatrix_r, sim.separatrix_z, 'k--', lw=0.5, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_total_neutrals()
