import sys
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))
from solps_tools.solps import SOLPS
from solps_tools.mesh_geometry import process_mesh
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import solps_tools.tools as tools
from matplotlib.colors import LogNorm

def compare_plots(mat_file, b2_mesh, b2_state, fort44):
    print("Loading data for comparison...")
    # Load Direct (uses our fixed tools)
    mesh_file = os.path.join(script_dir, 'data', 'example', 'b2fgmtry')
    state_file = os.path.join(script_dir, 'data', 'example', 'b2fstate')
    fort44_file = os.path.join(script_dir, 'data', 'example', 'fort.44')
    ds = SOLPS(mesh_file, state_file, fort44_file=fort44_file).export_to_xarray()
    crx = ds.crx.values
    cry = ds.cry.values
    nd_direct = ds.nD.values
    
    # Load MAT
    mat_data = sio.loadmat(mat_file)
    nd_mat = mat_data['nD']
    # Alignment: MAT is (nx, ny) -> transpose to (ny, nx)
    nd_mat_aligned = nd_mat.T 
    
    # Mesh
    vertex_coords, triangles, t2g_map = process_mesh(crx.transpose(2, 0, 1), cry.transpose(2, 0, 1))
    iy, ix = t2g_map[:, 0], t2g_map[:, 1]
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
    r_lim, z_lim = (1.3, 2.0), (-1.5, -0.7)
    norm = LogNorm(vmin=1e11, vmax=1e22)
    cmap = 'viridis'
    
    # Direct nD
    print("Plotting Direct nD...")
    tpc1 = ax1.tripcolor(vertex_coords[:, 0], vertex_coords[:, 1], triangles, 
                         facecolors=nd_direct[iy, ix], cmap=cmap, norm=norm)
    fig.colorbar(tpc1, ax=ax1, label='nD (m-3)')
    ax1.set_title('Neutral Density (Direct Parser)')
    ax1.set_xlim(r_lim); ax1.set_ylim(z_lim); ax1.set_aspect('equal')
    ax1.set_xlabel('R (m)'); ax1.set_ylabel('Z (m)')
    
    # MAT nD
    print("Plotting MAT nD...")
    tpc2 = ax2.tripcolor(vertex_coords[:, 0], vertex_coords[:, 1], triangles, 
                         facecolors=nd_mat_aligned[iy, ix], cmap=cmap, norm=norm)
    fig.colorbar(tpc2, ax=ax2, label='nD (m-3)')
    ax2.set_title('Neutral Density (MAT File)')
    ax2.set_xlim(r_lim); ax2.set_ylim(z_lim); ax2.set_aspect('equal')
    ax2.set_xlabel('R (m)')
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    compare_plots('SPARC_V2y_10MW_run_03_0.mat', 'example/b2fgmtry', 'example/b2fstate', 'example/fort.44')
