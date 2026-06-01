import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from solps_tools.tools import load_solps_data, process_mesh

def plot_solps_results(mesh_file, state_file, fort44_file):
    # 1. Load the data
    print(f"Loading data from {mesh_file} and {state_file}...")
    ds = load_solps_data(mesh_file, state_file, fort44_file=fort44_file, debug=True)
    
    # 2. Extract geometry and data
    # crx, cry have shape (rad, pol, corner) -> (ny, nx, 4)
    # ne, Te have shape (rad, pol) -> (ny, nx)
    crx = ds.crx.values
    cry = ds.cry.values
    ne = ds.ne.values
    te = ds.Te.values
    
    # 3. Process the mesh for plotting
    # process_mesh expects (4, ny, nx)
    # We need to transpose back: (ny, nx, 4) -> (4, ny, nx)
    r_vertices = crx.transpose(2, 0, 1)
    z_vertices = cry.transpose(2, 0, 1)
    
    print("Processing mesh...")
    vertex_coords, triangles, t2g_map = process_mesh(r_vertices, z_vertices)
    
    # Map the cell data to the triangles
    # ne is (ny, nx). t2g_map is (2*ng, 2) with (iy, ix)
    iy = t2g_map[:, 0]
    ix = t2g_map[:, 1]
    
    ne_tri = ne[iy, ix]
    # 4. Create the plot
    from matplotlib.colors import LogNorm
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 8), sharex=True, sharey=True)
    
    # Map cell data to triangles
    iy, ix = t2g_map[:, 0], t2g_map[:, 1]
    ne_tri = ne[iy, ix]
    te_tri = te[iy, ix]
    nd_tri = ds.nD.values[iy, ix]
    
    # Axis limits
    r_lim = (1.3, 2.0)
    z_lim = (-1.5, -0.7)
    
    # Plot Electron Density
    print("Plotting Electron Density...")
    tpc1 = ax1.tripcolor(vertex_coords[:, 0], vertex_coords[:, 1], triangles, 
                         facecolors=ne_tri, cmap='viridis', shading='flat',
                         norm=LogNorm(vmin=1e20, vmax=1e22))
    fig.colorbar(tpc1, ax=ax1, label='ne (m-3)')
    ax1.set_title('Electron Density (Log)')
    ax1.set_xlabel('R (m)')
    ax1.set_ylabel('Z (m)')
    ax1.set_xlim(r_lim)
    ax1.set_ylim(z_lim)
    ax1.set_aspect('equal')
    
    # Plot Electron Temperature
    print("Plotting Electron Temperature...")
    tpc2 = ax2.tripcolor(vertex_coords[:, 0], vertex_coords[:, 1], triangles, 
                         facecolors=te_tri, cmap='viridis', shading='flat',
                         norm=LogNorm(vmin=1e0, vmax=1e3))
    fig.colorbar(tpc2, ax=ax2, label='Te (eV)')
    ax2.set_title('Electron Temperature (Log)')
    ax2.set_xlabel('R (m)')
    ax2.set_aspect('equal')

    # Plot Neutral Density
    print("Plotting Neutral Density...")
    # Swapped user's nD vmin/vmax (1e22/1e11) to (1e11/1e22)
    tpc3 = ax3.tripcolor(vertex_coords[:, 0], vertex_coords[:, 1], triangles, 
                         facecolors=nd_tri, cmap='viridis', shading='flat',
                         norm=LogNorm(vmin=1e11, vmax=1e22))
    fig.colorbar(tpc3, ax=ax3, label='nD (m-3)')
    ax3.set_title('Neutral Density (Log)')
    ax3.set_xlabel('R (m)')
    ax3.set_aspect('equal')

    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    mesh_path = 'example/b2fgmtry'
    state_path = 'example/b2fstate'
    fort44_path = 'example/fort.44'
    
    plot_solps_results(mesh_path, state_path, fort44_path)

