import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(script_dir, '..')))

from solps_tools.solps import SOLPS
from solps_tools.plot import plot_quadrangle_mesh, plot_triangle_mesh

def generate_mesh_examples():
    print("======================================================================")
    print("SOLPS VISUALIZATION EXAMPLES")
    print("======================================================================")
    
    # 1. Load SOLPS simulation
    data_dir = os.path.join(script_dir, 'data', 'example')
    print(f"Loading SOLPS data from {data_dir}...")
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    
    # Define a shared viewport focused on the divertor region
    r_lim, z_lim = (1.3, 2.0), (-1.5, -0.7)
    
    # Create a 2x3 figure layout
    fig, axes = plt.subplots(2, 3, figsize=(20, 14), sharex=True, sharey=True, layout='constrained')
    
    # --- Row 1, Col 1: Raw Quadrangle Mesh Grid ---
    print("1. Plotting raw quadrangle mesh grid...")
    ax1 = axes[0, 0]
    plot_quadrangle_mesh(sim.mesh, ax=ax1)
    ax1.set_title("1. Quadrangle Grid Topology\n(No Data, Edge Only)")
    
    # --- Row 1, Col 2: Quadrangle Mesh Colored by ne ---
    print("2. Plotting quadrangle mesh colored by ne...")
    ax2 = axes[0, 1]
    # Re-use plot_quadrangle_mesh but with data
    plot_quadrangle_mesh(sim.mesh, solps_data=sim.electron_density, ax=ax2)
    # Customize the colorbar and norm manually on the returned collection
    collection = ax2.collections[-1]
    collection.set_norm(LogNorm(vmin=1e16, vmax=sim.electron_density.max()))
    collection.set_cmap('viridis')
    fig.colorbar(collection, ax=ax2, label="ne (m-3)")
    ax2.set_title("2. Quadrangle Grid colored by $n_e$\n(PolyCollection Mapping)")
    
    # --- Row 1, Col 3: Unified plot_spatial for ne (Comparison) ---
    print("3. Plotting unified plot_spatial for ne...")
    ax3 = axes[0, 2]
    # Unified API handles LogNorm, labels, and separatrix overlay automatically
    sim.plot_spatial('ne', ax=ax3, cmap='viridis', vmin=1e16, vmax=sim.electron_density.max(), show_separatrix=True)
    ax3.set_title("3. Unified plot_spatial($n_e$)\n(LogNorm + Separatrix)")
    
    # --- Row 2, Col 1: Raw Triangle Mesh Grid ---
    print("4. Plotting raw triangle mesh grid...")
    ax4 = axes[1, 0]
    plot_triangle_mesh(sim.mesh, ax=ax4)
    ax4.set_title("4. Decomposed Triangle Grid\n(No Data, Edge Only)")
    
    # --- Row 2, Col 2: Triangle Mesh Colored by Te ---
    print("5. Plotting triangle mesh colored by Te...")
    ax5 = axes[1, 1]
    plot_triangle_mesh(sim.mesh, solps_data=sim.electron_temperature, ax=ax5)
    collection = ax5.collections[-1]
    collection.set_cmap('inferno')
    fig.colorbar(collection, ax=ax5, label="Te (eV)")
    ax5.set_title("5. Triangle Grid colored by $T_e$\n(4 Triangles per Cell)")
    
    # --- Row 2, Col 3: Unified plot_spatial for Te (Comparison) ---
    print("6. Plotting unified plot_spatial for Te...")
    ax6 = axes[1, 2]
    sim.plot_spatial('Te', ax=ax6, cmap='inferno', vmin=1.0, vmax=100.0, show_separatrix=True)
    ax6.set_title("6. Unified plot_spatial($T_e$)\n(LogNorm + Separatrix)")
    
    # Apply shared divertor limits to all panels
    for ax in axes.flatten():
        ax.set_xlim(r_lim)
        ax.set_ylim(z_lim)
        
    plt.suptitle("SOLPS Grid & Visualization Architecture: Comparative Examples", fontsize=20, weight='bold')
    plt.show()
    print("======================================================================")

if __name__ == "__main__":
    generate_mesh_examples()
