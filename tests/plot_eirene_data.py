import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))
from solps_tools.solps import SOLPS
from solps_tools.eirene.eirene import EIRENEData

def plot_eirene_density():
    # 1. Load SOLPS and EIRENE
    print("Loading SOLPS and EIRENE data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    solps = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    eirene = EIRENEData(f"{data_dir}/fort.44")
    
    # 2. Get the neutral density (Atom 0 - Deuterium)
    density_main = eirene.species_density[0]
    
    # 3. Plot - Raw PolyCollection (Flat Shading)
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LogNorm
    
    fig, ax = plt.subplots(figsize=(10, 12))
    
    # Get all cell polygons (ny*nx, 4, 2)
    polys = solps.mesh.get_grid_polygons()
    
    # Flatten density and clip to a floor for LogNorm stability
    density_flat = np.maximum(density_main.flatten(), 1e10)
    
    # Use logarithmic scale
    norm = LogNorm(vmin=max(1e14, density_main.max()*1e-5), vmax=density_main.max())
    
    # Create PolyCollection
    coll = PolyCollection(polys, array=density_flat, cmap='viridis', edgecolors='none', norm=norm)
    ax.add_collection(coll)
    
    # Formatting
    cbar = fig.colorbar(coll, ax=ax)
    cbar.set_label('Neutral Density [m$^{-3}$]')
    
    ax.set_aspect('equal')
    ax.set_xlabel('R [m]')
    ax.set_ylabel('Z [m]')
    ax.set_title('Raw SOLPS Grid: Neutral Deuterium Density')
    
    # Set limits
    r_coords = polys[:, :, 0]
    z_coords = polys[:, :, 1]
    ax.set_xlim(np.min(r_coords) - 0.05, np.max(r_coords) + 0.05)
    ax.set_ylim(np.min(z_coords) - 0.05, np.max(z_coords) + 0.05)
    
    # Add separatrix
    ax.plot(solps.separatrix_r, solps.separatrix_z, 'w--', lw=1, alpha=0.5, label='Separatrix')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_eirene_density()
