import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

# Robust path handling to find core modules and data
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))

from solps_tools.solps import SOLPS
from solps_tools.eirene.eirene import EIRENEData

def plot_triangular_neutrals():
    # 1. Load SOLPS and EIRENE
    print("Loading EIRENE triangular mesh and tallies...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    solps = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    eirene = EIRENEData(f"{data_dir}/fort.44")
    # 2. Load the REAL EIRENE Mesh and Tallies
    eirene.load_fort33(f"{data_dir}/fort.33")
    eirene.load_fort34(f"{data_dir}/fort.34")
    eirene.reconstruct_mesh()
    eirene.load_unstructured_tallies(f"{data_dir}/fort.46")
    
    # 3. Get the neutral density (Atom 0 - Deuterium)
    # Scale by 1e6 to convert from cm^-3 (EIRENE) to m^-3 (SOLPS standard)
    density = eirene.unstructured_density[0] * 1e6
    
    # 4. Plot
    fig, ax = plt.subplots(figsize=(10, 12))
    
    # Use LogNorm for better visualization of plumes vs main chamber
    from matplotlib.colors import LogNorm
    norm = LogNorm(vmin=max(1e14, density.max()*1e-5), vmax=density.max())
    
    # Create PolyCollection for ALL 8027 triangles
    coll = PolyCollection(eirene.triangles, array=density, cmap='viridis', edgecolors='none', norm=norm)
    ax.add_collection(coll)
    
    # Add colorbar
    cbar = plt.colorbar(coll, ax=ax)
    cbar.set_label('Neutral Density [m$^{-3}$]')
    
    # Plot wall for reference (if available)
    r_wall, z_wall = eirene.vessel_coordinates
    if r_wall is not None:
        ax.plot(r_wall, z_wall, 'k-', lw=1.5, alpha=0.8, label='Vessel Wall')
    
    # Set limits based on the actual mesh geometry
    r_coords = eirene.triangles[:, :, 0]
    z_coords = eirene.triangles[:, :, 1]
    ax.set_xlim(np.min(r_coords) - 0.1, np.max(r_coords) + 0.1)
    ax.set_ylim(np.min(z_coords) - 0.1, np.max(z_coords) + 0.1)
    
    ax.set_aspect('equal')
    ax.set_xlabel('R [m]')
    ax.set_ylabel('Z [m]')
    ax.set_title('EIRENE Full-Vessel Neutral Density ($m^{-3}$)')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_triangular_neutrals()
