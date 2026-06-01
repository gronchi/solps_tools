import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from solps_tools.b2.parse_b2_block_file import load_b2_data
from solps_tools.eirene.fort44 import load_fort44_data
from solps_tools.mesh_geometry import process_mesh
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))
from matplotlib.collections import LineCollection
from solps_tools.solps import SOLPS

def plot_grid():
    print("Loading SOLPS data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    
    # Reload corner data for plotting edges
    import solps_tools.tools as tools
    geom_data = load_b2_data(f"{data_dir}/b2fgmtry", ['crx', 'cry'])
    crx = geom_data['crx'] # (4, ny, nx)
    cry = geom_data['cry']
    
    fig, ax = plt.subplots(figsize=(10, 12))
    
    # 1. Plot all cell boundaries
    lines = []
    # Loop through all cells
    for i in range(crx.shape[1]):
        for j in range(crx.shape[2]):
            # 4 corners: (0-1), (1-2), (2-3), (3-0)
            for c1, c2 in [(0,1), (1,2), (2,3), (3,0)]:
                lines.append([(crx[c1, i, j], cry[c1, i, j]), (crx[c2, i, j], cry[c2, i, j])])
    
    lc = LineCollection(lines, colors='grey', linewidths=0.5, alpha=0.3)
    ax.add_collection(lc)
    
    # 2. Highlight Separatrix
    ax.plot(sim.separatrix_r, sim.separatrix_z, 'r-', lw=2, label='Separatrix')
    
    # 3. Mark X-points
    x_coords = sim.x_point_coords
    if len(x_coords) > 0:
        ax.plot([c[0] for c in x_coords], [c[1] for c in x_coords], 'ko', markersize=8, label='X-Points')
        
    ax.set_aspect('equal')
    ax.set_xlabel('R [m]')
    ax.set_ylabel('Z [m]')
    ax.set_title('SOLPS Computational Grid Topology')
    ax.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_grid()
