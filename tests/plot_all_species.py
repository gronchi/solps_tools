import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import sys
import os

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))
from solps_tools.solps import SOLPS

def plot_all_species():
    print("Loading SOLPS and EIRENE data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate", fort44_file=f"{data_dir}/fort.44")
    
    ns = len(sim.species_list)
    
    # Plotting grid
    ncols = 4
    nrows = (ns + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 5 * nrows), sharex=True, sharey=True, layout="constrained")
    axes = axes.flatten()
    
    for i, label in enumerate(sim.species_list):
        ax = axes[i]
        
        # Calculate dynamic vmin/vmax for this species
        data = sim.get_data(label)
        vmax = data.max() if data.max() > 0 else 1e11
        vmin = max(1e10, vmax * 1e-6)
        if vmin >= vmax: vmin = vmax / 10
        
        # Plot using unified API
        sim.plot_spatial(label, ax=ax, vmin=vmin, vmax=vmax, title=f"{i}: {label}")
        
    # Hide empty axes
    for j in range(ns, len(axes)):
        axes[j].axis('off')
        
    plt.show()

if __name__ == "__main__":
    plot_all_species()
