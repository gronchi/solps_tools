import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import sys
import os

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))
from solps_tools.solps import SOLPS

def plot_d0_d1_comparison():
    print("Loading data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate", fort44_file=f"{data_dir}/fort.44")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True, layout='constrained')
    
    # D0 Plot (EIRENE Neutral Deuterium)
    print("Plotting D 0...")
    sim.plot_spatial('nd', ax=ax1, vmin=1e20, vmax=1e22, title='Neutral Deuterium (D 0)')
    
    # D1 Plot (SOLPS Ionized Deuterium)
    print("Plotting D 1+...")
    sim.plot_spatial('D_1+', ax=ax2, vmin=1e20, vmax=1e22, title='Ionized Deuterium (D 1+)')
    
    # Formatting
    r_lim, z_lim = (1.3, 2.0), (-1.5, -1)
    for ax in [ax1, ax2]:
        ax.set_xlim(r_lim)
        ax.set_ylim(z_lim)
        
    plt.show()

if __name__ == "__main__":
    plot_d0_d1_comparison()
