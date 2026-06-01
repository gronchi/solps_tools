import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import os
import sys
import matplotlib.pyplot as plt

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))
from solps_tools.solps import SOLPS

def plot_eirene_radiation():
    """
    Demonstrates how to plot native EIRENE variables (like radiation) 
    using the new tight integration in the SOLPS class.
    """
    print("Loading SOLPS and EIRENE data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    
    # Passing fort44_file automatically loads EIRENE data and exposes its variables
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate", fort44_file=f"{data_dir}/fort.44")
    
    # Create a 1x2 plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True, layout='constrained')
    
    # 1. Total Radiation
    print("Plotting Total Radiation...")
    # 'total_radiation' maps to the 'eradt' block in fort.44 (or fallbacks like eneutrad)
    # Radiation is usually an energy *sink* (negative values). 
    # To plot it on a log scale, we must take the absolute value.
    import numpy as np
    try:
        rad_data = sim.get_data('total_radiation')
        if rad_data is not None:
            rad_data_abs = np.abs(rad_data)
            sim.plot_spatial(rad_data_abs, ax=axes[0], cmap='hot', title='Total Radiation (W/m$^3$)')
        else:
            axes[0].set_title('Total Radiation (Data Missing)')
    except ValueError as e:
        print(f"Skipping Total Radiation: {e}")
        axes[0].set_title('Total Radiation (Data Missing)')
    
    # 2. Total Emission (e.g. H-alpha)
    print("Plotting Total Emission...")
    # 'total_emission' maps to the 'emist' block in fort.44
    try:
        sim.plot_spatial('total_emission', ax=axes[1], cmap='plasma', title='Total Emission (W/m$^3$)')
    except ValueError as e:
        print(f"Skipping Total Emission: {e}")
        axes[1].set_title('Total Emission (Data Missing)')
    
    # Formatting
    r_lim, z_lim = (1.3, 2.0), (-1.5, -0.7)
    for ax in axes:
        ax.set_xlim(r_lim)
        ax.set_ylim(z_lim)
        
    plt.suptitle("Native EIRENE Radiation Fields", fontsize=20)
    
    # Save the output
    output_path = os.path.join(script_dir, 'scratch', 'eirene_radiation_example.png')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.show()

if __name__ == "__main__":
    plot_eirene_radiation()
