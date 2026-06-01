import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))
from solps_tools.solps import SOLPS

def plot_interpolation_error():
    print("Loading SOLPS data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    
    # 1. Raw Data (Te)
    # This data represents the fluid state at the cell centers (rs, zs).
    te_raw = sim.get_data('Te')
    
    # 2. Cell Centers
    # The (R, Z) coordinates of the quadrangular cell centers
    r_centers = sim.mesh.x
    z_centers = sim.mesh.y
    
    # 3. Interpolated Data
    # Evaluate the linear interpolator at the exact cell centers
    print("Evaluating interpolator at cell centers...")
    te_interp = sim.get_interpolator('Te', kind='linear')
    
    # te_interp can take flattened arrays
    te_interpolated_flat = te_interp(r_centers.flatten(), z_centers.flatten())
    te_interpolated = te_interpolated_flat.reshape(r_centers.shape)
    
    # 4. Calculate Errors
    # Mask out guard cells or zero values for relative error
    valid = te_raw > 0
    
    abs_diff = np.zeros_like(te_raw)
    rel_error = np.zeros_like(te_raw)
    
    abs_diff[valid] = te_interpolated[valid] - te_raw[valid]
    rel_error[valid] = (abs_diff[valid] / te_raw[valid]) * 100.0  # Percentage
    
    print(f"Max Absolute Difference: {np.nanmax(np.abs(abs_diff)):.2f} eV")
    print(f"Max Relative Error: {np.nanmax(np.abs(rel_error)):.2f}%")
    
    # 5. Plotting
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True, layout='constrained')
    
    r_lim, z_lim = (1.3, 2.0), (-1.5, -0.7)
    
    # A) Raw Data
    sim.plot_spatial('Te', ax=axes[0], cmap='inferno', title='Raw $T_e$ (eV)')
    
    # B) Interpolated Data (passing custom array)
    sim.plot_spatial(te_interpolated, ax=axes[1], cmap='inferno', title='Interpolated $T_e$ at Centers')
    
    # C) Absolute Difference (using SymLogNorm manually via plot_spatial kwargs override? 
    # Actually plot_spatial assumes LogNorm if log_scale=True, Normalize if False.
    # We'll use log_scale=False for the difference plot since it can be negative, 
    # but we'll plot the relative error percentage instead for clarity.
    
    sim.plot_spatial(rel_error, ax=axes[2], cmap='coolwarm', log_scale=False, 
                     title='Relative Error (%)', vmin=-5, vmax=5)
    
    for ax in axes:
        ax.set_xlim(r_lim)
        ax.set_ylim(z_lim)
        
    plt.suptitle("Interpolation Fidelity: Raw Cell Centers vs. Linear Interpolator", fontsize=16)
    
    output_path = os.path.join(script_dir, 'scratch', 'interpolation_error.png')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.show()

if __name__ == "__main__":
    plot_interpolation_error()
