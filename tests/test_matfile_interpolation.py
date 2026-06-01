import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add the parent directory to the path so we can import solps_tools.solps as solps and tools
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from solps_tools.solps import SOLPS, sample2d
from solps_tools.tools import get_interpolator_from_mat

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mesh_file = os.path.join(script_dir, 'data', 'example', 'b2fgmtry')
    state_file = os.path.join(script_dir, 'data', 'example', 'b2fstate')
    scratch_dir = os.path.join(script_dir, 'scratch')
    os.makedirs(scratch_dir, exist_ok=True)
    
    mat_path = os.path.join(scratch_dir, 'test_solps.mat')

    print("Loading SOLPS class...")
    sim = SOLPS(mesh_file, state_file)
    
    print(f"Exporting SOLPS to .mat file ({mat_path})...")
    sim.export_solps_to_mat(mat_path)
    
    print("Creating interpolator directly from .mat file...")
    # 'Te' is saved as 'Te' in the .mat file by export_solps_to_mat
    interpolator_mat = get_interpolator_from_mat(mat_path, 'Te')
    
    print("Sampling .mat file interpolator...")
    r_1d = np.linspace(1.4, 2.0, 500)
    z_1d = np.linspace(-1.5, -0.7, 500)
    R_sampled, Z_sampled = np.meshgrid(r_1d, z_1d)
    sampled_te_mat = sample2d(interpolator_mat, R_sampled, Z_sampled)

    print("Sampling original SOLPS interpolator...")
    interpolator_orig = sim.get_interpolator('Te', kind='linear')
    sampled_te_orig = sample2d(interpolator_orig, R_sampled, Z_sampled)
    
    print("Plotting side-by-side comparison...")
    fig, axes = plt.subplots(1, 2, figsize=(8, 5), sharey=True, sharex=True, layout='constrained')
    
    # Determine common color limits
    vmin = min(np.nanmin(sampled_te_orig), np.nanmin(sampled_te_mat))
    vmax = max(np.nanmax(sampled_te_orig), np.nanmax(sampled_te_mat))

    # Original SOLPS Plot
    ax1 = axes[0]
    pcm1 = ax1.pcolormesh(R_sampled, Z_sampled, sampled_te_orig, shading='auto', cmap='inferno', vmin=vmin, vmax=vmax)
    ax1.set_title("Original Class Interpolation\n(SOLPS.get_interpolator)", fontsize=10)
    ax1.set_xlabel("R (m)", fontsize=10)
    ax1.set_ylabel("Z (m)", fontsize=10)
    ax1.set_aspect(1)
    ax1.set_xlim(1.4, 2.0)
    ax1.set_ylim(-1.5, -0.7)
    ax1.tick_params(labelsize=8)

    # Matfile Plot
    ax2 = axes[1]
    pcm2 = ax2.pcolormesh(R_sampled, Z_sampled, sampled_te_mat, shading='auto', cmap='inferno', vmin=vmin, vmax=vmax)
    ax2.set_title("Matfile-derived Interpolation", fontsize=10)
    ax2.set_xlabel("R (m)", fontsize=10)
    ax2.set_aspect(1)
    ax2.tick_params(labelsize=8)

    # Single colorbar for the figure
    cbar = fig.colorbar(pcm1, ax=axes, shrink=0.6, label='Te (eV)')
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label('Te (eV)', size=10)

    # Check numerical difference
    diff = np.abs(sampled_te_mat - sampled_te_orig)
    max_diff = np.nanmax(diff)
    print(f"Maximum absolute difference between the two interpolations: {max_diff:.2e} eV")
    plt.show()

if __name__ == '__main__':
    main()
