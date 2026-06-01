import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add the parent directory to the path so we can import solps_tools.solps as solps and tools
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from solps_tools.solps import SOLPS, sample2d
from solps_tools.tools import get_interpolator_from_xarray
from solps_tools.plot import create_quadrangle_polycollection

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mesh_file = os.path.join(script_dir, 'data', 'example', 'b2fgmtry')
    state_file = os.path.join(script_dir, 'data', 'example', 'b2fstate')

    print("Loading SOLPS class...")
    fort44_file = os.path.join(script_dir, 'data', 'example', 'fort.44')
    sim = SOLPS(mesh_file, state_file, fort44_file=fort44_file)
    
    print("Exporting SOLPS to xarray...")
    ds = sim.export_to_xarray()
    print(ds)
    
    print("Creating interpolator directly from xarray dataset...")
    # 'Te' in the xarray dataset is exported as 'Te'
    interpolator_xa = get_interpolator_from_xarray(ds, 'Te')
    
    print("Sampling xarray interpolator...")
    r_1d = np.linspace(1.4, 2.0, 500)
    z_1d = np.linspace(-1.5, -0.7, 500)
    R_sampled, Z_sampled = np.meshgrid(r_1d, z_1d)
    sampled_te_xa = sample2d(interpolator_xa, R_sampled, Z_sampled)

    print("Sampling original SOLPS interpolator...")
    interpolator_orig = sim.get_interpolator('Te', kind='linear')
    sampled_te_orig = sample2d(interpolator_orig, R_sampled, Z_sampled)
    
    print("Plotting side-by-side comparison...")
    fig, axes = plt.subplots(1, 2, figsize=(8, 5), sharey=True, sharex=True, layout='constrained' )
    
    # Determine common color limits
    vmin = min(np.nanmin(sampled_te_orig), np.nanmin(sampled_te_xa))
    vmax = max(np.nanmax(sampled_te_orig), np.nanmax(sampled_te_xa))

    # Original SOLPS Plot
    ax1 = axes[0]
    pcm1 = ax1.pcolormesh(R_sampled, Z_sampled, sampled_te_orig, shading='auto', cmap='inferno', vmin=vmin, vmax=vmax)
    ax1.add_collection(create_quadrangle_polycollection(sim.mesh, facecolor="none", edgecolor="white", linewidth=0.2, alpha=0.3))
    ax1.set_title("Original Class Interpolation\n(SOLPS.get_interpolator)", fontsize=10)
    ax1.set_xlabel("R (m)", fontsize=10)
    ax1.set_ylabel("Z (m)", fontsize=10)
    ax1.set_aspect(1)
    ax1.set_xlim(1.4, 2.0)
    ax1.set_ylim(-1.5, -0.7)
    ax1.tick_params(labelsize=8)

    # Xarray Plot
    ax2 = axes[1]
    pcm2 = ax2.pcolormesh(R_sampled, Z_sampled, sampled_te_xa, shading='auto', cmap='inferno', vmin=vmin, vmax=vmax)
    ax2.add_collection(create_quadrangle_polycollection(sim.mesh, facecolor="none", edgecolor="white", linewidth=0.2, alpha=0.3))
    ax2.set_title("Xarray-derived Interpolation", fontsize=10)
    ax2.set_xlabel("R (m)", fontsize=10)
    ax2.set_aspect(1)
    ax2.tick_params(labelsize=8)

    # Single colorbar for the figure
    cbar = fig.colorbar(pcm1, ax=axes, shrink=0.6, label='Te (eV)')
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label('Te (eV)', size=10)

    # Check numerical difference
    diff = np.abs(sampled_te_xa - sampled_te_orig)
    max_diff = np.nanmax(diff)
    print(f"Maximum absolute difference between the two interpolations: {max_diff:.2e} eV")
    plt.show()

    print("\n--------------------------------------------------")
    print("Creating interpolator for neutral density (nD) directly from xarray dataset...")
    ds['nD'].values[ds['nD'].values < 1e6] = 1e11
    interpolator_nd_xa = get_interpolator_from_xarray(ds, 'nD')
    
    print("Sampling xarray interpolator for nD...")
    sampled_nd_xa = sample2d(interpolator_nd_xa, R_sampled, Z_sampled)

    print("Sampling original SOLPS interpolator for nD...")
    interpolator_nd_orig = sim.get_interpolator('nD', kind='linear')
    sampled_nd_orig = sample2d(interpolator_nd_orig, R_sampled, Z_sampled)
    
    print("Plotting side-by-side comparison for nD...")
    fig2, axes2 = plt.subplots(1, 3, figsize=(12, 5), sharey=True, sharex=True, layout='constrained' )
    
    # Determine common color limits and use LogNorm for log scale plotting
    from matplotlib.colors import LogNorm
    vmin_nd = max(1e10, min(np.nanmin(sampled_nd_orig), np.nanmin(sampled_nd_xa)))
    vmax_nd = max(1e12, max(np.nanmax(sampled_nd_orig), np.nanmax(sampled_nd_xa)))

    # Original SOLPS Plot
    ax1_nd = axes2[0]
    pcm1_nd = ax1_nd.pcolormesh(R_sampled, Z_sampled, sampled_nd_orig, shading='auto', cmap='viridis', norm=LogNorm(vmin=vmin_nd, vmax=vmax_nd))
    ax1_nd.add_collection(create_quadrangle_polycollection(sim.mesh, facecolor="none", edgecolor="black", linewidth=0.2))
    ax1_nd.set_title("Original Class Interpolation (nD)\n(SOLPS.get_interpolator)", fontsize=10)
    ax1_nd.set_xlabel("R (m)", fontsize=10)
    ax1_nd.set_ylabel("Z (m)", fontsize=10)
    ax1_nd.set_aspect(1)
    ax1_nd.set_xlim(1.4, 2.0)
    ax1_nd.set_ylim(-1.5, -0.7)
    ax1_nd.tick_params(labelsize=8)

    # Xarray Plot
    ax2_nd = axes2[1]
    pcm2_nd = ax2_nd.pcolormesh(R_sampled, Z_sampled, sampled_nd_xa, shading='auto', cmap='viridis', norm=LogNorm(vmin=vmin_nd, vmax=vmax_nd))
    ax2_nd.add_collection(create_quadrangle_polycollection(sim.mesh, facecolor="none", edgecolor="black", linewidth=0.2))
    ax2_nd.set_title("Xarray-derived Interpolation (nD)", fontsize=10)
    ax2_nd.set_xlabel("R (m)", fontsize=10)
    ax2_nd.set_aspect(1)
    ax2_nd.tick_params(labelsize=8)

    # Raw Quadrangular Grid Plot
    ax3_nd = axes2[2]
    # Colored by sim.species_density[0] which is the 2D physical neutral density
    poly_col = create_quadrangle_polycollection(
        sim.mesh, 
        sim.species_density[0], 
        edgecolor="black", 
        linewidth=0.2, 
        cmap='viridis', 
        norm=LogNorm(vmin=vmin_nd, vmax=vmax_nd)
    )
    ax3_nd.add_collection(poly_col)
    ax3_nd.set_title("Original Quadrangular Grid (nD)", fontsize=10)
    ax3_nd.set_xlabel("R (m)", fontsize=10)
    ax3_nd.set_aspect(1)
    ax3_nd.tick_params(labelsize=8)

    # Single colorbar for the figure
    cbar_nd = fig2.colorbar(pcm1_nd, ax=axes2, shrink=0.6, label='nD (m^-3)')
    cbar_nd.ax.tick_params(labelsize=8)
    cbar_nd.set_label('nD (m^-3)', size=10)

    # Check numerical difference
    diff_nd = np.abs(sampled_nd_xa - sampled_nd_orig)
    max_diff_nd = np.nanmax(diff_nd)
    print(f"Maximum absolute difference between the two nD interpolations: {max_diff_nd:.2e} m^-3")
    plt.show()

if __name__ == '__main__':
    main()
