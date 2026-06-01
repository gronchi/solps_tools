import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# Add the parent directory to sys.path so we can import solps_tools.solps as solps and plot
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(script_dir))

from solps_tools.solps import SOLPS
from solps_tools.plot import create_quadrangle_polycollection

def main():
    # Resolve paths to the example data directory inside tests
    mesh_file = os.path.join(script_dir, 'data', 'example', 'b2fgmtry')
    state_file = os.path.join(script_dir, 'data', 'example', 'b2fstate')
    fort44_file = os.path.join(script_dir, 'data', 'example', 'fort.44')

    print("Loading SOLPS simulation...")
    sim = SOLPS(mesh_file, state_file, fort44_file=fort44_file)

    print("Exporting SOLPS to xarray dataset...")
    ds = sim.export_to_xarray()

    # Calculate and print NaNs before filling
    nan_count_before = np.isnan(ds['nD'].values).sum()
    print(f"Number of NaNs in ds['nD'] before filling: {nan_count_before}")

    print("Replacing NaN values in ds['nD'] with 1e15 m^-3...")
    # Direct, guaranteed in-place replacement on the xarray DataArray
    ds['nD'].values[np.isnan(ds['nD'].values)] = 1e15

    # Check and assert that there are no NaNs left in the xarray variable
    nan_count = np.isnan(ds['nD'].values).sum()
    print(f"Number of NaNs left in ds['nD'] after filling: {nan_count}")
    assert nan_count == 0, f"Assertion failed: there are still {nan_count} NaNs in ds['nD']!"

    # Calculate and replace values equal to 0 with 1e8
    zero_count_before = (ds['nD'].values == 0).sum()
    print(f"Number of 0s in ds['nD'] before replacing: {zero_count_before}")
    
    print("Replacing all nD equals to 0 by 1e8 m^-3...")
    ds['nD'].values[ds['nD'].values == 0] = 1e8
    
    zero_count_after = (ds['nD'].values == 0).sum()
    print(f"Number of 0s left in ds['nD'] after replacing: {zero_count_after}")

    print("Creating quadrangular mesh plot...")
    fig, ax = plt.subplots(figsize=(8, 7), layout='constrained')

    # Set up LogNorm starting at 1e10 up to the maximum density value
    vmin_nd = 1e10
    vmax_nd = max(1e12, np.max(ds['nD'].values))

    # Generate the quadrangular PolyCollection colored by the modified xarray nD values
    poly_col = create_quadrangle_polycollection(
        sim.mesh,
        ds['nD'].values,
        edgecolor='black',
        linewidth=0.15,
        cmap='viridis',
        norm=LogNorm(vmin=vmin_nd, vmax=vmax_nd)
    )

    ax.add_collection(poly_col)
    ax.set_aspect(1)
    
    # Set coordinates limits to match the mesh boundaries
    ax.set_xlim(sim.mesh.mesh_extent["minr"], sim.mesh.mesh_extent["maxr"])
    ax.set_ylim(sim.mesh.mesh_extent["minz"], sim.mesh.mesh_extent["maxz"])
    
    ax.set_xlabel("R [m]", fontsize=10)
    ax.set_ylabel("Z [m]", fontsize=10)
    ax.set_title("SOLPS Quadrangular Mesh - Neutral Density (nD)\n(NaN filled with 1e15 m^-3)", fontsize=11, fontweight='bold')

    # Configure a single elegant colorbar
    cbar = fig.colorbar(poly_col, ax=ax, shrink=0.7, label='nD (m^-3)')
    cbar.ax.tick_params(labelsize=9)
    cbar.set_label('nD (m^-3)', size=10)

    # Save the output plot as a high-resolution PNG image
    output_image = os.path.join(script_dir, 'solps_xarray_nd_quadrangles.png')
    print(f"Saving plot to {output_image}...")
    plt.savefig(output_image, dpi=300)
    print("Plot successfully saved!")
    
    plt.show()

if __name__ == '__main__':
    main()
