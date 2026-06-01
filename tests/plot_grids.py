import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from solps_tools.solps import SOLPS
from solps_tools.plot import create_quadrangle_polycollection, plot_quadrangle_mesh

def main():
    # Resolve paths to the example data directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mesh_file = os.path.join(script_dir, 'tests', 'data', 'example', 'b2fgmtry')
    state_file = os.path.join(script_dir, 'tests', 'data', 'example', 'b2fstate')
    fort44_file = os.path.join(script_dir, 'tests', 'data', 'example', 'fort.44')
    fort33_file = os.path.join(script_dir, 'tests', 'data', 'example', 'fort.33')
    fort34_file = os.path.join(script_dir, 'tests', 'data', 'example', 'fort.34')

    print("Loading SOLPS simulation with integrated EIRENE mesh loading...")
    # Optional parameters fort33_file and fort34_file are passed directly to SOLPS constructor!
    sim = SOLPS(mesh_file, state_file, fort44_file=fort44_file, fort33_file=fort33_file, fort34_file=fort34_file)

    print("Creating overlayed mesh grid plot...")
    fig, ax = plt.subplots(figsize=(9, 11), layout='constrained')

    # 1. Plot EIRENE Grid (Triangular Mesh in Lavender)
    # Using the automatically reconstructed sim.eirene.triangles directly from the constructor!
    lavender_color = '#BDB5D5'
    tri_col = PolyCollection(
        sim.eirene.triangles,
        facecolor='none',
        edgecolor=lavender_color,
        linewidth=0.15,
        alpha=0.65
    )
    ax.add_collection(tri_col)

    # 2. Plot B2.5 Grid (Quadrangular Mesh in Blue on top)
    # Slate blue: '#1F77B4'
    blue_color = '#1F77B4'
    quad_col = create_quadrangle_polycollection(
        sim.mesh,
        facecolor='none',
        edgecolor=blue_color,
        linewidth=0.35,
        alpha=0.85
    )
    ax.add_collection(quad_col)

    # 3. Plot EIRENE's unique boundary edges (Limiter in Black)
    print("Plotting EIRENE outer boundary surface (limiter)...")
    limiter_lc = LineCollection(
        sim.limiter,
        colors='black',
        linewidths=1.8,
        label='EIRENE Limiter / Wall'
    )
    ax.add_collection(limiter_lc)

    # 4. Aesthetics and Formatting
    ax.set_aspect(1)
    
    # Set coordinates dynamically from the larger EIRENE mesh limits
    min_r = np.min(sim.eirene.vertices[:, 0])
    max_r = np.max(sim.eirene.vertices[:, 0])
    min_z = np.min(sim.eirene.vertices[:, 1])
    max_z = np.max(sim.eirene.vertices[:, 1])
    
    ax.set_xlim(min_r - 0.05, max_r + 0.05)
    ax.set_ylim(min_z - 0.05, max_z + 0.05)

    ax.set_xlabel("R [m]", fontsize=11)
    ax.set_ylabel("Z [m]", fontsize=11)
    ax.set_title("SOLPS Grid Topology Overlay\nB2.5 (Blue) + EIRENE (Lavender) with Limiter (Black)", fontsize=13, fontweight='bold', pad=15)
    
    # Custom legend entries
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color=lavender_color, lw=1.5, label='EIRENE (Triangular Mesh - Lavender)'),
        Line2D([0], [0], color=blue_color, lw=1.5, label='B2.5 Grid (Quadrangular Mesh - Blue)'),
        Line2D([0], [0], color='black', lw=2.0, label='EIRENE Limiter / Wall (Black)')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle=':', alpha=0.3)

    # Save the output plot as a premium high-resolution image
    output_image = os.path.join(script_dir, 'solps_mesh_grids_comparison.png')
    print(f"Saving plot to {output_image}...")
    plt.savefig(output_image, dpi=300)
    print("Plot successfully saved!")
    
    plt.show()

if __name__ == '__main__':
    main()
