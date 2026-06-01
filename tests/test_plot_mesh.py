import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(script_dir, '..')))

from solps_tools.solps import SOLPS
from solps_tools.plot import plot_quadrangle_mesh, plot_triangle_mesh

def test_plot_mesh():
    print("Loading SOLPS data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    
    # 1. Test plot_quadrangle_mesh
    print("Testing plot_quadrangle_mesh...")
    fig, ax = plt.subplots(figsize=(8, 10))
    # Pass Te to color the quadrangles
    ax = plot_quadrangle_mesh(sim.mesh, sim.electron_temperature, ax=ax)
    ax.set_title("SOLPS Quadrangle Mesh ($T_e$)")
    
    # 2. Test plot_triangle_mesh
    print("Testing plot_triangle_mesh...")
    fig, ax2 = plt.subplots(figsize=(8, 10))
    # Pass Te to color the triangles
    ax2 = plot_triangle_mesh(sim.mesh, sim.electron_temperature, ax=ax2)
    ax2.set_title("SOLPS Triangle Mesh ($T_e$)")
    
    print("SUCCESS: All Chebra plotting functions evaluated successfully!")

if __name__ == "__main__":
    # Use non-interactive backend for testing
    plt.switch_backend('Agg')
    test_plot_mesh()
