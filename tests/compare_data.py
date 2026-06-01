import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from solps_tools.b2.parse_b2_block_file import load_b2_data
from solps_tools.eirene.fort44 import load_fort44_data
from solps_tools.mesh_geometry import process_mesh
import numpy as np
import scipy.io as sio
import solps_tools.tools as tools

def get_diff(a, b, name):
    rel_diff = np.abs(a - b) / (np.abs(b) + 1e-10)
    max_diff = np.max(rel_diff)
    mean_diff = np.mean(rel_diff)
    print(f"{name} relative difference: Max={max_diff:.2e}, Mean={mean_diff:.2e}")
    return max_diff

def compare_results(mat_file, b2_mesh, b2_state, fort44):
    print(f"Comparing {mat_file} with direct SOLPS files...")
    
    # Load MAT
    mat_data = sio.loadmat(mat_file)
    ne_mat = mat_data['ne']
    te_mat = mat_data['te']
    nd_mat = mat_data['nD']
    
    # Load Direct
    ds = tools.load_solps_data(b2_mesh, b2_state, fort44_file=fort44)
    ne_direct = ds.ne.values
    te_direct = ds.Te.values
    
    # Align MAT ne/te
    ne_mat_stripped = ne_mat[1:-1, 1:-1].T
    te_mat_stripped = te_mat[1:-1, 1:-1].T
    
    print(f"\n--- Checking Consistency ---")
    get_diff(ne_mat_stripped, ne_direct, "ne")
    get_diff(te_mat_stripped, te_direct, "Te")
    
    # Load EIRENE components
    eirene = load_fort44_data(fort44)
    da = eirene['dab2'] # atoms
    dm = eirene['dmb2'] # molecules
    
    # MAT nD aligned
    nd_mat_aligned = nd_mat.T
    
    # Try spatial shifts for D atoms

    print(f"\n--- Testing Spatial Shifts (D atoms) ---")
    d_atoms = da[0]
    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            shifted = np.roll(d_atoms, shift=(dy, dx), axis=(0, 1))
            print(f"Shift (dy={dy}, dx={dx}):")
            get_diff(nd_mat_aligned, shifted, f"Shift {dy},{dx}")


if __name__ == "__main__":
    compare_results('SPARC_V2y_10MW_run_03_0.mat', 
                    'example/b2fgmtry', 
                    'example/b2fstate', 
                    'example/fort.44')
