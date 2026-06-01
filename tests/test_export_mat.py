import os
import sys
import numpy as np
import scipy.io as sio

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(script_dir, '..')))

from solps_tools.solps import SOLPS

def test_export_to_mat():
    print("======================================================================")
    print("TESTING MATLAB (.MAT) EXPORT FUNCTIONALITY")
    print("======================================================================")
    
    # 1. Load SOLPS simulation data with EIRENE
    data_dir = os.path.join(script_dir, 'data', 'example')
    print(f"Loading simulation data with EIRENE from {data_dir}...")
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate", fort44_file=f"{data_dir}/fort.44")
    assert sim.density_neutral is not None, "Error: EIRENE neutral density was not loaded!"
    
    # 2. Define the output file path in the scratch directory
    output_path = os.path.join(script_dir, 'scratch', 'solps_export.mat')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 3. Export the data to a .mat file
    print(f"Exporting to: {output_path}...")
    sim.export_solps_to_mat(output_path)
    
    # 4. Verify the export by reloading the .mat file using scipy.io
    print("\nVerifying exported file integrity by reloading...")
    assert os.path.exists(output_path), "Error: Exported .mat file was not created!"
    
    mat_contents = sio.loadmat(output_path)
    
    # Check that key core variables exist in the reloaded mat file and have the correct transposed shapes
    expected_keys = ['crx', 'cry', 'ne', 'te', 'ti', 'nD']
    for key in expected_keys:
        assert key in mat_contents, f"Error: Key '{key}' missing from exported .mat file!"
        
    # Verify exact shape matches (pol x rad) -> (nx, ny) order
    nx, ny = sim.mesh.nx, sim.mesh.ny
    assert mat_contents['ne'].shape == (nx, ny), f"Error: 'ne' shape {mat_contents['ne'].shape} != ({nx}, {ny})!"
    assert mat_contents['te'].shape == (nx, ny), f"Error: 'te' shape {mat_contents['te'].shape} != ({nx}, {ny})!"
    assert mat_contents['ti'].shape == (nx, ny), f"Error: 'ti' shape {mat_contents['ti'].shape} != ({nx}, {ny})!"
    assert mat_contents['nD'].shape == (nx, ny), f"Error: 'nD' shape {mat_contents['nD'].shape} != ({nx}, {ny})!"
    assert mat_contents['crx'].shape == (nx, ny, 4), f"Error: 'crx' shape {mat_contents['crx'].shape} != ({nx}, {ny}, 4)!"
    assert mat_contents['cry'].shape == (nx, ny, 4), f"Error: 'cry' shape {mat_contents['cry'].shape} != ({nx}, {ny}, 4)!"
    
    # Assert that nD has no NaNs since EIRENE was loaded
    assert not np.isnan(mat_contents['nD']).any(), "Error: nD contains NaNs when EIRENE is loaded!"
        
    print("\nSUCCESS: All expected core variables are present and have the correct pol x rad transposed shapes!")
    
    # Print a summary of variables in the exported MATLAB file
    print("\n--- Exported Variable Summary ---")
    print(f"{'Variable Name':<20} | {'Shape':<15} | {'Description'}")
    print("-" * 60)
    for key, value in mat_contents.items():
        # Skip internal MATLAB header keys
        if key.startswith('__'):
            continue
        shape_str = str(value.shape)
        desc = "Grid coordinates" if key in ('crx', 'cry') else "Plasma profiles"
        if key in sim.species_list:
            desc = f"Species density: {key}"
        print(f"{key:<20} | {shape_str:<15} | {desc}")
        
    print("======================================================================")

if __name__ == "__main__":
    test_export_to_mat()
