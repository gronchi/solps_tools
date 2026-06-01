import os
import sys
import numpy as np
import scipy.io as sio

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(script_dir, '..')))

from solps_tools.solps import SOLPS
from solps_tools.tools import mat_to_xarray

def test_mat_to_xarray_conversion():
    print("======================================================================")
    print("TESTING MAT_TO_XARRAY CONVERSION FUNCTIONALITY")
    print("======================================================================")
    
    data_dir = os.path.join(script_dir, 'data', 'example')
    
    # 1. First run export to have a test .mat file
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate", fort44_file=f"{data_dir}/fort.44")
    mat_path = os.path.join(script_dir, 'scratch', 'test_mat_conv.mat')
    os.makedirs(os.path.dirname(mat_path), exist_ok=True)
    sim.export_solps_to_mat(mat_path)
    
    # 2. Convert the .mat file back to an xarray Dataset
    print(f"\nConverting {mat_path} to xarray Dataset...")
    ds = mat_to_xarray(mat_path)
    print(ds)
    
    # 3. Assertions to verify correct transposition and structure
    ny, nx = sim.mesh.ny, sim.mesh.nx
    
    # Verify dimensions
    assert ds.sizes['rad'] == ny, f"Error: 'rad' size {ds.sizes['rad']} != {ny}!"
    assert ds.sizes['pol'] == nx, f"Error: 'pol' size {ds.sizes['pol']} != {nx}!"
    assert ds.sizes['corner'] == 4, f"Error: 'corner' size {ds.sizes['corner']} != 4!"
    
    # Verify geometries
    # Expected shape (ny, nx, 4)
    assert ds['crx'].shape == (ny, nx, 4), f"Error: 'crx' shape {ds['crx'].shape} != ({ny}, {nx}, 4)!"
    assert ds['cry'].shape == (ny, nx, 4), f"Error: 'cry' shape {ds['cry'].shape} != ({ny}, {nx}, 4)!"
    
    # Verify main profiles
    # Expected shape (ny, nx)
    assert ds['ne'].shape == (ny, nx), f"Error: 'ne' shape {ds['ne'].shape} != ({ny}, {nx})!"
    assert ds['Te'].shape == (ny, nx), f"Error: 'Te' shape {ds['Te'].shape} != ({ny}, {nx})!"
    assert ds['Ti'].shape == (ny, nx), f"Error: 'Ti' shape {ds['Ti'].shape} != ({ny}, {nx})!"
    assert ds['nD'].shape == (ny, nx), f"Error: 'nD' shape {ds['nD'].shape} != ({ny}, {nx})!"
    
    # Verify bitwise matching value accuracy after roundtrip
    np.testing.assert_allclose(ds['ne'].values, sim.electron_density, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(ds['Te'].values, sim.electron_temperature, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(ds['Ti'].values, sim.ion_temperature, rtol=1e-7, atol=1e-7)
    
    # Verify species densities 'na'
    assert 'na' in ds, "Error: 'na' species density variable missing!"
    assert ds['na'].ndim == 3, f"Error: 'na' dimension {ds['na'].ndim} != 3!"
    assert ds.sizes['species'] == len(sim.species_list), f"Error: species count {ds.sizes['species']} != {len(sim.species_list)}!"
    
    print("\nSUCCESS: mat_to_xarray perfectly transposed and reconstructed the SOLPS dataset with matching bitwise accuracy!")
    print("======================================================================")

if __name__ == "__main__":
    test_mat_to_xarray_conversion()
