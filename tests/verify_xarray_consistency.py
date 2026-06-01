import xarray as xr
import numpy as np
import sys
import os

# Add the parent directory to the path so we can import solps_tools.solps as solps and tools
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from solps_tools.solps import SOLPS
import solps_tools.tools as tools

script_dir = os.path.dirname(os.path.abspath(__file__))
mesh_file = os.path.join(script_dir, 'data', 'example', 'b2fgmtry')
state_file = os.path.join(script_dir, 'data', 'example', 'b2fstate')

print("Loading via tools.load_solps_data...")
ds_tools = tools.load_solps_data(mesh_file, state_file)

print("Loading via SOLPS class and export_to_xarray...")
solps_sim = SOLPS(mesh_file, state_file)
ds_class = solps_sim.export_to_xarray()

# Check common variables
common_vars = ['ne', 'Te', 'Ti', 'nD', 'crx', 'cry', 'vol', 'na']

print("\nVerifying consistency:")
for var in common_vars:
    if var in ds_tools and var in ds_class:
        # Compare values
        diff = np.abs(ds_tools[var].values - ds_class[var].values)
        max_diff = np.max(diff)
        print(f"Variable '{var}': Max Difference = {max_diff}")
    else:
        print(f"Variable '{var}': Missing in one of the datasets")

# Check coordinates
print("\nVerifying coordinates:")
for coord in ['x', 'y', 'rad', 'pol']:
    diff = np.abs(ds_tools[coord].values - ds_class[coord].values)
    print(f"Coordinate '{coord}': Max Difference = {np.max(diff)}")
