import numpy as np
import matplotlib.tri as mtri
import xarray as xr
import re
import os
from scipy.constants import elementary_charge

from .b2.parse_b2_block_file import load_b2_data
from .eirene.fort44 import load_fort44_data
from .mesh_geometry import process_mesh

def export_solps_to_mat(mesh_file, state_file, output_file, fort44_file=None, neutral_species_indices=None):
    """
    Reads SOLPS data using load_b2_data and saves selected variables to a .mat file.

    The variables saved are: 'crx', 'cry', 'nD', 'ne', 'ni', 'Te', 'Ti'.
    'nD' (neutral density) is loaded from the EIRENE fort.44 file if provided, 
    otherwise derived from B2 'na' (species density).

    :param str mesh_file: Path to the b2fgmtry file.
    :param str state_file: Path to the b2fstate file.
    :param str output_file: Path to the output .mat file.
    :param str fort44_file: Optional path to the EIRENE fort.44 file.
    :param list neutral_species_indices: List of indices in 'na' corresponding to neutrals (if fort44 not provided).
                                         Default is [0]. All other species are considered ions.
    """
    try:
        import scipy.io
    except ImportError:
        raise ImportError("scipy is required to save .mat files. Please install it via 'pip install scipy'.")

    if neutral_species_indices is None:
        neutral_species_indices = [0]

    # Load geometry data
    geom_data = load_b2_data(mesh_file, ['crx', 'cry'])

    # Load state data
    # We request 'na' to calculate nD and ni, and specific names if they exist.
    state_vars = ['ne', 'te', 'ti', 'na', 'nD', 'ni']
    state_data = load_b2_data(state_file, state_vars)

    mat_data = {}

    # Transfer geometry
    if 'crx' in geom_data:
        mat_data['crx'] = geom_data['crx']
    if 'cry' in geom_data:
        mat_data['cry'] = geom_data['cry']

    # Conversion factor from Joules to eV (using standard 1.6022e-19 for exact diagnostic parity)
    eV_conv = 1.6022e-19

    # Transfer plasma parameters with renaming and convert Joules to eV
    if 'ne' in state_data:
        mat_data['ne'] = state_data['ne']
    if 'te' in state_data:
        mat_data['Te'] = state_data['te'] / eV_conv
    if 'ti' in state_data:
        mat_data['Ti'] = state_data['ti'] / eV_conv

    # Handle Densities (nD, ni)
    # 1. Load neutral density from EIRENE fort.44 if provided (this is the physical nD)
    if fort44_file:
        eirene_data = load_fort44_data(fort44_file)
        if eirene_data and 'dab2' in eirene_data:
            dab2 = eirene_data['dab2']
            labels = eirene_data.get('species_labels', [])
            
            # Find neutral deuterium ('D') index in EIRENE labels
            d_idx = -1
            for i, label in enumerate(labels):
                if label.upper() == 'D':
                    d_idx = i
                    break
            
            if d_idx != -1 and d_idx < (dab2.shape[0] if dab2.ndim == 3 else 1):
                mat_data['nD'] = dab2[d_idx] if dab2.ndim == 3 else dab2
            elif dab2.ndim == 2:
                mat_data['nD'] = dab2
            elif dab2.shape[0] > 0:
                mat_data['nD'] = dab2[0]

    # 2. Check if nD is already loaded / fallback to state file
    if 'nD' not in mat_data and 'nD' in state_data:
        mat_data['nD'] = state_data['nD']
    if 'ni' in state_data:
        mat_data['ni'] = state_data['ni']

    # 3. Derive from 'na' if missing
    if 'na' in state_data:
        na = state_data['na']
        # na shape is (ns, ny, nx)
        if na.ndim == 3:
            ns = na.shape[0]
            all_indices = set(range(ns))
            neu_indices = set(neutral_species_indices)
            ion_indices = all_indices - neu_indices

            # Calculate nD if not present
            if 'nD' not in mat_data:
                valid_neu = [i for i in neu_indices if i < ns]
                if valid_neu:
                    mat_data['nD'] = np.sum(na[valid_neu], axis=0)
            
            # Calculate ni if not present
            if 'ni' not in mat_data:
                valid_ion = [i for i in ion_indices if i < ns]
                if valid_ion:
                    mat_data['ni'] = np.sum(na[valid_ion], axis=0)

    scipy.io.savemat(output_file, mat_data)
    print(f"Saved SOLPS data to {output_file}")

def export_cherab_to_mat(filepath, output_file):
    """
    Exports data from a CHERAB SOLPSSimulation object to a .mat file.

    The variables saved are: 'crx', 'cry', 'ne', 'Te', 'Ti', 'nD', 'ni', and 'na'.
    'nD' is the sum of all neutral species densities.
    'ni' is the sum of all ion species densities.
    'na' contains all species densities.
    'species' contains a list of species names (e.g. 'D 0', 'D 1').

    :param str filepath: Path to the CHERAB SOLPS output directory.
    :param str output_file: Path to the output .mat file.
    """
    try:
        import scipy.io
    except ImportError:
        raise ImportError("scipy is required to save .mat files. Please install it via 'pip install scipy'.")

    from cherab.solps import load_solps_from_raw_output
    sim = load_solps_from_raw_output(mesh_file_path= os.path.join(filepath, 'b2fgmtry'),
                                    b2_state_file_path=os.path.join(filepath, 'b2fstate'), 
                                    b2_plasma_file_path=os.path.join(filepath, 'b2fplasmf'),
                                    eirene_fort44_file_path=os.path.join(filepath, 'fort.44'))
    mat_data = {}

    # Geometry
    # sim.mesh.r and sim.mesh.z are (4, ny, nx)
    if hasattr(sim.mesh, 'r'):
        mat_data['crx'] = sim.mesh.r
    if hasattr(sim.mesh, 'z'):
        mat_data['cry'] = sim.mesh.z

    # Plasma parameters
    if sim.electron_density is not None:
        mat_data['ne'] = sim.electron_density
    if sim.electron_temperature is not None:
        mat_data['Te'] = sim.electron_temperature
    if sim.ion_temperature is not None:
        mat_data['Ti'] = sim.ion_temperature

    # Species
    if sim.species_density is not None:
        mat_data['na'] = sim.species_density
        
        # Calculate nD (neutrals) and ni (ions)
        # sim.species_list contains (name, charge) tuples
        neutrals_mask = np.array([s[1] == 0 for s in sim.species_list])
        ions_mask = np.array([s[1] != 0 for s in sim.species_list])
        
        if np.any(neutrals_mask):
            mat_data['nD'] = np.sum(sim.species_density[neutrals_mask], axis=0)
        elif sim.electron_density is not None:
            mat_data['nD'] = np.zeros_like(sim.electron_density)

        if np.any(ions_mask):
            mat_data['ni'] = np.sum(sim.species_density[ions_mask], axis=0)
        elif sim.electron_density is not None:
            mat_data['ni'] = np.zeros_like(sim.electron_density)

        # Export species names for reference
        species_names = [f"{s[0]} {s[1]}" for s in sim.species_list]
        mat_data['species'] = np.array(species_names, dtype=object)

    scipy.io.savemat(output_file, mat_data)
    print(f"Saved CHERAB simulation data to {output_file}")

def load_solps_data(mesh_file, state_file, fort44_file=None, neutral_species_indices=None, debug=False):
    """
    Loads SOLPS data and returns it as an xarray Dataset.
    """

    # Load geometry
    geom_data = load_b2_data(mesh_file, ['crx', 'cry', 'vol'], debug=debug)
    
    # Load state
    state_vars = ['ne', 'te', 'ti', 'na', 'zn', 'am', 'zamax']
    state_data = load_b2_data(state_file, state_vars, debug=debug)

    if 'crx' not in geom_data or 'cry' not in geom_data:
        raise ValueError(f"Could not load 'crx' or 'cry' from mesh file: {mesh_file}")
    if 'ne' not in state_data:
        raise ValueError(f"Could not load 'ne' from state file: {state_file}")

    # Prepare DataArrays
    crx = geom_data['crx'].transpose(1, 2, 0) # (ny, nx, 4)
    cry = geom_data['cry'].transpose(1, 2, 0) # (ny, nx, 4)
    vol = geom_data.get('vol')
    
    x_center = np.mean(crx, axis=-1)
    y_center = np.mean(cry, axis=-1)

    ne = state_data['ne']

    te = state_data.get('te', np.zeros_like(ne)) / elementary_charge
    ti = state_data.get('ti', np.zeros_like(ne)) / elementary_charge

    na = state_data.get('na')
    
    # Auto-detect neutrals if not provided
    if neutral_species_indices is None and 'zamax' in state_data:
        zamax = state_data['zamax']
        neutral_species_indices = np.where(zamax == 0)[0].tolist()
    elif neutral_species_indices is None:
        neutral_species_indices = [0] # Default fallback

    # Initialize nD and Ta
    # We look for neutral Deuterium specifically
    nD = np.zeros_like(ne)
    if na is not None and 'zn' in state_data:
        # Find index for D 0: zn=1, am=2 (approx), zamax=0
        zn = state_data['zn']
        am = state_data['am']
        zamax = state_data['zamax']
        d0_indices = np.where((zn == 1) & (zamax == 0))[0]
        if len(d0_indices) > 0:
            nD = na[d0_indices[0]]
    elif na is not None:
        # Fallback to first species if zn/am not found
        nD = na[0]
    
    Ta = np.zeros_like(ne)

    # Load EIRENE data if provided
    if fort44_file:
        eirene_data = load_fort44_data(fort44_file, debug=debug)
        if eirene_data:
            if 'dab2' in eirene_data:
                dab2 = eirene_data['dab2']
                labels = eirene_data.get('species_labels', [])
                
                # Find 'D' in labels
                d_idx = -1
                for i, label in enumerate(labels):
                    if label.upper() == 'D':
                        d_idx = i
                        break
                
                if d_idx != -1 and d_idx < (dab2.shape[0] if dab2.ndim == 3 else 1):
                    nD = dab2[d_idx] if dab2.ndim == 3 else dab2
                elif dab2.ndim == 2:
                    nD = dab2
                elif dab2.shape[0] > 0:
                    nD = dab2[0] # Fallback to first EIRENE atom species
            
            if 'tab2' in eirene_data:
                tab2 = eirene_data['tab2']
                if tab2.shape[-2:] == ne.shape:
                    # Use the same species index for temperature if possible
                    # (Usually all neutrals share a temperature or it's summed)
                    Ta = (tab2[d_idx] if (tab2.ndim == 3 and d_idx != -1) else 
                          (np.sum(tab2, axis=0) if tab2.ndim == 3 else tab2)) / elementary_charge


    data_vars = {
        'ne': (('rad', 'pol'), ne),
        'Te': (('rad', 'pol'), te),
        'Ti': (('rad', 'pol'), ti),
        'nD': (('rad', 'pol'), nD),
        'Ta': (('rad', 'pol'), Ta),
        'crx': (('rad', 'pol', 'corner'), crx),
        'cry': (('rad', 'pol', 'corner'), cry),
    }

    
    if vol is not None:
        data_vars['vol'] = (('rad', 'pol'), vol)
    
    if na is not None:
        data_vars['na'] = (('species', 'rad', 'pol'), na)

    ds = xr.Dataset(
        data_vars,
        coords={
            'x': (('rad', 'pol'), x_center),
            'y': (('rad', 'pol'), y_center),
            'rad': np.arange(ne.shape[0]),
            'pol': np.arange(ne.shape[1]),
        }
    )

    return ds

def load_solps_mat(filename):
    import scipy.io as sio
    data = sio.loadmat(filename)
    
    crx = data['crx']
    cry = data['cry']
    
    # Check if they need transpose
    if crx.shape[0] == 4:
        crx = crx.transpose(1, 2, 0)
        cry = cry.transpose(1, 2, 0)
        
    x_center = np.mean(crx, axis=-1)
    y_center = np.mean(cry, axis=-1)
    
    solps_data = xr.Dataset({
        'ne': (('rad', 'pol'), data['ne']),
        'Te': (('rad', 'pol'), data['Te']),
        'Ti': (('rad', 'pol'), data['Ti']),
        'nD': (('rad', 'pol'), data['nD']),
        'crx': (('rad', 'pol', 'corner'), crx),
        'cry': (('rad', 'pol', 'corner'), cry),
    }, coords={
        'x': (('rad', 'pol'), x_center),
        'y': (('rad', 'pol'), y_center),
        'rad': np.arange(data['ne'].shape[0]),
        'pol': np.arange(data['ne'].shape[1]),
    })
    
    return solps_data

def get_interpolator_from_xarray(ds, var_name):
    """
    Creates a TriangularMeshInterpolator from an xarray Dataset.
    """
    from .solps import TriangularMeshInterpolator
    # Robustly handle both reordered and original corner orders
    crx_val = ds['crx'].values
    cry_val = ds['cry'].values
    
    try:
        # Try assuming standard reordered corner order [0, 1, 3, 2] (closed-loop)
        crx_un = crx_val[:, :, [0, 1, 3, 2]].transpose(2, 0, 1)
        cry_un = cry_val[:, :, [0, 1, 3, 2]].transpose(2, 0, 1)
        vertex_coords, triangles, t2g_map, _, _ = process_mesh(crx_un, cry_un)
        
        # Validate triangulation via matplotlib
        from matplotlib.tri import Triangulation
        tri = Triangulation(vertex_coords[:, 0], vertex_coords[:, 1], triangles)
        tri.get_trifinder()
        
        crx = crx_un
        cry = cry_un
    except Exception:
        # Fall back to original transpose without un-reordering
        crx = crx_val.transpose(2, 0, 1)
        cry = cry_val.transpose(2, 0, 1)
        vertex_coords, triangles, t2g_map, _, _ = process_mesh(crx, cry)
        
    data = ds[var_name].values
    return TriangularMeshInterpolator(vertex_coords, triangles, t2g_map, data, kind='linear')

def get_interpolator_from_mat(mat_filepath, var_name):
    """
    Creates a TriangularMeshInterpolator from a .mat file.
    """
    import scipy.io
    from .solps import TriangularMeshInterpolator
    
    mat_data = scipy.io.loadmat(mat_filepath)
    
    # Handle possible shape differences depending on exporter
    crx_val = mat_data['crx']
    cry_val = mat_data['cry']
    
    # Standardize shape to (ny, nx, 4)
    if crx_val.ndim == 3:
        if crx_val.shape[0] == 4:
            crx_val = crx_val.transpose(1, 2, 0)
            cry_val = cry_val.transpose(1, 2, 0)
            
    try:
        # Try assuming standard reordered corner order [0, 1, 3, 2] (closed-loop)
        crx_un = crx_val[:, :, [0, 1, 3, 2]].transpose(2, 0, 1)
        cry_un = cry_val[:, :, [0, 1, 3, 2]].transpose(2, 0, 1)
        vertex_coords, triangles, t2g_map, _, _ = process_mesh(crx_un, cry_un)
        
        # Validate triangulation via matplotlib
        from matplotlib.tri import Triangulation
        tri = Triangulation(vertex_coords[:, 0], vertex_coords[:, 1], triangles)
        tri.get_trifinder()
        
        crx = crx_un
        cry = cry_un
    except Exception:
        # Fall back to original transpose without un-reordering
        crx = crx_val.transpose(2, 0, 1)
        cry = cry_val.transpose(2, 0, 1)
        vertex_coords, triangles, t2g_map, _, _ = process_mesh(crx, cry)
        
    # Robust key lookup (handling 'te' vs 'Te' etc.)
    actual_key = var_name
    if var_name not in mat_data:
        for k in mat_data.keys():
            if k.lower() == var_name.lower():
                actual_key = k
                break
    data = mat_data[actual_key]
    return TriangularMeshInterpolator(vertex_coords, triangles, t2g_map, data, kind='linear')

def mat_to_xarray(mat_filepath):
    """
    Loads an exported SOLPS .mat file and converts it into a standard xarray Dataset.
    Matches the structure of SOLPS.export_to_xarray().
    """
    import scipy.io as sio
    import xarray as xr
    import numpy as np

    mat_data = sio.loadmat(mat_filepath)

    # 1. Geometry (crx, cry)
    # The saved shape is (nx, ny, 4). Transpose to (ny, nx, 4) i.e. (rad, pol, corner)
    # Reorder corners to [0, 1, 3, 2] to form a proper closed quadrilateral loop
    crx = mat_data['crx'].transpose(1, 0, 2)[:, :, [0, 1, 3, 2]]
    cry = mat_data['cry'].transpose(1, 0, 2)[:, :, [0, 1, 3, 2]]
    ny, nx, _ = crx.shape

    # 2. Main profiles
    # Find matching keys (case-insensitive fallback)
    def get_var(possible_names):
        for name in possible_names:
            if name in mat_data:
                # Transpose from (nx, ny) -> (ny, nx) i.e. (rad, pol)
                return mat_data[name].T
        return None

    ne = get_var(['ne', 'electron_density'])
    Te = get_var(['Te', 'te', 'electron_temperature'])
    Ti = get_var(['Ti', 'ti', 'ion_temperature'])
    nD = get_var(['nD', 'nd', 'neutral_density'])

    # 3. Identify and collect individual species densities
    species_list = []
    species_densities = []
    for key in sorted(mat_data.keys()):
        if key.startswith('__'):
            continue
        # Skip core variables
        if key in ('crx', 'cry', 'ne', 'Te', 'te', 'Ti', 'ti', 'nD', 'nd', 'species', 'ni', 'na'):
            continue
        val = mat_data[key]
        if isinstance(val, np.ndarray) and val.shape == (nx, ny):
            species_list.append(key)
            species_densities.append(val.T)

    data_vars = {}

    if ne is not None:
        data_vars['ne'] = (('rad', 'pol'), ne)
    if Te is not None:
        data_vars['Te'] = (('rad', 'pol'), Te)
    if Ti is not None:
        data_vars['Ti'] = (('rad', 'pol'), Ti)
    if nD is not None:
        data_vars['nD'] = (('rad', 'pol'), nD)

    if species_list:
        data_vars['na'] = (('species', 'rad', 'pol'), np.array(species_densities))

    coords = {
        'rad': np.arange(ny),
        'pol': np.arange(nx),
        'corner': np.arange(4),
        'x': (('rad', 'pol'), crx.mean(axis=-1)),
        'y': (('rad', 'pol'), cry.mean(axis=-1)),
        'crx': (('rad', 'pol', 'corner'), crx),
        'cry': (('rad', 'pol', 'corner'), cry),
    }
    if species_list:
        coords['species'] = species_list

    ds = xr.Dataset(data_vars, coords=coords)
    ds.attrs['description'] = "SOLPS Simulation Data loaded from MATLAB .mat file"
    return ds


def sample2d(interpolator, r, z):
    """
    Sample the interpolator at the given coordinates.
    
    Parameters
    ----------
    interpolator : TriangularMeshInterpolator
        The interpolator to use.
    r : array_like
        The radial coordinates.
    z : array_like
        The poloidal coordinates.
    
    Returns
    -------
    np.ndarray
        The interpolated values.
    """
    r_arr, z_arr = np.asanyarray(r), np.asanyarray(z)
    orig_shape = r_arr.shape
    r_flat, z_flat = r_arr.flatten(), z_arr.flatten()
    results = interpolator.evaluate(r_flat, z_flat)
    if orig_shape == ():
        return results.item() if hasattr(results, 'item') else results
    else:
        return results.reshape(orig_shape)


if __name__ == '__main__':
    from .solps import TriangularMeshInterpolator, sample2d

    # Point to the actual example files in the tests directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mesh_file = os.path.join(script_dir, 'tests', 'data', 'example', 'b2fgmtry')
    state_file = os.path.join(script_dir, 'tests', 'data', 'example', 'b2fstate')

    # Load data using the parser
    geom_data = load_b2_data(mesh_file, ['crx', 'cry'])
    r_vertices = geom_data['crx']
    z_vertices = geom_data['cry']

    from scipy.constants import elementary_charge
    state_data = load_b2_data(state_file, ['te'])
    te_data = state_data['te'] / elementary_charge

    # 2. Process the mesh data to get a triangular representation
    vertex_coords, triangles, t2g_map = process_mesh(r_vertices, z_vertices)

    # 3. Create the triangular mesh interpolator
    interpolator = TriangularMeshInterpolator(vertex_coords, triangles, t2g_map, te_data, kind='linear')

    # 4. Sample the function on a grid
    r_1d = np.linspace(1.4, 2.0, 1000)
    z_1d = np.linspace(-1.5, -0.7, 1000)
    R_sampled, Z_sampled = np.meshgrid(r_1d, z_1d)

    sampled_temperature = sample2d(interpolator, R_sampled, Z_sampled)

    print("--- Sampling complete ---")
    print("Shape of sampled_temperature:", sampled_temperature.shape)

    # 5. Plot the result
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(8, 10))
        plt.pcolormesh(R_sampled, Z_sampled, sampled_temperature, shading='auto')
        plt.colorbar(label='Temperature (eV)')
        
        # Plot the mesh on top
        plt.triplot(vertex_coords[:,0], vertex_coords[:,1], triangles, 'k-', lw=0.2)
        
        plt.xlabel('R (m)')
        plt.ylabel('Z (m)')
        plt.title('Interpolated Temperature on Triangular Mesh')
        plt.axis('equal')
        plt.xlim(1.4, 2.0)
        plt.ylim(-1.5, -0.7)
        plt.show()

    except ImportError:
        print("\nMatplotlib not installed. Cannot plot the result.")
        print("You can install it with: pip install matplotlib")
    except Exception as e:
        print(f"\nAn error occurred during plotting: {e}")

    # Done
