import numpy as np
from .fort44 import load_fort44_data

class EIRENEData:
    """
    A descriptive wrapper for EIRENE neutral simulation data (fort.44, fort.46).
    Translates cryptic EIRENE abbreviations into readable physics attributes.

    Field Mapping Reference:
    -----------------------
    Internal Name | Python Attribute            | Description
    --------------|-----------------------------|----------------------------
    da / dab2     | species_density             | Neutral atom density [m^-3]
    ta            | species_temperature         | Neutral atom temperature [eV]
    ppa           | poloidal_particle_flux      | Poloidal particle flux [m^-2 s^-1]
    rpa           | radial_particle_flux        | Radial particle flux [m^-2 s^-1]
    eeir          | electron_energy_source      | Electron energy source term [W/m^3]
    eiir          | ion_energy_source            | Ion energy source term [W/m^3]
    eradt         | total_radiation             | Total radiation [W/m^3]
    emist         | total_emission              | Total emission (e.g., H-alpha) [W/m^3]
    pdena         | unstructured_density        | Atomic density on triangles (fort.46)
    pdenm         | unstructured_molecular_density | Molecular density on triangles (fort.46)
    """
    def __init__(self, fort44_file, fort33_file=None, fort34_file=None, verbose=False):
        self.verbose = verbose
        if self.verbose:
            print(f"Loading EIRENE data: {fort44_file}...")
        self.filepath = fort44_file
        
        # Load raw data using tools
        self._raw_data = load_fort44_data(fort44_file)
        if self._raw_data is None:
            raise FileNotFoundError(f"Could not load EIRENE file: {fort44_file}")
            
        self.nx = self._raw_data['nx']
        self.ny = self._raw_data['ny']
        self.species_labels = self._raw_data['species_labels']
        
        # Map abbreviations to descriptive names
        self._map_data_fields()

        self.limiter = None

        # Load and reconstruct mesh if fort.33 and fort.34 are provided
        if fort33_file is not None and fort34_file is not None:
            self.load_fort33(fort33_file)
            self.load_fort34(fort34_file)
            self.reconstruct_mesh()
        
    def _map_data_fields(self):
        """Maps raw abbreviations to descriptive attributes."""
        # Species-specific 3D data (Species, Rad, Pol)
        self.density_atom = self._get_3d_field(['da', 'dab2'])
        self.density_molecule = self._get_3d_field(['dm', 'dmb2'])
        self.density_ion = self._get_3d_field(['di', 'dib2'])
        
        # Legacy/Total density alias (default to atoms if present)
        self.species_density = self.density_atom if self.density_atom is not None else self.density_molecule
        
        self.species_temperature = self._get_3d_field(['ta', 'tab2', 'tm', 'tmb2', 'ti', 'tib2'])
        
        # Fluxes
        self.poloidal_particle_flux = self._get_3d_field(['ppa', 'ppam', 'ppai'])
        self.radial_particle_flux = self._get_3d_field(['rpa', 'rpam', 'rpai'])
        
        # Energy and Radiation
        self.electron_energy_source = self._get_2d_field(['eeir', 'eeirb2'])
        self.ion_energy_source = self._get_2d_field(['eiir', 'eiirb2'])
        self.total_radiation = self._get_2d_field(['eradt', 'eneutrad', 'emolrad', 'eionrad'])
        self.total_emission = self._get_2d_field(['emist', 'eirdiag']) # e.g. H-alpha or diagnostic signals
        
        # Note: 'eradt' and 'emist' are often summed over species in raw blocks
        # but stored as 2D (Rad, Pol) in fort.44 for total fields.

    def _get_3d_field(self, abbr):
        """Helper to retrieve and reshape 3D fields (Species, Ny, Nx). Supports aliases."""
        if isinstance(abbr, str):
            abbr = [abbr]
            
        data = None
        for a in abbr:
            if a in self._raw_data:
                data = self._raw_data[a]
                break
                
        if data is not None:
            ns = len(self.species_labels)
            # If already reshaped by tools
            if data.ndim == 3:
                return data
            if data.ndim == 2:
                # Expand to (1, ny, nx) if it matches dimensions
                if data.shape == (self.ny, self.nx):
                    return data[np.newaxis, :, :]
                return data
            
            # Try to reshape if it's 1D
            try:
                # Some blocks might have different number of species than atoms
                ns_actual = data.size // (self.ny * self.nx)
                return data.reshape((ns_actual, self.ny, self.nx))
            except ValueError:
                return data
        return None

    def _get_2d_field(self, abbr):
        """Helper to retrieve and reshape 2D fields (Ny, Nx). Supports aliases."""
        if isinstance(abbr, str):
            abbr = [abbr]
            
        data = None
        for a in abbr:
            if a in self._raw_data:
                data = self._raw_data[a]
                break
                
        if data is not None:
            expected_size = self.ny * self.nx
            try:
                return data.reshape((self.ny, self.nx))
            except ValueError:
                # If the field has multi-species data, sum it to return a 2D total
                if data.size > 0 and data.size % expected_size == 0:
                    ns = data.size // expected_size
                    reshaped = data.reshape((ns, self.ny, self.nx))
                    return np.sum(reshaped, axis=0)
                    
                # If it cannot be mapped to the 2D grid, return None
                print(f"Warning: Field mapped by {abbr} has incompatible size {data.size} (expected multiple of {expected_size}).")
                return None
        return None

    @property
    def vessel_coordinates(self):
        """
        Extracts the vessel/limiter coordinates if present in the file.
        Returns (R, Z) arrays of the wall segments.
        """
        # In fort.44, wall geometry is sometimes stored in 'wlrad' and 'wlz' 
        # or similar blocks depending on the version.
        r_wall = self._raw_data.get('wlrad')
        z_wall = self._raw_data.get('wlz')
        
        if r_wall is not None and z_wall is not None:
            return r_wall, z_wall
        return None, None

    def __repr__(self):
        return f"<EIRENE Simulation: {self.nx}x{self.ny} grid, {len(self.species_labels)} species>"

    def load_unstructured_tallies(self, fort46_file):
        """
        Loads tally data from the unstructured EIRENE file (fort.46).
        Format is similar to fort.44 but on the triangular mesh.
        """
        if self.verbose:
            print(f"Loading EIRENE unstructured tallies: {fort46_file}")
        with open(fort46_file, 'r') as f:
            lines = f.readlines()
            
        # First line contains the number of triangles (and other metadata)
        self.ntriang = int(lines[0].split()[0])
        if self.verbose:
            print(f"Detected {self.ntriang} triangles in EIRENE mesh.")
        
        tallies = {}
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith('*eirene data field'):
                parts = line.split()
                # Format: *eirene data field <name> with size <size>
                var_name = parts[3]
                var_size = int(parts[-1])
                
                # Read the data values
                data = []
                i += 1
                while len(data) < var_size and i < len(lines):
                    data.extend([float(x) for x in lines[i].split()])
                    i += 1
                
                tallies[var_name] = np.array(data)
                continue
            i += 1
            
        self._unstructured_data = tallies
        return tallies

    def load_fort33(self, fort33_file):
        """
        Loads vertex coordinates from fort.33 in ST format.
        """
        if self.verbose:
            print(f"Loading EIRENE vertices: {fort33_file}")
        with open(fort33_file, 'r') as f:
            lines = f.readlines()
            
        napex = int(lines[0].strip())
        if self.verbose:
            print(f"Detected {napex} vertices.")
        
        # In ST format, R values come first, then Z values.
        # They are spread across multiple lines.
        all_vals = []
        for line in lines[1:]:
            all_vals.extend([float(x) for x in line.split()])
            
        if self.verbose and (len(all_vals) < 2 * napex):
            print(f"Warning: Expected {2*napex} values, found {len(all_vals)}")
            
        r_vals = np.array(all_vals[:napex]) * 0.01 # Convert cm to m
        z_vals = np.array(all_vals[napex:2*napex]) * 0.01
        
        self.vertices = np.column_stack((r_vals, z_vals))
        return self.vertices

    def load_fort34(self, fort34_file):
        """
        Loads triangle connectivity from fort.34.
        """
        if self.verbose:
            print(f"Loading EIRENE connectivity: {fort34_file}")
        with open(fort34_file, 'r') as f:
            lines = f.readlines()
            
        self.ntriang = int(lines[0].strip())
        if self.verbose:
            print(f"Detected {self.ntriang} triangles.")
        
        # Format: index v1 v2 v3
        indices = []
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= 4:
                # EIRENE indices are 1-based, convert to 0-based
                indices.append([int(parts[1])-1, int(parts[2])-1, int(parts[3])-1])
            
        self.triangle_indices = np.array(indices)
        return self.triangle_indices

    def reconstruct_mesh(self):
        """
        Combines vertices (fort.33) and connectivity (fort.34) into a plot-ready triangles array.
        Returns: (ntriang, 3, 2) array of (R, Z) coordinates.
        """
        if not hasattr(self, 'vertices') or not hasattr(self, 'triangle_indices'):
            print("Error: Load fort.33 and fort.34 before reconstructing mesh.")
            return None
            
        # vertices is (napex, 2)
        # triangle_indices is (ntriang, 3)
        
        # Pull coordinates for each vertex of each triangle
        self.triangles = self.vertices[self.triangle_indices]

        # Try to locate input.dat in the same directory as the fort.44 file
        import os
        folder = os.path.dirname(os.path.abspath(self.filepath))
        input_dat_path = os.path.join(folder, 'input.dat')
        
        if os.path.isfile(input_dat_path):
            if self.verbose:
                print(f"Found input.dat at {input_dat_path}, parsing Block 3b for limiter...")
            try:
                with open(input_dat_path, 'r') as file:
                    lines = file.readlines()
                
                i = 0
                nlines = len(lines)
                while i < nlines and not lines[i].lower().startswith("*** 3b"):
                    i += 1
                i += 1
                
                data = [[],[],[],[]]
                while i+3 < nlines and not lines[i].startswith("***"):
                    if lines[i].startswith("*"):
                        line3_parts = lines[i+2].split()
                        iliin = int(line3_parts[0]) if len(line3_parts) > 0 else 1
                        
                        if iliin != 0:
                            data[0].append(float(lines[i+3][0:12])/100.0) # x1 (cm to m)
                            data[1].append(float(lines[i+3][12:24])/100.0) # y1 (cm to m)
                            data[2].append(float(lines[i+3][36:48])/100.0) # x2 (cm to m)
                            data[3].append(float(lines[i+3][48:60])/100.0) # y2 (cm to m)
                        i += 4
                    else:
                        i += 1
                        
                n_segs = len(data[0])
                if n_segs > 0:
                    limiter_segs = np.zeros((n_segs, 2, 2))
                    for j in range(n_segs):
                        limiter_segs[j, 0, 0] = data[0][j]
                        limiter_segs[j, 0, 1] = data[1][j]
                        limiter_segs[j, 1, 0] = data[2][j]
                        limiter_segs[j, 1, 1] = data[3][j]
                    self.limiter = limiter_segs
                    if self.verbose:
                        print(f"Loaded {n_segs} active vessel limiter segments from input.dat (transparent segments excluded).")
                    return self.triangles
            except Exception as e:
                print(f"Warning: Failed to parse input.dat: {e}. Falling back to mesh boundary.")

        # Fallback: Extract unique boundary edges (representing the vessel limiter wall)
        from collections import Counter
        edges = []
        for t in self.triangle_indices:
            edges.append(tuple(sorted((t[0], t[1]))))
            edges.append(tuple(sorted((t[1], t[2]))))
            edges.append(tuple(sorted((t[2], t[0]))))
            
        edge_counts = Counter(edges)
        boundary_edges = [edge for edge, count in edge_counts.items() if count == 1]
        
        # Convert boundary edges to segments of shape (N, 2, 2) using direct numpy indexing
        self.limiter = self.vertices[np.array(boundary_edges)]
        
        return self.triangles

    @property
    def unstructured_density(self):
        """ Returns the primary neutral atom density from the unstructured mesh. """
        if not hasattr(self, '_unstructured_data'):
            return None
        data = self._unstructured_data.get('pdena')
        if data is not None:
            # Dynamically determine species count for this specific block
            ns = len(data) // self.ntriang
            return data.reshape((ns, self.ntriang))
        return None

    @property
    def unstructured_molecular_density(self):
        """ Returns the primary neutral molecule density from the unstructured mesh. """
        if not hasattr(self, '_unstructured_data'):
            return None
        data = self._unstructured_data.get('pdenm')
        if data is not None:
            ns = len(data) // self.ntriang
            return data.reshape((ns, self.ntriang))
        return None

if __name__ == "__main__":
    # Standalone Test
    import os
    test_44 = 'example/fort.44'
    test_46 = 'example/fort.46'
    
    if os.path.exists(test_44):
        eirene = EIRENEData(test_44)
        print(eirene)
        
        if os.path.exists(test_46):
            eirene.load_unstructured_tallies(test_46)
            udens = eirene.unstructured_density
            if udens is not None:
                print(f"Unstructured Density shape: {udens.shape}")
                print(f"Max density on triangles: {udens.max():.2e}")
