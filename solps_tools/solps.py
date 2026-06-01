import numpy as np
from . import tools
from .b2.parse_b2_block_file import load_b2_data
from .mesh_geometry import process_mesh
import matplotlib.tri as mtri
from scipy.constants import elementary_charge


class TriangulationLocator:
    """
    Geometry-only spatial locator. Build once, reuse for all variables.

    Performs point-in-triangle search and computes barycentric weights.
    Since these depend only on geometry (not data), one locator can be
    shared across every variable evaluated on the same mesh.
    """
    def __init__(self, vertex_coords, triangles, triangle_to_grid_map):
        from matplotlib.tri import Triangulation
        self.vertex_coords = vertex_coords
        self.triangles = triangles
        self.t2g = triangle_to_grid_map
        self.triangulation = Triangulation(vertex_coords[:, 0], vertex_coords[:, 1], triangles)
        self.trifinder = self.triangulation.get_trifinder()

        # Precompute per-triangle affine inverse for barycentric coords
        v = vertex_coords[triangles]                   # (nT, 3, 2)
        x1, x2, x3 = v[:, 0, 0], v[:, 1, 0], v[:, 2, 0]
        y1, y2, y3 = v[:, 0, 1], v[:, 1, 1], v[:, 2, 1]
        det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        self._inv_det = np.divide(1.0, det, out=np.zeros_like(det), where=(det != 0))

        # Only the differences/anchors actually used in locate() — keep the namespace lean.
        self._x3 = x3
        self._y3 = y3
        self._y2_y3 = y2 - y3
        self._x3_x2 = x3 - x2
        self._y3_y1 = y3 - y1
        self._x1_x3 = x1 - x3

        # Explicit, caller-controlled cache. Avoids id()-reuse hazards after GC.
        self._cache_key = None
        self._cache_val = None

    def locate(self, r, z, cache_key=None):
        """
        Returns (ti, valid, l1, l2, l3) — barycentric weights per query point.

        If `cache_key` is provided and matches the previous call's key
        (compared with `==`), returns the cached result. Use any hashable
        sentinel (e.g. `object()`) to mark "same query points as last time".
        """
        if cache_key is not None and cache_key == self._cache_key:
            return self._cache_val

        r = np.asarray(r, float)
        z = np.asarray(z, float)
        r_flat = r.ravel()
        z_flat = z.ravel()

        ti = self.trifinder(r_flat, z_flat)
        valid = ti >= 0
        tv = ti[valid]
        rr, zz = r_flat[valid], z_flat[valid]
        l1 = (self._y2_y3[tv] * (rr - self._x3[tv]) + self._x3_x2[tv] * (zz - self._y3[tv])) * self._inv_det[tv]
        l2 = (self._y3_y1[tv] * (rr - self._x3[tv]) + self._x1_x3[tv] * (zz - self._y3[tv])) * self._inv_det[tv]
        l3 = 1.0 - l1 - l2

        result = (ti, valid, l1, l2, l3)
        if cache_key is not None:
            self._cache_key = cache_key
            self._cache_val = result
        return result


class TriangularMeshInterpolator:
    """
    Interpolates data from a SOLPS quad grid that has been decomposed into triangles.
    Uses a shared TriangulationLocator for the spatial search (geometry) and stores
    only the variable-specific values (data). Linear and nearest modes supported.
    """
    def __init__(self, vertex_coords=None, triangles=None, triangle_to_grid_map=None,
                 grid_data=None, kind='linear', fill_value=np.nan,
                 triangulation=None, locator=None):
        if kind not in ('linear', 'nearest'):
            raise ValueError("kind must be 'linear' or 'nearest'")

        self.kind = kind
        self.fill_value = fill_value

        if locator is not None:
            self.loc = locator
        else:
            if vertex_coords is None or triangles is None or triangle_to_grid_map is None:
                raise ValueError("Must provide either a locator or (vertex_coords, triangles, triangle_to_grid_map)")
            self.loc = TriangulationLocator(vertex_coords, triangles, triangle_to_grid_map)

        # Convenience aliases (read from the locator)
        self.vertex_coords = self.loc.vertex_coords
        self.triangles = self.loc.triangles
        self.triangle_to_grid_map = self.loc.t2g
        self.triangulation = self.loc.triangulation
        self.grid_data = grid_data

        iy, ix = self.loc.t2g[:, 0], self.loc.t2g[:, 1]
        self.tri_cell_values = grid_data[iy, ix]

        if kind == 'linear':
            # Vertex values = mean of incident cell values (matches the original scheme).
            nv = self.loc.vertex_coords.shape[0]
            verts = self.loc.triangles.ravel()
            weights = np.repeat(self.tri_cell_values, 3)
            sums = np.bincount(verts, weights=weights, minlength=nv)
            cnts = np.bincount(verts, minlength=nv).astype(float)
            
            vv = np.full(nv, np.nan)
            ok = cnts > 0
            vv[ok] = sums[ok] / cnts[ok]
            self.vertex_values = vv

    def evaluate(self, r, z, cache_key=None):
        shape = np.broadcast(r, z).shape
        n_out = int(np.prod(shape)) if shape else 1
        out = np.full(n_out, self.fill_value, float)
        ti, valid, l1, l2, l3 = self.loc.locate(r, z, cache_key=cache_key)
        tv = ti[valid]
        if self.kind == 'nearest':
            out[valid] = self.tri_cell_values[tv]
        else:
            v = self.loc.triangles[tv]               # (n, 3)
            vv = self.vertex_values[v]               # (n, 3)
            out[valid] = l1 * vv[:, 0] + l2 * vv[:, 1] + l3 * vv[:, 2]
        return out.reshape(shape) if shape else out.item()

    def __call__(self, r, z=None, cache_key=None):
        if z is None:
            pts = np.asanyarray(r)
            if pts.shape[-1] != 2:
                raise ValueError("If only one argument is provided, it must have shape (..., 2)")
            return self.evaluate(pts[..., 0], pts[..., 1], cache_key=cache_key)
        return self.evaluate(r, z, cache_key=cache_key)


class Mesh:
    """
    Handles SOLPS quadrilateral mesh data and provides coordinate transformations.

    Construct with either a path to a b2fgmtry file or an already-loaded geometry
    dict (use `Mesh.from_dict` for clarity).

    Geometric Assumptions:
    1. Grid Decomposition: Quadrilateral cells are split into two triangles for linear interpolation.
    2. Straight Edges: All cell edges are treated as linear segments between corners.
    3. Center Mapping: (R, Z) coordinates are derived from the arithmetic mean of 4 corners.
    4. Orthogonality: Basis vectors are computed locally based on cell corner differences.
    """
    def __init__(self, mesh_file_or_dict):
        if isinstance(mesh_file_or_dict, dict):
            geom_data = mesh_file_or_dict
        else:
            if self.verbose:
                print(f"Initializing Mesh from {mesh_file_or_dict}...")
            geom_data = load_b2_data(mesh_file_or_dict, [
                'crx', 'cry', 'vol', 'rs', 'zs',
                'leftix', 'rightix', 'topix', 'bottomix',
                'leftiy', 'rightiy', 'topiy', 'bottomiy',
                'bb', 'region'
            ])

        self._r = geom_data['crx']    # (4, ny, nx)
        self._z = geom_data['cry']    # (4, ny, nx)
        self._vol = geom_data['vol']
        self.bb = geom_data['bb']     # (4, ny, nx) or (3, ny, nx)
        self.region = geom_data.get('region')

        # B-field components (typical SOLPS convention)
        # bb[0] = B_pol (x), bb[1] = B_rad (y), bb[2] = B_tor (z), bb[3] = B_tot
        self.b_pol = np.abs(self.bb[0])
        self.b_tot = self.bb[3] if self.bb.shape[0] > 3 else np.sqrt(np.sum(self.bb[:3]**2, axis=0))
        self.b_pitch = self.b_pol / self.b_tot

        self.nx = self._r.shape[2]
        self.ny = self._r.shape[1]

        self.x = geom_data.get('rs', np.mean(self._r, axis=0))
        self.y = geom_data.get('zs', np.mean(self._z, axis=0))

        # Neighbours (ordering: left, bottom, right, top)
        self.neighbix = np.zeros((4, self.ny, self.nx), dtype=int)
        self.neighbiy = np.zeros((4, self.ny, self.nx), dtype=int)
        self.neighbix[0] = geom_data['leftix'].astype(int)
        self.neighbix[1] = geom_data['bottomix'].astype(int)
        self.neighbix[2] = geom_data['rightix'].astype(int)
        self.neighbix[3] = geom_data['topix'].astype(int)
        self.neighbiy[0] = geom_data['leftiy'].astype(int)
        self.neighbiy[1] = geom_data['bottomiy'].astype(int)
        self.neighbiy[2] = geom_data['rightiy'].astype(int)
        self.neighbiy[3] = geom_data['topiy'].astype(int)

        # Generate triangular mesh
        (self.vertex_coords, self.triangles, self.triangles_to_grid_map,
         self.quadrangles, self.quadrangle_to_grid_map) = process_mesh(self._r, self._z)
        self.locator = TriangulationLocator(self.vertex_coords, self.triangles, self.triangles_to_grid_map)
        self._triangulation = self.locator.triangulation

        # Setup basis vectors and areas
        self._initial_setup()

    @property
    def vertex_coordinates(self):
        return self.vertex_coords

    @property
    def triangle_to_grid_map(self):
        return self.triangles_to_grid_map

    @property
    def mesh_extent(self):
        return {
            "minr": np.min(self.vertex_coords[:, 0]),
            "maxr": np.max(self.vertex_coords[:, 0]),
            "minz": np.min(self.vertex_coords[:, 1]),
            "maxz": np.max(self.vertex_coords[:, 1])
        }

    @classmethod
    def from_dict(cls, geom_dict):
        return cls(geom_dict)

    def _initial_setup(self):
        r, z = self._r, self._z

        # Poloidal basis vector
        self.poloidal_basis_vector = np.zeros((2, self.ny, self.nx))
        vec_r = r[1] - r[0]
        vec_z = z[1] - z[0]
        vec_magn = np.sqrt(vec_r**2 + vec_z**2)
        self.poloidal_basis_vector[0] = np.divide(vec_r, vec_magn, out=np.zeros_like(vec_magn), where=(vec_magn > 0))
        self.poloidal_basis_vector[1] = np.divide(vec_z, vec_magn, out=np.zeros_like(vec_magn), where=(vec_magn > 0))

        # Radial area
        self.radial_area = np.pi * (r[1] + r[0]) * vec_magn

        # Radial basis vector
        self.radial_basis_vector = np.zeros((2, self.ny, self.nx))
        vec_r = r[2] - r[0]
        vec_z = z[2] - z[0]
        vec_magn = np.sqrt(vec_r**2 + vec_z**2)
        self.radial_basis_vector[0] = np.divide(vec_r, vec_magn, out=np.zeros_like(vec_magn), where=(vec_magn > 0))
        self.radial_basis_vector[1] = np.divide(vec_z, vec_magn, out=np.zeros_like(vec_magn), where=(vec_magn > 0))

        # Poloidal area
        self.poloidal_area = np.pi * (r[2] + r[0]) * vec_magn

        # Inverse determinant for coordinate conversion (guarded against zero)
        det = (self.poloidal_basis_vector[0] * self.radial_basis_vector[1] -
               self.poloidal_basis_vector[1] * self.radial_basis_vector[0])
        self.inv_det = np.divide(1.0, det, out=np.zeros_like(det), where=(det != 0))

    def to_cartesian(self, vec_pol):
        """ Converts (pol, rad) to (R, Z) """
        vec_cart = np.zeros((2, self.ny, self.nx))
        vec_cart[0] = self.poloidal_basis_vector[0] * vec_pol[0] + self.radial_basis_vector[0] * vec_pol[1]
        vec_cart[1] = self.poloidal_basis_vector[1] * vec_pol[0] + self.radial_basis_vector[1] * vec_pol[1]
        return vec_cart

    def to_poloidal(self, vec_cart):
        """ Converts (R, Z) to (pol, rad) """
        vec_pol = np.zeros((2, self.ny, self.nx))
        vec_pol[0] = self.inv_det * (self.radial_basis_vector[1] * vec_cart[0] - self.radial_basis_vector[0] * vec_cart[1])
        vec_pol[1] = self.inv_det * (self.poloidal_basis_vector[0] * vec_cart[1] - self.poloidal_basis_vector[1] * vec_cart[0])
        return vec_pol

    def get_grid_polygons(self):
        """
        Returns a (ny*nx, 4, 2) array representing the R-Z corners of every cell.
        Reordered to [0, 1, 3, 2] to form a proper closed loop for PolyCollection.
        """
        crx = self._r
        cry = self._z
        polys = np.stack([crx[[0, 1, 3, 2]], cry[[0, 1, 3, 2]]], axis=-1).transpose(1, 2, 0, 3).reshape(-1, 4, 2)
        return polys


class SOLPS:
    """
    Main SOLPS class to load and interpolate simulation data.

    Physical Assumptions:
    1. Axisymmetry: Toroidal symmetry is assumed (d/d_phi = 0).
    2. Local Velocities: Flux-to-velocity mapping uses a local approximation (V = Gamma/n).
    3. Zero Toroidal Rotation: V_phi is currently set to 0 (simplified transport).
    4. Magnetic Field: Assumes bb[:3] = (B_pol, B_rad, B_tor) with B_phi = -B_tor.
    """
    def __init__(self, b2_mesh, b2_state, fort44_file=None, fort33_file=None, fort34_file=None, verbose=False):
        self.verbose= verbose
        if self.verbose:
            print(f"Loading SOLPS data: {b2_state}...")
        self.mesh_file = b2_mesh

        # Single consolidated read of the b2fgmtry file.
        mesh_geom = load_b2_data(b2_mesh, [
            'crx', 'cry', 'vol', 'rs', 'zs',
            'leftix', 'rightix', 'topix', 'bottomix',
            'leftiy', 'rightiy', 'topiy', 'bottomiy',
            'bb', 'region'
        ])

        self.mesh = Mesh.from_dict(mesh_geom)
        ds = tools.load_solps_data(b2_mesh, b2_state, fort44_file=fort44_file)

        # Set public attributes
        self.electron_density = ds.ne.values
        self.electron_temperature = ds.Te.values
        self.ion_temperature = ds.Ti.values

        # Use bb directly from the consolidated mesh geometry
        self.b_field = self.mesh.bb[:3]

        # Convert B field to cylindrical
        b_cyl = np.zeros(self.b_field.shape)
        b_cyl[1] = -self.b_field[2]
        b_cyl[[0, 2]] = self.mesh.to_cartesian(self.b_field[:2])
        self.b_field_cylindrical = b_cyl

        # Load Species
        state_data = load_b2_data(b2_state, ['zn', 'am', 'zamax', 'na', 'ua', 'fna'])
        self.species_list = []
        for i in range(len(state_data['zn'])):
            z, a, c = int(state_data['zn'][i]), state_data['am'][i], int(state_data['zamax'][i])
            label = f"{'D' if z == 1 else 'Ne' if z == 10 else 'Z' + str(z)}_{c}+"
            self.species_list.append(label)

        self.species_density = ds.na.values
        self.species_masses = state_data['am']

        # Load Neutrals/Molecules from EIRENE if available
        self.density_neutral = None
        self.density_molecular = None
        if fort44_file:
            from .eirene.eirene import EIRENEData
            self.eirene = EIRENEData(fort44_file, fort33_file=fort33_file, fort34_file=fort34_file)
            self.density_neutral = self.eirene.density_atom
            self.density_molecular = self.eirene.density_molecule

            # Overwrite B2 dummy neutral placeholders in species_density with physical EIRENE neutral densities
            if self.density_neutral is not None:
                # Only populate the first element of species_density (index 0) with the first element of density_neutral (index 0)
                self.species_density[0] = self.density_neutral[0]
        else:
            # If EIRENE is not loaded, fill the B2 neutral dummy placeholder with NaNs
            self.species_density[0] = np.nan
            print(f"[Neutrals] EIRENE not loaded: Filled B2 dummy species '{self.species_list[0]}' density with NaNs")

        # Load Velocities
        ua = state_data['ua']         # (ns, ny, nx)
        fna = state_data['fna']       # (2*ns, ny, nx)
        self.fna_poloidal = fna[::2]
        self.fna_radial = fna[1::2]
        self.velocities_cylindrical = self._calculate_velocities(self.fna_poloidal, self.fna_radial, ua)

        # Load Heat Fluxes
        heat_data = load_b2_data(b2_state, ['fhe', 'fhi'])
        self.electron_heat_flux = heat_data.get('fhe')
        self.ion_heat_flux = heat_data.get('fhi')

        # Calculate Target Heat Fluxes (W/m^2)
        if self.electron_heat_flux is not None:
            # Inner Target (ix=0)
            area_inner = self.mesh.poloidal_area[:, 0]
            self.q_e_inner = np.abs(np.divide(self.electron_heat_flux[0, :, 0], area_inner,
                                              out=np.zeros_like(area_inner), where=area_inner > 0))
            self.q_i_inner = np.abs(np.divide(self.ion_heat_flux[0, :, 0], area_inner,
                                              out=np.zeros_like(area_inner), where=area_inner > 0))
            # Outer Target (ix=nx-1)
            area_outer = self.mesh.poloidal_area[:, -1]
            self.q_e_outer = np.abs(np.divide(self.electron_heat_flux[0, :, -1], area_outer,
                                              out=np.zeros_like(area_outer), where=area_outer > 0))
            self.q_i_outer = np.abs(np.divide(self.ion_heat_flux[0, :, -1], area_outer,
                                              out=np.zeros_like(area_outer), where=area_outer > 0))

        # Identify Special Indices
        self._identify_special_indices()

        # Interpolator setup: all interpolators share the mesh's locator,
        # so the spatial search is paid for once per unique query-point set.
        if self.verbose:
            print("Creating interpolators...")
        self._common_interp_kwargs = {'locator': self.mesh.locator}
        self._interpolators = {}

    @property
    def limiter(self):
        """ Returns the EIRENE physical limiter boundary segments if EIRENE mesh is loaded. """
        if hasattr(self, 'eirene') and self.eirene is not None:
            return self.eirene.limiter
        return None

    def _identify_special_indices(self):
        """
        Detects key indices: j_sep (radial), i_sep_inner/outer (poloidal), OMP (i_omp), and IMP (i_imp).
        """
        region = self.mesh.region
        crx = self.mesh._r
        cry = self.mesh._z

        if region is not None:
            reg_array = region[0] if region.ndim == 3 else region

            # 1. Detect j_sep (Radial Separatrix)
            mid_ix = self.mesh.nx // 2
            reg_line_radial = reg_array[:, mid_ix]
            core_val = reg_line_radial[0]
            sol_indices = np.where(reg_line_radial != core_val)[0]

            assert len(sol_indices) > 0, ("No SOL region detected! Radial separatrix j_sep detection failed "
                                          "(possibly double-null midpoint in private flux region).")
            self.j_sep = sol_indices[0]

            # 2. Detect i_sep_inner / i_sep_outer (Poloidal Boundaries)
            reg_line_poloidal = reg_array[self.j_sep, :]
            chamber_val = reg_line_poloidal[mid_ix]
            chamber_indices = np.where(reg_line_poloidal == chamber_val)[0]
            self.i_sep_inner = chamber_indices[0]
            self.i_sep_outer = chamber_indices[-1]
        else:
            self.j_sep = self.mesh.ny // 2
            self.i_sep_inner = self.mesh.nx // 4
            self.i_sep_outer = 3 * self.mesh.nx // 4

        # 3. Detect i_omp (Outer Mid-Plane) and i_imp (Inner Mid-Plane)
        r_sep = self.mesh.x[self.j_sep, self.i_sep_inner:self.i_sep_outer + 1]
        self.i_omp = np.argmax(r_sep) + self.i_sep_inner
        self.i_imp = np.argmin(r_sep) + self.i_sep_inner

        # 4. Range helpers
        self.j_core = slice(0, self.j_sep)
        self.j_sol = slice(self.j_sep, self.mesh.ny)

        # 5. Exact Separatrix Coordinates (nx + 1)
        self.separatrix_r = np.zeros(self.mesh.nx + 1)
        self.separatrix_z = np.zeros(self.mesh.nx + 1)
        self.separatrix_r[0] = crx[0, self.j_sep, 0]
        self.separatrix_z[0] = cry[0, self.j_sep, 0]
        self.separatrix_r[1:] = crx[1, self.j_sep, :]
        self.separatrix_z[1:] = cry[1, self.j_sep, :]

        # 6. Exact X-Point Coordinates
        self.x_point_inner = (crx[0, self.j_sep, self.i_sep_inner], cry[0, self.j_sep, self.i_sep_inner])
        self.x_point_outer = (crx[1, self.j_sep, self.i_sep_outer], cry[1, self.j_sep, self.i_sep_outer])
        self.x_point_coords = np.array([self.x_point_inner, self.x_point_outer])

        if self.verbose:
            print(f"Detected Topology -> j_sep: {self.j_sep}, i_sep: [{self.i_sep_inner}, {self.i_sep_outer}], "
              f"i_omp: {self.i_omp}, i_imp: {self.i_imp}")

    def _calculate_velocities(self, p_flux_in, r_flux_in, _ua):
        """
        Private helper to calculate cylindrical velocities from raw B2 fluxes.
        Fully vectorised across species — no Python-level loop.
        """
        m = self.mesh
        pa, ra = m.poloidal_area, m.radial_area
        p_flux = np.divide(p_flux_in, pa, out=np.zeros_like(p_flux_in), where=pa > 0)
        r_flux = np.divide(r_flux_in, ra, out=np.zeros_like(r_flux_in), where=ra > 0)
        n = self.species_density
        v_pol = np.divide(p_flux, n, out=np.zeros_like(p_flux), where=n > 0)
        v_rad = np.divide(r_flux, n, out=np.zeros_like(r_flux), where=n > 0)

        # Broadcast basis vectors across species axis
        ex_r, ex_z = m.poloidal_basis_vector   # each (ny, nx)
        ey_r, ey_z = m.radial_basis_vector
        vR = ex_r[None] * v_pol + ey_r[None] * v_rad
        vZ = ex_z[None] * v_pol + ey_z[None] * v_rad

        vel = np.zeros((n.shape[0], 3, n.shape[1], n.shape[2]))
        vel[:, 0] = vR
        vel[:, 2] = vZ                          # vel[:, 1] (phi) stays 0
        return vel

    # --- Physics Properties ---

    @property
    def total_pressure(self):
        """ Total static pressure: P = ne * Te + ni * Ti (in Pascals) """
        e = elementary_charge
        p_e = self.electron_density * self.electron_temperature * e

        p_i = np.zeros_like(p_e)
        for i, label in enumerate(self.species_list):
            if '+' in label:
                p_i += self.species_density[i] * self.ion_temperature * e
        return p_e + p_i

    @property
    def dynamic_pressure(self):
        """ Total dynamic pressure: 0.5 * m * n * V^2 (in Pascals) """
        m_p = 1.672e-27
        p_dyn = np.zeros_like(self.electron_density)
        for i, label in enumerate(self.species_list):
            if '+' in label:
                mass = self.species_masses[i] * m_p
                v_mag_sq = self.velocities_cylindrical[i, 0]**2 + self.velocities_cylindrical[i, 2]**2
                p_dyn += 0.5 * mass * self.species_density[i] * v_mag_sq
        return p_dyn

    @property
    def mach_parallel(self):
        """ Parallel Mach Number for the main ion species (assumed to be index 1, usually D+) """
        if len(self.species_list) < 2:
            return np.zeros_like(self.electron_density)

        m_i = 2 * 1.672e-27   # Assuming Deuterium
        e = elementary_charge
        cs = np.sqrt((self.electron_temperature + self.ion_temperature) * e / m_i)

        v_pol = np.abs(self.fna_poloidal[1] / self.species_density[1])
        m_pol = np.divide(v_pol, cs, out=np.zeros_like(cs), where=(cs > 0))

        pitch = self.mesh.b_pitch
        m_par = np.divide(m_pol, pitch, out=np.zeros_like(pitch), where=(pitch > 0))
        return m_par

    # --- Data Access & Interpolation ---

    def get_data(self, var_name):
        """ Resolves string variable names to 2D data arrays. """
        var_name = var_name.lower()
        if var_name in ['ne', 'electron_density']: return self.electron_density
        if var_name in ['te', 'electron_temperature']: return self.electron_temperature
        if var_name in ['ti', 'ion_temperature']: return self.ion_temperature
        if var_name in ['ptot', 'total_pressure']: return self.total_pressure
        if var_name in ['pdyn', 'dynamic_pressure']: return self.dynamic_pressure
        if var_name in ['m_par', 'mach_parallel']: return self.mach_parallel

        # EIRENE variables
        if hasattr(self, 'eirene') and self.eirene is not None:
            if var_name in ['nd', 'neutral_density', 'density_atom']:
                return self.eirene.density_atom[0] if self.eirene.density_atom.ndim == 3 else self.eirene.density_atom
            if var_name in ['nm', 'molecule_density', 'density_molecule']:
                return self.eirene.density_molecule[0] if self.eirene.density_molecule.ndim == 3 else self.eirene.density_molecule
            if var_name == 'total_radiation': return self.eirene.total_radiation
            if var_name == 'electron_energy_source': return self.eirene.electron_energy_source
            if var_name == 'ion_energy_source': return self.eirene.ion_energy_source
            if var_name == 'total_emission': return self.eirene.total_emission
        elif var_name in ['nd', 'neutral_density']:
            if self.density_neutral is not None:
                return self.density_neutral[0] if self.density_neutral.ndim == 3 else self.density_neutral

        # Search species
        for i, label in enumerate(self.species_list):
            if var_name == label.lower():
                return self.species_density[i]

        raise ValueError(f"Variable '{var_name}' not found or mapped.")

    def get_interpolator(self, var_name, kind='linear'):
        """ Lazy-loads and caches an interpolator for a given variable. """
        cache_key = f"{var_name}_{kind}"
        if cache_key not in self._interpolators:
            data = self.get_data(var_name)
            self._interpolators[cache_key] = TriangularMeshInterpolator(
                grid_data=data, kind=kind, **self._common_interp_kwargs
            )
        return self._interpolators[cache_key]

    def evaluate_many(self, var_names, r, z, kind='linear'):
        """
        Evaluate several variables at the same (r, z) points, sharing the
        spatial-search work across all of them via the locator's cache.

        Returns a dict {var_name: array}.
        """
        key = object()   # unique sentinel for this call
        return {v: self.get_interpolator(v, kind=kind).evaluate(r, z, cache_key=key)
                for v in var_names}

    # --- Unified Plotting API ---

    def plot_spatial(self, var_name, ax=None, log_scale=True, cmap='viridis',
                     vmin=None, vmax=None, title=None, show_separatrix=False, extend=None, norm=None, **kwargs):
        """
        High-fidelity grid rendering using PolyCollection.
        """
        from .plot import plot_spatial
        return plot_spatial(self, var_name, ax=ax, log_scale=log_scale, cmap=cmap,
                            vmin=vmin, vmax=vmax, title=title, show_separatrix=show_separatrix, extend=extend, norm=norm, **kwargs)

    def export_solps_to_mat(self, output_file):
        """
        Exports the current SOLPS data to a .mat file, maintaining parity with the legacy export tools.
        """
        try:
            import scipy.io
        except ImportError:
            raise ImportError("scipy is required to save .mat files. Please install it via 'pip install scipy'.")

        # Transpose variables from python (ny, nx) order to MATLAB (nx, ny) i.e. (pol, rad) order
        mat_data = {
            'crx': self.mesh._r.transpose(2, 1, 0),   # (4, ny, nx) -> (nx, ny, 4)
            'cry': self.mesh._z.transpose(2, 1, 0),
            'ne': self.electron_density.T,           # (ny, nx) -> (nx, ny)
            'te': self.electron_temperature.T,
            'ti': self.ion_temperature.T
        }

        for i, label in enumerate(self.species_list):
            mat_data[label] = self.species_density[i].T

        # Export neutral Deuterium under the key 'nD'
        if getattr(self, 'density_neutral', None) is not None:
            d0_density = self.density_neutral
            if d0_density.ndim == 3:
                d0_density = d0_density[0]
            mat_data['nD'] = d0_density.T
        else:
            mat_data['nD'] = np.full_like(self.electron_density, np.nan).T

        scipy.io.savemat(output_file, mat_data)
        if self.verbose:
            print(f"Exported SOLPS data to {output_file}")

    def export_to_xarray(self):
        """
        Exports the current SOLPS data as an xarray Dataset, matching the structure of tools.load_solps_data.
        """
        import xarray as xr

        crx = self.mesh._r.transpose(1, 2, 0)   # (ny, nx, 4) -> (rad, pol, corner)
        cry = self.mesh._z.transpose(1, 2, 0)

        # Select neutral Deuterium density (nD)
        if getattr(self, 'density_neutral', None) is not None:
            d0_density = self.density_neutral
            if d0_density.ndim == 3:
                d0_density = d0_density[0]
            nD = d0_density
        else:
            nD = np.full_like(self.electron_density, np.nan)

        data_vars = {
            'ne': (('rad', 'pol'), self.electron_density),
            'Te': (('rad', 'pol'), self.electron_temperature),
            'Ti': (('rad', 'pol'), self.ion_temperature),
            'nD': (('rad', 'pol'), nD),
            'crx': (('rad', 'pol', 'corner'), crx),
            'cry': (('rad', 'pol', 'corner'), cry),
            'vol': (('rad', 'pol'), self.mesh._vol),
            'na': (('species', 'rad', 'pol'), self.species_density)
        }

        if hasattr(self, 'b_field'):
            data_vars['b_field'] = (('component', 'rad', 'pol'), self.b_field)
            data_vars['b_field_cylindrical'] = (('component', 'rad', 'pol'), self.b_field_cylindrical)

        if hasattr(self, 'velocities_cylindrical'):
            data_vars['velocities_cylindrical'] = (('species', 'component', 'rad', 'pol'), self.velocities_cylindrical)

        if self.electron_heat_flux is not None:
            data_vars['electron_heat_flux'] = (('dir', 'rad', 'pol'), self.electron_heat_flux)
            data_vars['ion_heat_flux'] = (('dir', 'rad', 'pol'), self.ion_heat_flux)
            data_vars['q_e_outer'] = (('rad',), self.q_e_outer)
            data_vars['q_i_outer'] = (('rad',), self.q_i_outer)

        data_vars['separatrix_r'] = (('pol_vertex',), self.separatrix_r)
        data_vars['separatrix_z'] = (('pol_vertex',), self.separatrix_z)

        ds = xr.Dataset(
            data_vars,
            coords={
                'x': (('rad', 'pol'), self.mesh.x),
                'y': (('rad', 'pol'), self.mesh.y),
                'rad': np.arange(self.mesh.ny),
                'pol': np.arange(self.mesh.nx),
                'pol_vertex': np.arange(self.mesh.nx + 1),
                'species': self.species_list,
                'component': ['R', 'phi', 'Z']
            },
            attrs={
                'j_sep': self.j_sep,
                'i_sep_inner': self.i_sep_inner,
                'i_sep_outer': self.i_sep_outer,
                'i_omp': self.i_omp,
                'i_imp': self.i_imp,
                'description': 'SOLPS Simulation Data'
            }
        )
        return ds


def sample2d(interpolator, r, z):
    r_arr, z_arr = np.asanyarray(r), np.asanyarray(z)
    orig_shape = r_arr.shape
    r_flat, z_flat = r_arr.flatten(), z_arr.flatten()
    results = interpolator.evaluate(r_flat, z_flat)
    if orig_shape == ():
        return results.item() if hasattr(results, 'item') else results
    else:
        return results.reshape(orig_shape)