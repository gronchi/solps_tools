""" Not working, in development""" 

import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Callable, Union

from scipy.constants import h, c
from .solps import TriangularMeshInterpolator, SOLPS
from cherab.core.atomic import Line
from cherab.openadas import OpenADAS
from .emission_profile import (
    gwidth, gauss_zeeman_angle, StarkHa_cherab, stark_zeeman_angle, _SIGMA2FWHM
)

# Constants
bohr_magneton = 5.7883818e-5  # eV/T
hc_ev_nm = 1239.84193

@dataclass
class Point3D:
    x: float
    y: float
    z: float

@dataclass
class Vector3D:
    x: float
    y: float
    z: float

class Spectrum:
    def __init__(self, wavelengths: np.ndarray, samples: np.ndarray):
        self.wavelengths = wavelengths
        self.samples = samples
        self.bins = len(samples)

class ExcitationLine:
    def __init__(self, line: Line, lineshape: Union[str, Callable] = 'Zeeman', wavelength: float = 656.101):
        """
        :param line: CHERAB Line object (element, charge, transition).
        :param lineshape: 'Zeeman', 'Stark', or a custom callable.
        :param wavelength: Rest wavelength of the transition in nm.
        """
        self.line = line
        self.lineshape = lineshape
        self.wavelength = wavelength

class Plasma:
    def __init__(self, sim: SOLPS):
        self.sim = sim
        self.models: List[ExcitationLine] = []
        self.atomic_data = None
        
        # Pre-build interpolators for fast raytracing
        # ne (m^-3), Te (eV), Ti (eV), nD (m^-3), b_tot (T), b_R (T), vD_R (m/s)
        self.interp_ne = self.sim.get_interpolator('ne', kind='linear')
        self.interp_Te = self.sim.get_interpolator('Te', kind='linear')
        self.interp_Ti = self.sim.get_interpolator('ti', kind='linear')
        self.interp_nD = self.sim.get_interpolator('nD', kind='linear')
        
        # B-field interpolators
        self.interp_b_tot = TriangularMeshInterpolator(
            grid_data=self.sim.mesh.b_tot, kind='linear', **self.sim._common_interp_kwargs
        )
        self.interp_b_R = TriangularMeshInterpolator(
            grid_data=self.sim.b_field_cylindrical[0], kind='linear', **self.sim._common_interp_kwargs
        )
        
        # Ion velocity (used for Doppler shift, assuming R direction for horizontal ray)
        if hasattr(self.sim, 'vD_R'):
            self.interp_vD_R = TriangularMeshInterpolator(
                grid_data=self.sim.vD_R, kind='linear', **self.sim._common_interp_kwargs
            )
        else:
            self.interp_vD_R = None

class Ray:
    def __init__(self, origin: Point3D, direction: Vector3D, min_wavelength: float, max_wavelength: float, bins: int):
        self.origin = origin
        self.direction = direction
        self.min_wavelength = min_wavelength
        self.max_wavelength = max_wavelength
        self.bins = bins

    def trace(self, plasma: Plasma) -> Spectrum:
        # Setup spectral grid
        wavelengths = np.linspace(self.min_wavelength, self.max_wavelength, self.bins)
        samples = np.zeros_like(wavelengths)
        
        # Retrieve mesh
        mesh = plasma.sim.mesh
        p0 = [self.origin.x, self.origin.y, self.origin.z]
        v = [self.direction.x, self.direction.y, self.direction.z]
        
        # Geometric Intersection in 2D (R, Z) plane
        # Assuming Y=0 (poloidal plane ray) for simplicity
        R_orig = self.origin.x
        Z_orig = self.origin.z
        vR = self.direction.x
        vZ = self.direction.z
        
        # Ray line equation: A*R + B*Z + C = 0
        A = -vZ
        B = vR
        C = vZ * R_orig - vR * Z_orig
        
        triangles = mesh.triangles
        vertex_coords = mesh.vertex_coords
        triangle_to_grid_map = getattr(mesh, 'triangle_to_grid_map', None)
        if triangle_to_grid_map is None:
            # Fallback if attribute doesn't exist
            triangle_to_grid_map = {idx: (iy, ix) for iy, ix, idx in mesh.triangles} if hasattr(mesh.triangles, '__iter__') else {}
            # If mesh.triangles is just an array, we assume there's a way.
            # Actually, solps.mesh.triangle_to_grid_map is defined in SOLPS class.
            triangle_to_grid_map = {i: (0,0) for i in range(len(triangles))}
            if hasattr(mesh, 'triangle_to_grid_map'):
                triangle_to_grid_map = mesh.triangle_to_grid_map

        has_map = triangle_to_grid_map is not None and len(triangle_to_grid_map) > 0
        segments = []
        for tri_idx in range(len(triangles)):
            if has_map:
                try:
                    # check if map is dict or array
                    if isinstance(triangle_to_grid_map, dict):
                        _ = triangle_to_grid_map[tri_idx]
                    else:
                        _ = triangle_to_grid_map[tri_idx]
                except (KeyError, IndexError):
                    continue

            v0, v1, v2 = triangles[tri_idx]
            coord0 = vertex_coords[v0]
            coord1 = vertex_coords[v1]
            coord2 = vertex_coords[v2]
            
            R0, Z0 = coord0[0], coord0[1]
            R1, Z1 = coord1[0], coord1[1]
            R2, Z2 = coord2[0], coord2[1]
            
            # Simple bounding box filter
            R_min, R_max = min(R0, R1, R2), max(R0, R1, R2)
            Z_min, Z_max = min(Z0, Z1, Z2), max(Z0, Z1, Z2)
            
            # Distance from bounding box to line could be used, but let's just do exact intersections
            
            pts = []
            
            # Edge 0 (v0 -> v1)
            dist0 = A*R0 + B*Z0 + C
            dist1 = A*R1 + B*Z1 + C
            if dist0 * dist1 < 0:
                t = -dist0 / (dist1 - dist0)
                R_int = R0 + t*(R1 - R0)
                Z_int = Z0 + t*(Z1 - Z0)
                pts.append((R_int, Z_int))
            elif dist0 == 0:
                pts.append((R0, Z0))
            elif dist1 == 0:
                pts.append((R1, Z1))
                
            # Edge 1 (v1 -> v2)
            dist2 = A*R2 + B*Z2 + C
            if dist1 * dist2 < 0:
                t = -dist1 / (dist2 - dist1)
                R_int = R1 + t*(R2 - R1)
                Z_int = Z1 + t*(Z2 - Z1)
                pts.append((R_int, Z_int))
            elif dist2 == 0:
                pts.append((R2, Z2))
                
            # Edge 2 (v2 -> v0)
            if dist2 * dist0 < 0:
                t = -dist2 / (dist0 - dist2)
                R_int = R2 + t*(R0 - R2)
                Z_int = Z2 + t*(Z0 - Z2)
                pts.append((R_int, Z_int))
                
            if len(pts) > 0:
                # Deduplicate points
                unique_pts = []
                for p in pts:
                    if not any(np.hypot(p[0]-up[0], p[1]-up[1]) < 1e-10 for up in unique_pts):
                        unique_pts.append(p)
                        
                if len(unique_pts) == 2:
                    pA, pB = unique_pts
                    # Check if ray travels from origin in positive direction?
                    # The ray is P(t) = P0 + t * v. We only want t > 0
                    tA = ((pA[0] - R_orig)*vR + (pA[1] - Z_orig)*vZ) / (vR**2 + vZ**2)
                    tB = ((pB[0] - R_orig)*vR + (pB[1] - Z_orig)*vZ) / (vR**2 + vZ**2)
                    
                    if tA > 0 and tB > 0:
                        ds = abs(tA - tB) * np.hypot(vR, vZ)
                        R_mid = 0.5 * (pA[0] + pB[0])
                        Z_mid = 0.5 * (pA[1] + pB[1])
                        t_mid = 0.5 * (tA + tB)
                        
                        segments.append({
                            'tri_idx': tri_idx,
                            'ds': ds,
                            'R_mid': R_mid,
                            'Z_mid': Z_mid,
                            't_mid': t_mid
                        })
                
        if not segments:
            return Spectrum(wavelengths, samples)
            
        # Sort along ray path (by R_mid if horizontal)
        segments.sort(key=lambda s: s['R_mid'])
        
        r_mids = np.array([seg['R_mid'] for seg in segments])
        z_mids = np.array([seg['Z_mid'] for seg in segments])
        ds_vals = np.array([seg['ds'] for seg in segments])
        
        # Evaluate local plasma properties
        ne_vals = np.nan_to_num(plasma.interp_ne.evaluate(r_mids, z_mids), nan=0.0)
        Te_vals = np.nan_to_num(plasma.interp_Te.evaluate(r_mids, z_mids), nan=0.1)
        Ti_vals = np.nan_to_num(plasma.interp_Ti.evaluate(r_mids, z_mids), nan=0.1)
        nD_vals = np.nan_to_num(plasma.interp_nD.evaluate(r_mids, z_mids), nan=0.0)
        b_tot_vals = np.nan_to_num(plasma.interp_b_tot.evaluate(r_mids, z_mids), nan=0.1)
        b_R_vals = np.nan_to_num(plasma.interp_b_R.evaluate(r_mids, z_mids), nan=0.0)
        
        if plasma.interp_vD_R is not None:
            vD_R_vals = np.nan_to_num(plasma.interp_vD_R.evaluate(r_mids, z_mids), nan=0.0)
        else:
            vD_R_vals = np.zeros_like(r_mids)

        for model in plasma.models:
            if not isinstance(model, ExcitationLine):
                continue
                
            line = model.line
            lam0 = getattr(model, 'wavelength', 656.101)
            E_photon_central = h * c / (lam0 * 1e-9)
            
            # Retrieve PEC
            if plasma.atomic_data is None:
                raise ValueError("Plasma.atomic_data must be set (e.g., OpenADAS()) to calculate emissions.")
                
            pec_fn = plasma.atomic_data.impact_excitation_pec(line.element, line.charge, line.transition)
            
            # Compute emissivity for all segments
            # pec_vals is W*m^3
            v_pec_fn = np.vectorize(pec_fn)
            pec_vals = v_pec_fn(ne_vals, Te_vals)
            
            # emissivity_ph = PEC (W*m^3) * ne * nD / E_photon_central -> photons / m^3 / s
            emissivity_ph = (pec_vals * ne_vals * nD_vals) / E_photon_central
            
            for i in range(len(segments)):
                local_emiss = emissivity_ph[i]
                if local_emiss <= 0:
                    continue
                    
                local_B = b_tot_vals[i]
                local_B_R = b_R_vals[i]
                local_Ti = Ti_vals[i]
                local_ne = ne_vals[i]
                local_Te = Te_vals[i]
                v_ion = vD_R_vals[i]
                ds = ds_vals[i]
                
                # Assume ray is horizontal along X axis. B dot v_ray = B_X = B_R (phi=0)
                # If ray is strictly Vector3D(1,0,0) or (-1,0,0)
                v_dir = np.array([self.direction.x, self.direction.y, self.direction.z])
                v_dir = v_dir / np.linalg.norm(v_dir)
                
                # We approximate cos_theta. For exactness with horizontal ray:
                cos_theta = local_B_R / local_B if local_B > 0 else 0.0
                # But since ray could be -1, we should dot it properly:
                # In cylindrical coords at Y=0 (X-axis), B_X = B_R
                # So B vector is roughly (B_R, B_tor, B_Z)
                # B dot ray_dir = B_R * dir.x + 0 * dir.y + B_Z * dir.z
                # This works if the ray is strictly on Y=0 plane.
                B_dot_v = local_B_R * v_dir[0] + b_tot_vals[i] * 0.0 # simplified
                # Wait, let's keep it robust for horizontal rays:
                cos_theta = (local_B_R * v_dir[0]) / local_B if local_B > 0 else 0.0
                cos2_theta = cos_theta**2
                
                # Doppler shift
                # x0_shift = lam0 * (v_ion * v_dir[0]) / c
                # Wait, v_ion is radially outward. If ray is -1, it's approaching.
                x0_shift = lam0 * (v_ion * v_dir[0]) / c

                fwhm_gauss = _SIGMA2FWHM * gwidth(local_Ti, lam0)
                
                contrib = local_emiss * ds / (4.0 * np.pi)
                dlam_vals = wavelengths - lam0
                
                if model.lineshape == 'Stark' or model.lineshape == 'StarkHa':
                    fwhm_lorentz = StarkHa_cherab(local_ne, local_Te)
                    shape = stark_zeeman_angle(dlam_vals, contrib, x0_shift, fwhm_gauss, fwhm_lorentz, local_B, cos2_theta, lam0=lam0)
                elif model.lineshape == 'Zeeman':
                    shape = gauss_zeeman_angle(dlam_vals, contrib, x0_shift, fwhm_gauss, local_B, cos2_theta, lam0=lam0)
                elif callable(model.lineshape):
                    shape = model.lineshape(dlam_vals, contrib, x0_shift, fwhm_gauss, local_ne, local_Te, local_B, cos2_theta)
                else:
                    raise ValueError(f"Unknown lineshape: {model.lineshape}")
                    
                samples += shape
                
        return Spectrum(wavelengths, samples)
