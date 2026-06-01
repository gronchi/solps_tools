import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from solps_tools.b2.parse_b2_block_file import load_b2_data
from solps_tools.eirene.fort44 import load_fort44_data
from solps_tools.mesh_geometry import process_mesh
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Robust path handling to find core modules in the parent directory
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))

from solps_tools.solps import SOLPS, sample2d

def check_velocity_assumptions(species='D_1+'):
    print(f"Loading SOLPS data for {species} velocity diagnostic...")
    # Data is in tests/data/example relative to the root, 
    # but in data/example relative to this script (in tests/)
    data_dir = os.path.join(script_dir, 'data', 'example')
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    mesh = sim.mesh
    
    # 1. Compare Local vs. Upwind-Averaged Velocity (Poloidal)
    # Re-calculating poloidal flux density
    if species not in sim.species_list:
        print(f"Species {species} not found.")
        return
    # In reality we'd need the raw fna
    state_vars = ['fna', 'ua']
    import solps_tools.tools as tools
    raw_data = load_b2_data(f"{data_dir}/b2fstate", state_vars)
    fna = raw_data['fna']
    ua = raw_data['ua']
    
    # Identify species index
    s_idx = sim.species_list.index(species)
    p_flux_raw = fna[2*s_idx]
    p_flux_dens = np.divide(p_flux_raw, mesh.poloidal_area, out=np.zeros_like(p_flux_raw), where=mesh.poloidal_area > 0)
    
    v_local = np.divide(p_flux_dens, sim.species_density[s_idx], out=np.zeros_like(p_flux_dens), where=sim.species_density[s_idx] > 0)
    
    # Simple Upwind estimation
    v_upwind = np.zeros_like(v_local)
    for iy in range(mesh.ny):
        for ix in range(mesh.nx):
            if p_flux_raw[iy, ix] > 0:
                # Flow from left neighbour
                lix, liy = mesh.neighbix[0, iy, ix], mesh.neighbiy[0, iy, ix]
                if lix >= 0 and liy >= 0:
                    dens = sim.species_density[s_idx, liy, lix]
                    if dens > 0: v_upwind[iy, ix] = p_flux_dens[iy, ix] / dens
            else:
                # Flow from current cell
                dens = sim.species_density[s_idx, iy, ix]
                if dens > 0: v_upwind[iy, ix] = p_flux_dens[iy, ix] / dens
    
    # 2. Estimate Missing Toroidal Velocity
    # V_phi = (V_parallel * B - V_poloidal * B_pol - V_radial * B_rad) / B_phi
    b_cyl = sim.b_field_cylindrical
    b_mag = np.sqrt(np.sum(b_cyl**2, axis=0))
    u_par = ua[s_idx]
    
    # Our current v_pol/v_rad (R/Z components of the poloidal velocity)
    v_rz = sim.velocities_cylindrical[s_idx, [0, 2]]
    v_pol_dot_b_pol = v_rz[0] * b_cyl[0] + v_rz[1] * b_cyl[2] # R*BR + Z*BZ
    
    # Calculate required V_phi for force balance
    v_phi_est = np.divide(u_par * b_mag - v_pol_dot_b_pol, b_cyl[1], out=np.zeros_like(u_par), where=np.abs(b_cyl[1]) > 1e-5)
    
    # 3. Report Findings
    print("\n" + "="*40)
    print("SOLPS VELOCITY ASSUMPTION REPORT")
    print("="*40)
    
    print(f"\nSPECIES: {species}")
    
    # Local vs Upwind
    diff_v = np.abs(v_local - v_upwind)
    max_err = np.max(diff_v)
    mean_v = np.mean(np.abs(v_local))
    print(f"1. LOCAL VS UPWIND (Poloidal):")
    print(f"   - Max difference: {max_err:.2e} m/s")
    print(f"   - Mean magnitude: {mean_v:.2e} m/s")
    print(f"   - Relative Error: {max_err/mean_v*100:.1f}% (Peak)")
    
    # Missing Toroidal
    v_phi_mag = np.mean(np.abs(v_phi_est))
    v_pol_mag = np.mean(np.sqrt(np.sum(v_rz**2, axis=0)))
    print(f"\n2. MISSING TOROIDAL VELOCITY (V_phi):")
    print(f"   - Estimated Mean V_phi: {v_phi_mag:.2e} m/s")
    print(f"   - Mean Poloidal V:     {v_pol_mag:.2e} m/s")
    print(f"   - V_phi / V_pol Ratio:  {v_phi_mag/v_pol_mag:.2f}")
    
    if v_phi_mag > v_pol_mag * 0.5:
        print("\nWARNING: Toroidal velocity is significant. The V_phi=0 assumption may lead to large vector errors.")
    else:
        print("\nNOTE: Toroidal velocity appears secondary for this species.")
    
    # Plot - CHERAB-SOLPS style (Smooth Triangulation)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    
    mesh = sim.mesh
    triangulation = mesh._triangulation # Pre-computed mtri.Triangulation
    
    # Calculate Vertex-Averaged values for the smooth look
    def get_vertex_values(cell_data):
        # cell_data is (ny, nx)
        tri_cell_values = cell_data[mesh.triangles_to_grid_map[:, 0], mesh.triangles_to_grid_map[:, 1]]
        nv = mesh.vertex_coords.shape[0]
        verts = mesh.triangles.ravel()
        weights = np.repeat(tri_cell_values, 3)
        sums = np.bincount(verts, weights=weights, minlength=nv)
        cnts = np.bincount(verts, minlength=nv)
        v_vals = np.zeros(nv)
        ok = cnts > 0
        v_vals[ok] = sums[ok] / cnts[ok]
        return v_vals

    v_phi_vertex = get_vertex_values(v_phi_est)
    rel_diff = np.divide(diff_v, np.abs(v_local), out=np.zeros_like(diff_v), where=np.abs(v_local) > 10) * 100
    rel_diff_vertex = get_vertex_values(rel_diff)

    # Plot 1: Toroidal Velocity
    im1 = axes[0].tripcolor(triangulation, v_phi_vertex, cmap='RdBu_r', shading='gouraud')
    plt.colorbar(im1, ax=axes[0], label='Estimated V_phi (m/s)')
    axes[0].set_title('Estimated Toroidal Velocity Field (Smooth)')
    
    # Plot 2: Discrepancy
    im2 = axes[1].tripcolor(triangulation, rel_diff_vertex, cmap='inferno', shading='gouraud', vmin=0, vmax=50)
    plt.colorbar(im2, ax=axes[1], label='Upwind vs Local Diff (%)')
    axes[1].set_title('Poloidal Velocity Discrepancy (Smooth)')
    
    for ax in axes:
        ax.set_aspect('equal')
        ax.set_xlabel('R (m)')
        ax.set_ylabel('Z (m)')
        # Add separatrix for reference
        ax.plot(sim.separatrix_r, sim.separatrix_z, 'k--', lw=0.8, alpha=0.5)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    check_velocity_assumptions(species='D_1+')
