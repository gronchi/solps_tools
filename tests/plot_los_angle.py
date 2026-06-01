import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(script_dir, '..')))

from solps_tools.solps import SOLPS, TriangularMeshInterpolator

def calculate_los_magnetic_angle():
    # 1. Load the SOLPS simulation
    data_dir = os.path.join(script_dir, 'data', 'example')
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    
    # 2. Access the pre-computed cylindrical B-field components on the SOLPS class:
    # b_field_cylindrical[0] = B_R
    # b_field_cylindrical[1] = B_phi (toroidal component)
    # b_field_cylindrical[2] = B_Z
    b_R_grid = sim.b_field_cylindrical[0]
    b_phi_grid = sim.b_field_cylindrical[1]
    b_Z_grid = sim.b_field_cylindrical[2]
    
    # 3. Build fast interpolators for each component sharing the same mesh locator
    interp_B_R = TriangularMeshInterpolator(locator=sim.mesh.locator, grid_data=b_R_grid)
    interp_B_Z = TriangularMeshInterpolator(locator=sim.mesh.locator, grid_data=b_Z_grid)
    interp_B_phi = TriangularMeshInterpolator(locator=sim.mesh.locator, grid_data=b_phi_grid)
    
    # 4. Define a poloidal Line of Sight (LOS)
    # For example, starting from the core edge down to the divertor target
    R_start, Z_start = 1.35, -1.
    R_end, Z_end = 1.9, -1.
    
    N_points = 200
    r_los = np.linspace(R_start, R_end, N_points)
    z_los = np.linspace(Z_start, Z_end, N_points)
    distance = np.sqrt((r_los - R_start)**2 + (z_los - Z_start)**2)
    
    # 5. Interpolate the magnetic field components along the line of sight
    # Use a unique object as cache_key to run the spatial triangulation search exactly once!
    search_cache = object()
    B_R = interp_B_R.evaluate(r_los, z_los, cache_key=search_cache)
    B_Z = interp_B_Z.evaluate(r_los, z_los, cache_key=search_cache)
    B_phi = interp_B_phi.evaluate(r_los, z_los, cache_key=search_cache)
    
    # 6. Define the poloidal View Vector
    v_R = R_end - R_start
    v_Z = Z_end - Z_start
    v_phi = 0.0 # purely poloidal view vector has no toroidal component
    
    # --- Case A: Angle with the 3D Magnetic Field Vector ---
    # Dot product in 3D: v_R * B_R + v_Z * B_Z + v_phi * B_phi
    dot_3d = v_R * B_R + v_Z * B_Z + v_phi * B_phi
    norm_v_3d = np.sqrt(v_R**2 + v_Z**2 + v_phi**2)
    norm_B_3d = np.sqrt(B_R**2 + B_Z**2 + B_phi**2)
    
    cos_theta_3d = np.clip(dot_3d / (norm_v_3d * norm_B_3d), -1.0, 1.0)
    theta_3d_deg = np.degrees(np.arccos(cos_theta_3d))
    
    # --- Case B: Angle with the 2D Poloidal Projection of B-Field ---
    # Dot product in 2D (R, Z): v_R * B_R + v_Z * B_Z
    dot_2d = v_R * B_R + v_Z * B_Z
    norm_v_2d = np.sqrt(v_R**2 + v_Z**2)
    norm_B_2d = np.sqrt(B_R**2 + B_Z**2)
    
    cos_theta_2d = np.clip(dot_2d / (norm_v_2d * norm_B_2d), -1.0, 1.0)
    theta_2d_deg = np.degrees(np.arccos(cos_theta_2d))
    
    # --- Plotting the Results ---
    fig, (ax_geo, ax_ang) = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    
    # Left Panel: 2D Spatial Geometry View
    sim.plot_spatial('total_pressure', ax=ax_geo, title="Poloidal Geometry of LOS")
    ax_geo.plot([R_start, R_end], [Z_start, Z_end], 'r-o', lw=2, label="Line of Sight (LOS)")
    # Add arrow for the view direction
    ax_geo.annotate("", xy=(R_end, Z_end), xytext=(R_start, Z_start),
                    arrowprops=dict(arrowstyle="->", color="red", lw=2))
    ax_geo.set_xlim(1.3, 2.0)
    ax_geo.set_ylim(-1.5, -0.7)
    ax_geo.legend()
    
    # Right Panel: Angle Profiles along the LOS
    ax_ang.plot(distance, theta_3d_deg, 'b-', lw=2, label=r"Angle with 3D Field $\vec{B}$")
    ax_ang.plot(distance, theta_2d_deg, 'r--', lw=2, label=r"Angle with 2D Poloidal Field $\vec{B}_{pol}$")
    ax_ang.set_xlabel("Distance along Line of Sight (m)")
    ax_ang.set_ylabel("Angle (degrees)")
    ax_ang.set_title("Angle between View Vector and Magnetic Field")
    ax_ang.grid(True, alpha=0.3)
    ax_ang.legend()
    
    plt.suptitle("Physics Diagnostic: Line of Sight and B-Field Angular Profile", fontsize=16, weight='bold')
    plt.show()
    
    print("\nSUCCESS: Calculated Line of Sight angles!")
    print(f"Start point angle: 3D = {theta_3d_deg[0]:.2f} deg, 2D = {theta_2d_deg[0]:.2f} deg")
    print(f"End point angle:   3D = {theta_3d_deg[-1]:.2f} deg, 2D = {theta_2d_deg[-1]:.2f} deg")

if __name__ == "__main__":
    calculate_los_magnetic_angle()
