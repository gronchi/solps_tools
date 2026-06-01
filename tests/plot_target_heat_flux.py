import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))
from solps_tools.solps import SOLPS

def plot_target_heat_flux():
    print("Loading SOLPS data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    
    # Calculate Euclidean distance relative to the separatrix (j_sep)
    # Inner Target
    r_inner = sim.mesh.x[:, 0]
    z_inner = sim.mesh.y[:, 0]
    r0_inner, z0_inner = r_inner[sim.j_sep], z_inner[sim.j_sep]
    dist_inner = np.sqrt((r_inner - r0_inner)**2 + (z_inner - z0_inner)**2)
    dist_inner[:sim.j_sep] *= -1
    
    # Outer Target
    r_outer = sim.mesh.x[:, -1]
    z_outer = sim.mesh.y[:, -1]
    r0_outer, z0_outer = r_outer[sim.j_sep], z_outer[sim.j_sep]
    dist_outer = np.sqrt((r_outer - r0_outer)**2 + (z_outer - z0_outer)**2)
    dist_outer[:sim.j_sep] *= -1
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    
    # Inner Target
    ax1.plot(dist_inner, 1e-6*sim.q_e_inner, 'o-', color='blue', label='Electron Heat Flux')
    ax1.plot(dist_inner, 1e-6*sim.q_i_inner, 's--', color='cyan', label='Ion Heat Flux')
    ax1.axvline(0, color='red', linestyle='--', alpha=0.5, label='Strike Point')
    ax1.set_title('Inner Target Heat Flux')
    ax1.set_xlabel('Distance from Strike Point (m)')
    ax1.set_ylabel('Heat Flux (MW/m^2)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Outer Target
    ax2.plot(dist_outer, 1e-6*sim.q_e_outer, 'o-', color='red', label='Electron Heat Flux')
    ax2.plot(dist_outer, 1e-6*sim.q_i_outer, 's--', color='orange', label='Ion Heat Flux')
    ax2.axvline(0, color='red', linestyle='--', alpha=0.5, label='Strike Point')
    ax2.set_title('Outer Target Heat Flux')
    ax2.set_xlabel('Distance from Strike Point (m)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.suptitle('Divertor Target Heat Flux Profiles')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_target_heat_flux()
