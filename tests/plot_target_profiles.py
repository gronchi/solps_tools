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

def plot_target_profiles():
    print("Loading SOLPS data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    
    # Electron Temperature
    te_inner = sim.electron_temperature[:, 0]
    te_outer = sim.electron_temperature[:, -1]
    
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
    
    # Target Parameters from Guard Cells (ix=0 and ix=-1)
    # These cells are used by SOLPS to enforce the target Boundary Conditions
    ne_t_inner, te_t_inner, ti_t_inner = sim.electron_density[:, 0], sim.electron_temperature[:, 0], sim.ion_temperature[:, 0]
    ne_t_outer, te_t_outer, ti_t_outer = sim.electron_density[:, -1], sim.electron_temperature[:, -1], sim.ion_temperature[:, -1]
    
    # 3. Heat Flux (Total = e + i)
    qe_inner, qi_inner = 1e-6*sim.q_e_inner, 1e-6*sim.q_i_inner
    qe_outer, qi_outer = 1e-6*sim.q_e_outer, 1e-6*sim.q_i_outer
    
    # Sheath Validation Calculation (using Target Guard Cell values)
    e_charge = 1.602e-19
    gamma_e, gamma_i = 4.5, 2.5
    
    # Extract particle fluxes at target faces
    # index 1 in fna_poloidal is Deuterium ion (D 1+)
    fna_inner = np.abs(sim.fna_poloidal[1, :, 0])
    fna_outer = np.abs(sim.fna_poloidal[1, :, -1])
    
    area_inner = sim.mesh.poloidal_area[:, 0]
    area_outer = sim.mesh.poloidal_area[:, -1]

    # q = Gamma * gamma * T * e / Area
    qs_e_inner = 1e-6 * (fna_inner * gamma_e * te_t_inner * e_charge / area_inner)
    qs_i_inner = 1e-6 * (fna_inner * gamma_i * ti_t_inner * e_charge / area_inner)
    
    qs_e_outer = 1e-6 * (fna_outer * gamma_e * te_t_outer * e_charge / area_outer)
    qs_i_outer = 1e-6 * (fna_outer * gamma_i * ti_t_outer * e_charge / area_outer)
    
    # 4. Mach Number Calculation (Parallel)
    # Using the built-in property
    mach_p_inner = sim.mach_parallel[:, 0]
    mach_p_outer = sim.mach_parallel[:, -1]
    
    # Create plots (4x2 grid)
    fig, axes = plt.subplots(4, 2, figsize=(14, 18), sharex='col')
    (ax1, ax2), (ax3, ax4), (ax5, ax6), (ax7, ax8) = axes
    
    # Row 1: Heat Flux
    # Inner Target
    ax1.plot(dist_inner, qe_inner + qi_inner, 'k-', lw=2, label='Total (Fluid)')
    ax1.plot(dist_inner, qs_e_inner + qs_i_inner, 'k--', lw=1.5, label='Total (Sheath)')
    ax1.plot(dist_inner, qe_inner, 'o', color='blue', alpha=0.5, markersize=4, label='e (Fluid)')
    ax1.plot(dist_inner, qi_inner, 's', color='cyan', alpha=0.5, markersize=4, label='i (Fluid)')
    ax1.axvline(0, color='red', linestyle='--', alpha=0.5)
    ax1.set_title('Inner Target: Heat Flux')
    ax1.set_ylabel('q (MW/m$^2$)')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize='x-small', ncol=2)
    
    # Outer Target
    ax2.plot(dist_outer, qe_outer + qi_outer, 'k-', lw=2, label='Total (Fluid)')
    ax2.plot(dist_outer, qs_e_outer + qs_i_outer, 'k--', lw=1.5, label='Total (Sheath)')
    ax2.plot(dist_outer, qe_outer, 'o', color='red', alpha=0.5, markersize=4, label='e (Fluid)')
    ax2.plot(dist_outer, qi_outer, 's', color='orange', alpha=0.5, markersize=4, label='i (Fluid)')
    ax2.axvline(0, color='red', linestyle='--', alpha=0.5)
    ax2.set_title('Outer Target: Heat Flux')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize='x-small', ncol=2)
    
    # Row 2: Temperature
    ax3.plot(dist_inner, te_t_inner, 'o-', color='blue')
    ax3.set_title('Inner Target: Temperature')
    ax3.set_ylabel('Te (eV)')
    ax3.grid(True, alpha=0.3)
    
    ax4.plot(dist_outer, te_t_outer, 'o-', color='red')
    ax4.set_title('Outer Target: Temperature')
    ax4.grid(True, alpha=0.3)
    
    # Row 3: Density
    ax5.plot(dist_inner, ne_t_inner, 's-', color='darkblue')
    ax5.set_title('Inner Target: Density')
    ax5.set_ylabel('ne (m$^{-3}$)')
    ax5.grid(True, alpha=0.3)
    
    ax6.plot(dist_outer, ne_t_outer, 's-', color='darkred')
    ax6.set_title('Outer Target: Density')
    ax6.grid(True, alpha=0.3)
    
    # Row 4: Mach Number (Parallel)
    ax7.plot(dist_inner, mach_p_inner, 'v-', color='purple')
    ax7.axvline(0, color='red', linestyle='--', alpha=0.5)
    ax7.axhline(1.0, color='gray', linestyle=':', alpha=0.8, label='Bohm (M=1)')
    ax7.set_title('Inner Target: Parallel Mach Number')
    ax7.set_xlabel('Distance from Strike Point (m)')
    ax7.set_ylabel('M$_{||}$ = V$_{||}$/c$_s$')
    ax7.grid(True, alpha=0.3)
    ax7.legend(fontsize='x-small')
    
    ax8.plot(dist_outer, mach_p_outer, 'v-', color='magenta')
    ax8.axvline(0, color='red', linestyle='--', alpha=0.5)
    ax8.axhline(1.0, color='gray', linestyle=':', alpha=0.8, label='Bohm (M=1)')
    ax8.set_title('Outer Target: Parallel Mach Number')
    ax8.set_xlabel('Distance from Strike Point (m)')
    ax8.grid(True, alpha=0.3)
    ax8.legend(fontsize='x-small')
    
    plt.suptitle('Divertor Target Diagnostics: Multi-Profile Stack', fontsize=20)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

if __name__ == "__main__":
    plot_target_profiles()
