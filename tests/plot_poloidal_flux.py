import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add the parent directory to the path so we can import solps_tools.solps as solps
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from solps_tools.solps import SOLPS, sample2d, TriangularMeshInterpolator

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mesh_file = os.path.join(script_dir, 'data', 'example', 'b2fgmtry')
    state_file = os.path.join(script_dir, 'data', 'example', 'b2fstate')
    scratch_dir = os.path.join(script_dir, 'scratch')
    os.makedirs(scratch_dir, exist_ok=True)

    print("Loading SOLPS class...")
    sim = SOLPS(mesh_file, state_file)
    
    # We want species index 2
    species_idx = 2
    
    # Get the species name if available for the title
    if hasattr(sim, 'species_list') and len(sim.species_list) > species_idx:
        species_name = sim.species_list[species_idx]
    else:
        species_name = f"Species {species_idx}"
        
    print(f"Extracting poloidal flux for {species_name} (index {species_idx})...")
    
    # Extract the 2D poloidal flux array for the specified species
    flux_2d = sim.fna_poloidal[species_idx]
    
    print("Creating interpolator...")
    # Create the interpolator manually since this specific array isn't mapped in get_data yet
    interpolator = TriangularMeshInterpolator(
        grid_data=flux_2d, 
        kind='linear', 
        **sim._common_interp_kwargs
    )
    
    print("Sampling on a grid...")
    r_1d = np.linspace(1.4, 2.0, 500)
    z_1d = np.linspace(-1.5, -0.7, 500)
    R_sampled, Z_sampled = np.meshgrid(r_1d, z_1d)
    
    sampled_flux = sample2d(interpolator, R_sampled, Z_sampled)
    
    print("Plotting...")
    fig, ax = plt.subplots(figsize=(8, 10))
    
    # We use a symmetrical colormap (like 'RdBu_r' or 'coolwarm') centered at 0 
    # since flux can be positive or negative depending on direction
    vmax = np.nanmax(np.abs(sampled_flux))
    vmin = -vmax
    
    pcm = ax.pcolormesh(R_sampled, Z_sampled, sampled_flux, shading='auto', cmap='RdBu_r', vmin=vmin, vmax=vmax)
    
    ax.set_title(f"Poloidal Particle Flux: {species_name}")
    ax.set_xlabel("R (m)")
    ax.set_ylabel("Z (m)")
    ax.set_aspect(1)
    ax.set_xlim(1.4, 2.0)
    ax.set_ylim(-1.5, -0.7)
    
    fig.colorbar(pcm, ax=ax, label=r'Particle Flux ($s^{-1}$)')
    
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
