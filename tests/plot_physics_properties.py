import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import os
import sys
import matplotlib.pyplot as plt

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))
from solps_tools.solps import SOLPS

def plot_physics_properties():
    """
    Demonstrates how to access and plot the built-in physics properties 
    from the modern SOLPS class.
    """
    print("Loading SOLPS data...")
    data_dir = os.path.join(script_dir, 'data', 'example')
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    
    # Create a 1x3 plot
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True, layout='constrained')
    
    # 1. Total Static Pressure (P = ne*Te + ni*Ti)
    print("Plotting Total Pressure...")
    sim.plot_spatial('total_pressure', ax=axes[0], cmap='inferno', title='Total Static Pressure (Pa)')
    
    # 2. Dynamic Pressure (P = 0.5 * m * n * V^2)
    print("Plotting Dynamic Pressure...")
    sim.plot_spatial('dynamic_pressure', ax=axes[1], cmap='magma', title='Dynamic Pressure (Pa)')
    
    # 3. Parallel Mach Number (M_par)
    print("Plotting Parallel Mach Number...")
    # Note: Mach number can be plotted on a linear scale, so log_scale=False is an option
    # but here we use the default log scale to see variations in the core vs SOL.
    sim.plot_spatial('mach_parallel', ax=axes[2], cmap='plasma', title='Parallel Mach Number (M_||)', vmin=1e-3, vmax=1.0)
    
    # Formatting
    r_lim, z_lim = (1.3, 2.0), (-1.5, -0.7)
    for ax in axes:
        ax.set_xlim(r_lim)
        ax.set_ylim(z_lim)
        
    plt.suptitle("Derived Physics Properties in SOLPS")
    
    # Save the output
    output_path = os.path.join(script_dir, 'scratch', 'physics_properties_example.png')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.show()

if __name__ == "__main__":
    plot_physics_properties()
