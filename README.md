# SOLPS-EIRENE Python Diagnostic Toolkit

This toolkit provides a robust, high-performance, object-oriented framework for loading, analyzing, and visualizing data from the SOLPS-EIRENE plasma edge simulation code. 

Recently modernized from legacy scripts, this toolkit completely eliminates plotting artifacts by rendering raw grid geometry (using `PolyCollection`) and strictly adheres to physical boundary condition definitions (e.g., Target Guard Cells).

---

## 📦 Installation

To install the toolkit locally in **editable mode** (allowing you to modify the source code without re-installing), run the following command from the root of the project:

```bash
pip install -e .
```

---

## 🚀 Quick Start

### Basic Visualization
You can plot any standard variable using the built-in `plot_spatial` API, which automatically handles grid geometry, logarithmic scaling, and separatrix overlays.

```python
from solps_tools import SOLPS
import matplotlib.pyplot as plt

# 1. Load the simulation
sim = SOLPS(b2_mesh="b2fgmtry", b2_state="b2fstate")

# 2. Plot Electron Temperature
sim.plot_spatial('Te', cmap='inferno')
plt.show()
```

---

## 🏛️ Core Architecture

The package is organized as a structured, modern Python library located under the `solps_tools/` namespace:

```text
solps/
├── solps_tools/             # Main package namespace
│   ├── __init__.py          # Exposes SOLPS, Mesh, and Interpolators
│   ├── solps.py             # Core SOLPS mesh and state parser classes
│   ├── plot.py              # Advanced matplotlib/PolyCollection visualization
│   ├── tools.py             # Internal diagnostic tools and calculations
│   ├── mesh_geometry.py     # Grid mesh coordinate handling
│   ├── atomic.py            # Physics constants and atomic formulas
│   ├── emission_profile.py  # Diagnostic line emission calculators
│   ├── raytracing.py        # Line-of-sight ray-tracing utility
│   ├── b2/                  # Subpackage for direct B2 data files parsing
│   └── eirene/              # Subpackage for direct EIRENE data files parsing
├── tests/                   # Standardized test suites and target diagnostic tools
├── conference/              # Plotting scripts used in scientific conferences
└── pyproject.toml           # Modern package configuration
```

### `SOLPS` Class (`solps_tools/solps.py`)
The `SOLPS` object acts as the primary data hub. It ingests the geometric mesh (`b2fgmtry`) and the fluid plasma state (`b2fstate`). 
- **Lazy Loading**: To ensure extremely fast startup times, complex interpolation objects (like the 2D triangular interpolators used for tracing) are only built when explicitly requested via `sim.get_interpolator(var_name)`.
- **Unified Data Access**: You can access data as raw Numpy arrays directly (e.g., `sim.electron_density`), or via the unified `sim.get_data('ne')` method.

### `EIRENE` Class (`solps_tools/eirene/`)
Handles the kinetic neutral solver output (`fort.44` and unstructured `fort.46`). It maps cryptic EIRENE abbreviations (like `dab2`) into readable physics attributes (like `density_atom`).
- When initializing `SOLPS(..., fort44_file="fort.44")`, the EIRENE data is automatically attached to the SOLPS object and mapped onto the fluid grid.

### `Mesh` Class (`solps_tools/solps.py`)
Handles all coordinate conversions (Radial/Poloidal to R/Z), area calculations, and grid polygon generation. It natively processes the magnetic field (`bb`) to provide `b_pol`, `b_tot`, and `b_pitch`.

---

## 📊 Plotting API (`plot_spatial`)

The `sim.plot_spatial()` method replaces dozens of lines of Matplotlib boilerplate. It forces the use of `PolyCollection` (flat shading) to ensure you are seeing the true computational grid without artificial smoothing or interpolation artifacts.

```python
sim.plot_spatial(
    var_name='D_1+',         # Any valid SOLPS, EIRENE, or derived variable
    ax=my_axis,              # Optional: Pass an existing Matplotlib Axis
    log_scale=True,          # Default is True for plasma data
    cmap='viridis',          # Colormap
    vmin=1e15, vmax=1e20,    # Optional overrides
    title='Ionized Deuterium',
    show_separatrix=True     # Overlays the separatrix line automatically
)
```

---

## ⚛️ Built-in Physics Properties

Instead of recalculating common edge physics metrics in every script, the `SOLPS` class exposes them natively as dynamically calculated properties:

| Property | Formula | Description |
|----------|---------|-------------|
| `sim.total_pressure` | $P = n_e T_e + \sum n_i T_i$ | Total static fluid pressure. Excellent for checking pressure conservation along field lines. |
| `sim.dynamic_pressure` | $P_{dyn} = \frac{1}{2} m n V^2$ | Dynamic pressure component. Useful for identifying momentum loss channels and detachment. |
| `sim.mach_parallel` | $M_{||} = \frac{V_{pol}}{c_s \cdot pitch}$ | Parallel Mach number. Directly tracks the Bohm boundary condition ($M_{||} \ge 1$) at the divertor targets. |

**Example Usage:**
```python
# Plot the parallel Mach number to verify sheath conditions
sim.plot_spatial('mach_parallel', vmin=1e-3, vmax=1.0)
```

---

## 🎯 Target Profiles & Guard Cells

When investigating divertor target physics (sheath heat transmission, detachment state), it is critical to look at the **Guard Cells** where SOLPS applies its boundary conditions, not just the last physical cell.

The `SOLPS` object arrays are structured to include these guard cells at poloidal indices `0` (Inner Target) and `-1` (Outer Target). 

See `tests/plot_target_profiles.py` for a fully implemented 4-panel diagnostic stack that accurately maps these guard cell values against true particle flux (`fna`) to validate the sheath heat transmission model.

---

## 📂 Included Examples

The `/tests/` directory contains several modernized examples you can use as templates:

1. **`plot_all_species.py`**: A clean grid visualization of every single tracked species density in the simulation.
2. **`plot_d0_d1.py`**: A side-by-side comparison of EIRENE neutral Deuterium ($D_0$) and SOLPS ionized Deuterium ($D^+$).
3. **`plot_physics_properties.py`**: Demonstrates accessing and plotting the derived properties (Mach number, pressures).
4. **`plot_radiation.py`**: Shows how to extract and plot native EIRENE fields like `total_radiation`.
5. **`plot_target_profiles.py`**: The definitive diagnostic script for divertor target conditions (Heat Flux, $T_e$, $n_e$, Mach).

---

## 🛠️ Advanced: Interpolation & Tracing

If you need to trace field lines, draw 1D slice profiles through the 2D grid, or sample data at arbitrary (R, Z) locations, use the lazy-loaded Triangular Mesh Interpolator:

```python
# Import from the unified namespace
from solps_tools import SOLPS, TriangularMeshInterpolator

# Load the simulation
sim = SOLPS(b2_mesh="b2fgmtry", b2_state="b2fstate")

# Create an interpolator for electron density
ne_interp = sim.get_interpolator('ne', kind='linear')

# Sample at a specific physical location R=1.5, Z=-1.2
density_at_point = ne_interp(1.5, -1.2)
```

---

## 🗃️ Xarray Integration

For advanced data analysis, the toolkit seamlessly integrates with `xarray` to convert simulation meshes and plasma/neutral states into rich, labeled multi-dimensional `xarray.Dataset` objects.

### 1. Exporting SOLPS to an Xarray Dataset
You can export all simulation data and grid coordinates directly from an active `SOLPS` instance:

```python
from solps_tools import SOLPS

# Load the simulation
sim = SOLPS(b2_mesh="b2fgmtry", b2_state="b2fstate")

# Export to a labeled xarray Dataset
ds = sim.export_to_xarray()

# Access variables as self-describing DataArrays
electron_temp = ds['Te']  # Shape: (ny, nx)
```

### 2. Loading Saved MAT Files to Xarray
If you previously exported your SOLPS data to a `.mat` file using `sim.export_solps_to_mat('my_data.mat')`, you can directly load it back into an `xarray.Dataset`:

```python
from solps_tools.tools import mat_to_xarray

# Load saved simulation data directly
ds = mat_to_xarray("my_data.mat")
print(ds)
```

### 3. Creating Interpolators directly from Xarray
You can build a high-performance 2D triangular mesh interpolator directly from the `xarray.Dataset`:

```python
from solps_tools import sample2d
from solps_tools.tools import get_interpolator_from_xarray

# Create interpolator for electron density from xarray
ne_interp = get_interpolator_from_xarray(ds, 'ne')

# Sample at a specific location
val = ne_interp(1.5, -1.2)
```

