import os
import sys
import time
import numpy as np
import matplotlib.tri as mtri

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(script_dir, '..')))

from solps_tools.solps import SOLPS, TriangularMeshInterpolator

def run_benchmark():
    print("======================================================================")
    # 1. Load SOLPS simulation
    data_dir = os.path.join(script_dir, 'data', 'example')
    print(f"Loading SOLPS data from {data_dir}...")
    sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
    
    # Extract mesh coords and triangulation
    vertex_coords = sim.mesh.locator.vertex_coords
    triangles = sim.mesh.locator.triangles
    t2g = sim.mesh.locator.t2g
    
    # 2. Get cell/vertex values for Te
    te_data = sim.electron_temperature
    iy, ix = t2g[:, 0], t2g[:, 1]
    te_cell_values = te_data[iy, ix]
    
    nv = vertex_coords.shape[0]
    verts = triangles.ravel()
    weights = np.repeat(te_cell_values, 3)
    sums = np.bincount(verts, weights=weights, minlength=nv)
    cnts = np.bincount(verts, minlength=nv).astype(float)
    te_vertex_values = np.full(nv, np.nan)
    ok = cnts > 0
    te_vertex_values[ok] = sums[ok] / cnts[ok]
    
    print("\n--- BENCHMARK 1: Initialization Speed ---")
    
    # A) legacy mtri Triangulation & LinearTriInterpolator
    t0 = time.perf_counter()
    mtri_tri = mtri.Triangulation(vertex_coords[:, 0], vertex_coords[:, 1], triangles)
    mtri_interp = mtri.LinearTriInterpolator(mtri_tri, te_vertex_values)
    t_mtri_init = time.perf_counter() - t0
    print(f"mtri.LinearTriInterpolator initialization: {t_mtri_init * 1000:.2f} ms")
    
    # B) Barycentric TriangularMeshInterpolator (reusing the mesh locator)
    t0 = time.perf_counter()
    bary_interp = TriangularMeshInterpolator(locator=sim.mesh.locator, grid_data=te_data, kind='linear')
    t_bary_init = time.perf_counter() - t0
    print(f"Barycentric TriangularMeshInterpolator (reused locator) init: {t_bary_init * 1000:.2f} ms")
    print(f"Init Speedup (reused locator): {t_mtri_init / max(t_bary_init, 1e-9):.1f}x")
    
    # C) scipy.spatial.Delaunay Initialization
    from scipy.spatial import Delaunay
    t0 = time.perf_counter()
    scipy_delaunay = Delaunay(vertex_coords)
    t_scipy_init = time.perf_counter() - t0
    print(f"scipy.spatial.Delaunay initialization: {t_scipy_init * 1000:.2f} ms")
    
    # 3. Define query coordinates (a dense 300x300 grid)
    R_grid, Z_grid = np.meshgrid(
        np.linspace(1.3, 2.0, 300),
        np.linspace(-1.5, -0.7, 300)
    )
    
    print(f"\nEvaluating at {R_grid.size:,} query points...")
    
    print("\n--- BENCHMARK 2: Single-Variable Evaluation Speed ---")
    
    # A) legacy mtri LinearTriInterpolator evaluate
    t0 = time.perf_counter()
    mtri_res = mtri_interp(R_grid, Z_grid)
    if hasattr(mtri_res, "filled"):
        mtri_res = mtri_res.filled(np.nan)
    t_mtri_eval = time.perf_counter() - t0
    print(f"mtri.LinearTriInterpolator evaluation: {t_mtri_eval * 1000:.2f} ms")
    
    # B) Barycentric evaluate
    t0 = time.perf_counter()
    bary_res = bary_interp(R_grid, Z_grid)
    t_bary_eval = time.perf_counter() - t0
    print(f"Barycentric TriangularMeshInterpolator evaluation: {t_bary_eval * 1000:.2f} ms")
    print(f"Evaluation Speedup (single-variable): {t_mtri_eval / max(t_bary_eval, 1e-9):.1f}x")
    
    print("\n--- BENCHMARK 2.5: Spatial Point Search Backend Speed ---")
    
    # Compare raw point search speeds: Matplotlib TriFinder vs. SciPy Delaunay find_simplex
    r_flat, z_flat = R_grid.ravel(), Z_grid.ravel()
    
    # 1) Matplotlib TriFinder
    trifinder = mtri_tri.get_trifinder()
    t0 = time.perf_counter()
    mtri_ti = trifinder(r_flat, z_flat)
    t_mtri_lookup = time.perf_counter() - t0
    print(f"Matplotlib TriFinder spatial search: {t_mtri_lookup * 1000:.2f} ms")
    
    # 2) SciPy Delaunay find_simplex
    pts = np.column_stack((r_flat, z_flat))
    t0 = time.perf_counter()
    scipy_ti = scipy_delaunay.find_simplex(pts)
    t_scipy_lookup = time.perf_counter() - t0
    print(f"SciPy Delaunay find_simplex spatial search: {t_scipy_lookup * 1000:.2f} ms")
    
    # Show comparison factor
    lookup_factor = t_scipy_lookup / max(t_mtri_lookup, 1e-9)
    if lookup_factor > 1:
        print(f"Result: Matplotlib TriFinder is {lookup_factor:.1f}x FASTER than SciPy Delaunay find_simplex")
    else:
        print(f"Result: SciPy Delaunay find_simplex is {1.0/lookup_factor:.1f}x FASTER than Matplotlib TriFinder")
    
    print("\n--- BENCHMARK 3: Multi-Variable Evaluation Speed (Caching Benefit) ---")
    # In plasma diagnostics, we commonly query multiple variables (ne, Te, Ti) at the same R, Z coordinates.
    # The barycentric locator caches the spatial search/weights, so variables 2 and 3 are virtually free!
    
    # A) mtri (evaluating 3 variables independently)
    t0 = time.perf_counter()
    ne_vertex_values = np.full(nv, np.nan)
    ne_cell_values = sim.electron_density[iy, ix]
    ne_weights = np.repeat(ne_cell_values, 3)
    ne_sums = np.bincount(verts, weights=ne_weights, minlength=nv)
    ne_vertex_values[ok] = ne_sums[ok] / cnts[ok]
    mtri_interp_ne = mtri.LinearTriInterpolator(mtri_tri, ne_vertex_values)
    
    ti_vertex_values = np.full(nv, np.nan)
    ti_cell_values = sim.ion_temperature[iy, ix]
    ti_weights = np.repeat(ti_cell_values, 3)
    ti_sums = np.bincount(verts, weights=ti_weights, minlength=nv)
    ti_vertex_values[ok] = ti_sums[ok] / cnts[ok]
    mtri_interp_ti = mtri.LinearTriInterpolator(mtri_tri, ti_vertex_values)
    
    _ = mtri_interp(R_grid, Z_grid)
    _ = mtri_interp_ne(R_grid, Z_grid)
    _ = mtri_interp_ti(R_grid, Z_grid)
    t_mtri_multi = time.perf_counter() - t0
    print(f"mtri (3 variables, independent searches): {t_mtri_multi * 1000:.2f} ms")
    
    # B) Vectorized Barycentric Caching (evaluating 3 variables with shared locator)
    t0 = time.perf_counter()
    res_many = sim.evaluate_many(['Te', 'ne', 'Ti'], R_grid, Z_grid)
    t_bary_multi = time.perf_counter() - t0
    print(f"Barycentric evaluate_many (3 variables, cached locator): {t_bary_multi * 1000:.2f} ms")
    print(f"Multi-Variable Speedup: {t_mtri_multi / max(t_bary_multi, 1e-9):.1f}x")
    
    print("\n--- BENCHMARK 4: Numerical Value Parity ---")
    valid_mask = ~np.isnan(mtri_res) & ~np.isnan(bary_res)
    if np.any(valid_mask):
        max_diff = np.max(np.abs(mtri_res[valid_mask] - bary_res[valid_mask]))
        mean_val = np.mean(np.abs(mtri_res[valid_mask]))
        print(f"Max Absolute Difference: {max_diff:.2e} eV")
        print(f"Relative Difference: {max_diff / max(mean_val, 1e-9) * 100.0:.2e}%")
        assert max_diff < 1e-9, "Value mismatch between legacy mtri and new barycentric interpolators!"
        print("SUCCESS: Numeric parity is PERFECT!")
    else:
        print("No valid overlapping query points inside the mesh boundaries.")
    print("======================================================================")

if __name__ == "__main__":
    run_benchmark()
