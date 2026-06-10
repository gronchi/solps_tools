import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm, Normalize

def plot_quadrangle_mesh(mesh, solps_data=None, ax=None, facecolor=None, edgecolor=None, linewidth=None, alpha=None, **kwargs):
    """
    Plots the quadrangle mesh grid geometry to a matplotlib figure.

    If solps_data is provided, it is used to colour the faces of the quadrangles in the mesh.
    If matplotlib axes are provided the collection is added to them them,
    otherwise a new figure and axes are created.

    :param mesh: SOLPSMesh object
    :param solps_data: Data array defined on the SOLPS mesh (optional)
    :param ax: matplotlib axes (optional)
    :param facecolor: Optional face color
    :param edgecolor: Optional edge color
    :param linewidth: Optional line width
    :param alpha: Optional alpha transparency
    :param kwargs: Additional keyword arguments forwarded to PolyCollection
    :return: matplotlib axes
    """
    if ax is None:
        _, ax = plt.subplots(constrained_layout=True)

    collection_kw = {}
    if facecolor is not None:
        collection_kw['facecolor'] = facecolor
    elif solps_data is None:
        collection_kw['facecolor'] = "none"

    if edgecolor is not None:
        collection_kw['edgecolor'] = edgecolor
    elif solps_data is None:
        collection_kw['edgecolor'] = 'b'

    if linewidth is not None:
        collection_kw['linewidth'] = linewidth
    elif solps_data is None:
        collection_kw['linewidth'] = 0.5

    if alpha is not None:
        collection_kw['alpha'] = alpha

    collection_kw.update(kwargs)

    collection_mesh = create_quadrangle_polycollection(mesh, solps_data, **collection_kw)
    ax.add_collection(collection_mesh)

    ax = _format_matplotlib_axes(ax, mesh)
    return ax


def plot_triangle_mesh(mesh, solps_data=None, ax=None, facecolor=None, edgecolor=None, linewidth=None, alpha=None, **kwargs):
    """
    Plots the triangle mesh grid geometry to a matplotlib figure.

    If solps_data is provided, it is used to colour the faces of the triangles in the mesh.
    If matplotlib axes are provided the collection is added to them them, 
    otherwise a new figure and axes are created.

    :param mesh: SOLPSMesh object
    :param solps_data: Data array defined on the SOLPS mesh
    :param ax: matplotlib axes (optional)
    :param facecolor: Optional face color
    :param edgecolor: Optional edge color
    :param linewidth: Optional line width
    :param alpha: Optional alpha transparency
    :param kwargs: Additional keyword arguments forwarded to PolyCollection
    :return: matplotlib axes
    """
    if ax is None:
        _, ax = plt.subplots(constrained_layout=True)

    collection_kw = {}
    if facecolor is not None:
        collection_kw['facecolor'] = facecolor
    elif solps_data is None:
        collection_kw['facecolor'] = "none"

    if edgecolor is not None:
        collection_kw['edgecolor'] = edgecolor
    elif solps_data is None:
        collection_kw['edgecolor'] = 'b'

    if linewidth is not None:
        collection_kw['linewidth'] = linewidth
    elif solps_data is None:
        collection_kw['linewidth'] = 0.5

    if alpha is not None:
        collection_kw['alpha'] = alpha

    collection_kw.update(kwargs)

    collection_mesh = create_triangle_polycollection(mesh, solps_data, **collection_kw)
    ax.add_collection(collection_mesh)

    ax = _format_matplotlib_axes(ax, mesh)
    return ax


def create_quadrangle_polycollection(mesh, solps_data=None, **collection_kw):
    """
    Creates a matplotlib PolyCollection object from the quadrangle mesh.

    If solps_data is provided, it is used to colour the faces of the quadrangles in the mesh.

    :param mesh: SOLPSMesh object
    :param solps_data: Data array defined on the SOLPS mesh
    :param collection_kw: Keyword arguments for the PolyCollection
    :return: matplotlib.collections.PolyCollection
    """
    verts = mesh.vertex_coordinates[mesh.quadrangles]
    collection_mesh = PolyCollection(verts, **collection_kw)
    if solps_data is not None:
        collection_mesh.set_array(solps_data[mesh.quadrangle_to_grid_map[:, 0], mesh.quadrangle_to_grid_map[:, 1]])
    return collection_mesh


def create_triangle_polycollection(mesh, solps_data=None, **collection_kw):
    """
    Creates a matplotlib PolyCollection object from the triangle mesh.

    If solps_data is provided, it is used to colour the faces of the triangles in the mesh.

    :param mesh: SOLPSMesh object
    :param solps_data: Data array defined on the SOLPS mesh
    :param collection_kw: Keyword arguments for the PolyCollection
    :return: matplotlib.collections.PolyCollection
    """
    verts = mesh.vertex_coordinates[mesh.triangles]
    collection_mesh = PolyCollection(verts, **collection_kw)
    if solps_data is not None:
        collection_mesh.set_array(solps_data[mesh.triangle_to_grid_map[:, 0], mesh.triangle_to_grid_map[:, 1]])
    return collection_mesh


def _format_matplotlib_axes(ax, mesh=None):
    """
    Formats the matplotlib axes for a SOLPS mesh plot.

    Sets aspect and labels for the axes. 
    If a SOLPSMesh object is provided, sets the limits of the axes to the mesh extent.

    :param ax: matplotlib axes
    :param mesh: SOLPSMesh object (optional)
    :return: matplotlib axes
    """
    ax.set_aspect(1)
    ax.set_xlabel("R [m]")
    ax.set_ylabel("z [m]")
    if mesh is not None:
        ax.set_xlim(mesh.mesh_extent["minr"], mesh.mesh_extent["maxr"])
        ax.set_ylim(mesh.mesh_extent["minz"], mesh.mesh_extent["maxz"])
    return ax


def plot_spatial(sim, var_name, ax=None, log_scale=True, cmap='viridis',
                 vmin=None, vmax=None, title=None, show_separatrix=True,
                 colorbar_label=None, extend=None, norm=None, show_colorbar=True, **kwargs):
    """
    High-fidelity grid rendering using PolyCollection.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 10))
    else:
        fig = ax.figure

    if isinstance(var_name, str):
        data = sim.get_data(var_name)
        title_str = var_name.upper()
        label_str = var_name
    else:
        data = np.asarray(var_name)
        title_str = 'Custom Data'
        label_str = 'Value'

    if colorbar_label is not None:
        label_str = colorbar_label

    if data is None:
        raise ValueError("Data is None (perhaps missing from simulation files).")

    polygons = sim.mesh.get_grid_polygons()

    valid_mask = data > 0 if log_scale else np.isfinite(data)
    data_flat = data.flatten()
    valid_flat = valid_mask.flatten()

    poly_valid = polygons[valid_flat]
    data_valid = data_flat[valid_flat]

    if vmin is None:
        vmin = data_valid.min() if len(data_valid) > 0 else 1
    if vmax is None:
        vmax = data_valid.max() if len(data_valid) > 0 else 10

    if norm is None:
        norm = LogNorm(vmin=vmin, vmax=vmax) if log_scale else Normalize(vmin=vmin, vmax=vmax)

    collection = PolyCollection(poly_valid, array=data_valid, cmap=cmap, norm=norm, edgecolors='none')
    ax.add_collection(collection)

    if show_separatrix and hasattr(sim, 'separatrix_r'):
        ax.plot(sim.separatrix_r, sim.separatrix_z, 'w--', lw=1.5, alpha=0.8, label='Separatrix')
        ax.legend(loc='upper left', framealpha=0.7)

    ax.set_aspect('equal')
    ax.set_xlabel('R (m)')
    ax.set_ylabel('Z (m)')
    ax.set_title(title if title else title_str, **kwargs)

    if len(poly_valid) > 0:
        min_r, min_z = np.min(poly_valid, axis=(0, 1))
        max_r, max_z = np.max(poly_valid, axis=(0, 1))
        ax.set_xlim(min_r, max_r)
        ax.set_ylim(min_z, max_z)

    if show_colorbar:
        fig.colorbar(collection, ax=ax, label=label_str, extend=extend)
    return ax, collection
