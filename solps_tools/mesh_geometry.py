import numpy as np

def process_mesh(r_vertices: np.ndarray, z_vertices: np.ndarray):
    """
    Processes the SOLPS mesh vertex coordinates to generate a triangular mesh
    representation suitable for interpolation.

    :param r_vertices: Array of R-coordinates of the cell vertices, shape (4, ny, nx).
    :param z_vertices: Array of Z-coordinates of the cell vertices, shape (4, ny, nx).
    :return: A tuple containing:
             - vertex_coords (ndarray): Array of unique vertex coordinates, shape (num_vertices, 2).
             - triangles (ndarray): Array of triangle definitions, shape (num_triangles, 3).
             - triangle_to_grid_map (ndarray): Map from triangle index to grid cell (iy, ix).
    """

    if r_vertices.shape != z_vertices.shape or r_vertices.ndim != 3:
        raise ValueError("r_vertices and z_vertices must be 3D arrays of the same shape (4, ny, nx).")

    if r_vertices.shape[-1] == 4:
        r_vertices = r_vertices.transpose(2, 0, 1)
        z_vertices = z_vertices.transpose(2, 0, 1)

    _, ny, nx = r_vertices.shape
    ng = ny * nx

    # --- Calculate Cell Centers ---
    center_r = np.mean(r_vertices, axis=0).ravel()
    center_z = np.mean(z_vertices, axis=0).ravel()

    # --- Unique vertices ---
    # Append cell centers to the raw vertices
    verts = np.column_stack((
        np.concatenate([r_vertices.ravel(), center_r]),
        np.concatenate([z_vertices.ravel(), center_z])
    ))
    vertex_coords, inv = np.unique(verts, axis=0, return_inverse=True)

    # --- Triangles (4 per cell) ---
    q0 = inv[0*ng:1*ng]
    q3 = inv[1*ng:2*ng]
    q1 = inv[2*ng:3*ng]
    q2 = inv[3*ng:4*ng]
    qc = inv[4*ng:5*ng] # The cell centers

    triangles = np.empty((4 * ng, 3), dtype=np.int32)
    # T0 (Bottom)
    triangles[0::4, 0] = q0
    triangles[0::4, 1] = q1
    triangles[0::4, 2] = qc
    # T1 (Right)
    triangles[1::4, 0] = q1
    triangles[1::4, 1] = q2
    triangles[1::4, 2] = qc
    # T2 (Top)
    triangles[2::4, 0] = q2
    triangles[2::4, 1] = q3
    triangles[2::4, 2] = qc
    # T3 (Left)
    triangles[3::4, 0] = q3
    triangles[3::4, 1] = q0
    triangles[3::4, 2] = qc

    # --- Triangle -> (iy, ix) mapping ---
    iy = np.repeat(np.arange(ny, dtype=np.int32), nx)
    ix = np.tile(np.arange(nx, dtype=np.int32), ny)

    tri_map = np.empty((4 * ng, 2), dtype=np.int32)
    for i in range(4):
        tri_map[i::4, 0] = iy
        tri_map[i::4, 1] = ix

    # --- Quadrangles and Quad Map ---
    quadrangles = np.column_stack((q0, q1, q2, q3))
    quad_map = np.column_stack((iy, ix))

    return vertex_coords, triangles, tri_map, quadrangles, quad_map
