import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from solps_tools.b2.parse_b2_block_file import load_b2_data
from solps_tools.eirene.fort44 import load_fort44_data
from solps_tools.mesh_geometry import process_mesh
import numpy as np
import scipy.io as sio
import solps_tools.tools as tools

def diagnose_nd(mat_file, b2_mesh, b2_state, fort44):
    mat_data = sio.loadmat(mat_file)
    nd_mat = mat_data['nD']
    
    ds = tools.load_solps_data(b2_mesh, b2_state, fort44_file=fort44)
    eirene = load_fort44_data(fort44)
    
    # Check max locations
    ne_mat_stripped = mat_data['ne'][1:-1, 1:-1]
    print(f"MAT ne max: {ne_mat_stripped.max():.2e} at {np.unravel_index(np.argmax(ne_mat_stripped), ne_mat_stripped.shape)}")
    print(f"Direct ne max: {ds.ne.max():.2e} at {np.unravel_index(np.argmax(ds.ne.values), ds.ne.shape)}")
    
    print(f"MAT nD max: {nd_mat.max():.2e} at {np.unravel_index(np.argmax(nd_mat), nd_mat.shape)}")
    
    dab2 = eirene['dab2']
    for i in range(dab2.shape[0]):
        d = dab2[i]
        print(f"EIRENE species {i} max: {d.max():.2e} at {np.unravel_index(np.argmax(d), d.shape)}")

        
    dmb2 = eirene['dmb2']
    print(f"EIRENE dmb2 max: {dmb2.max():.2e} at {np.unravel_index(np.argmax(dmb2), dmb2.shape)}")

if __name__ == "__main__":
    diagnose_nd('SPARC_V2y_10MW_run_03_0.mat', 'example/b2fgmtry', 'example/b2fstate', 'example/fort.44')
