import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time
import numpy as np
import sys
import os

# Robust path handling
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))

from solps_tools.solps import SOLPS

start = time.time()
print("Starting SOLPS init...")
data_dir = os.path.join(script_dir, 'data', 'example')
solps_sim = SOLPS(f"{data_dir}/b2fgmtry", f"{data_dir}/b2fstate")
print(f"SOLPS init took: {time.time() - start:.2f}s")
