import numpy as np
import re

def load_b2_data(filepath, variable_names=None, debug=False):
    """
    Parses a SOLPS B2 file (like b2fgmtry or b2fstate) and extracts
    specified variables.

    :param str filepath: Path to the B2 file.
    :param list variable_names: A list of variable names to extract. If None, all are extracted.
    :param bool debug: If True, print debugging information.
    :return: A dictionary where keys are the variable names and values are
             the corresponding data as numpy arrays.
    """
    
    if variable_names is not None:
        variable_names = [v.lower() for v in variable_names]

    with open(filepath, 'r') as f:
        # Read header
        version = f.readline().strip()
        f.readline()  # Skip '*cf:...' for dimensions
        line = f.readline().split()
        if not line:
            raise ValueError(f"Could not read dimensions from {filepath}")
        
        nx = int(line[0])
        ny = int(line[1])
        nxg = nx + 2
        nyg = ny + 2
        nxyg = nxg * nyg
        
        # Skip label
        f.readline() # *cf: t
        label = f.readline().strip()
        
        if debug:
            print(f"File: {filepath}")
            print(f"Version: {version}, nx: {nx}, ny: {ny}, Label: {label}")

        extracted_data = {}
        
        name = ''
        number = 0
        data = []
        
        while True:
            line = f.readline().split()
            
            # EOF check
            if not line:
                # Process last block
                if name:
                    _process_block(name, number, data, nxg, nyg, nxyg, variable_names, extracted_data, debug)
                break
                
            if line[0] == '*cf:':
                # Process previous block
                if name:
                    _process_block(name, number, data, nxg, nyg, nxyg, variable_names, extracted_data, debug)
                
                # Start new block
                number = int(line[2])
                name = str(line[3].strip()).lower()
                data = []
            else:
                data.extend(line)
                
    return extracted_data

def _process_block(name, number, data, nxg, nyg, nxyg, variable_names, extracted_data, debug):
    if variable_names is not None and name not in variable_names:
        return

    # Convert to numpy array
    try:
        data_array = np.array(data, dtype=np.float64)
    except ValueError:
        # Fallback for non-numeric data if any
        data_array = np.array(data)

    # Reshape based on size
    if number > nxyg and (number % nxyg == 0):
        data_array = data_array.reshape((number // nxyg, nyg, nxg))
        # Strip guard cells
        extracted_data[name] = data_array[:, 1:-1, 1:-1]
    elif number == nxyg:
        data_array = data_array.reshape((nyg, nxg))
        # Strip guard cells
        extracted_data[name] = data_array[1:-1, 1:-1]
    else:
        # Sim info or other 1D data
        extracted_data[name] = data_array
    
    if debug:
        print(f"  Loaded {name}: shape {extracted_data[name].shape}")
