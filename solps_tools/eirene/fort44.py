import re
import os
import numpy as np

def load_fort44_data(filepath, debug=False):
    """
    Parses a SOLPS EIRENE fort.44 file.
    Only supports post-2016 labelled block format.

    :param str filepath: Path to the fort.44 file.
    :param bool debug: If True, print debugging information.
    :return: A dictionary containing the parsed data.
    """
    if not os.path.isfile(filepath):
        if debug:
            print(f"Warning: fort.44 file not found at {filepath}")
        return None

    with open(filepath, 'r') as f:
        # Read header
        line = f.readline().split()
        if not line:
            return None
        
        nx = int(line[0])
        ny = int(line[1])
        version = int(line[2])
        
        if debug:
            print(f"File: {filepath}")
            print(f"nx: {nx}, ny: {ny}, version: {version}")

        # Read Species numbers
        line = f.readline().split()
        na = int(line[0])  # atoms
        nm = int(line[1])  # molecules
        ni = int(line[2])  # ions
        ns = na + nm + ni
        
        # Read Species labels
        species_labels = []
        for _ in range(ns):
            species_labels.append(f.readline().strip())
        
        data = {
            'nx': nx,
            'ny': ny,
            'na': na,
            'nm': nm,
            'ni': ni,
            'species_labels': species_labels
        }
        
        # Read blocks
        while True:
            header = f.readline()
            if not header:
                break
            if header == "\n":
                continue
                
            # Remove whitespace in indexed labels like "( 1)"
            header = re.sub(r"\(\s+(\d+)\)", r"(\1)", header)
            parts = header.split()
            
            if len(parts) == 3:
                # extra_dims: nlim, nsts, nstra
                data['extra_dims'] = np.array(parts, dtype=int)
                continue
                
            if len(parts) < 4 or " ".join(parts[:3]) != "*eirene data field":
                continue
                
            name = parts[3].lower()
            
            # Find npoints - it's usually the last or second to last integer
            npoints = 0
            for p in reversed(parts):
                try:
                    npoints = int(p)
                    break
                except ValueError:
                    continue
            
            if npoints == 0:
                continue

            block_data = []
            while len(block_data) < npoints:

                file_pos = f.tell()
                line = f.readline()
                if not line:
                    break
                
                if line.startswith("*eirene"):
                    # Missing data bug handling
                    block_data.append(0.0)
                    f.seek(file_pos)
                    break
                
                # Check if it's numeric
                line_parts = line.split()
                try:
                    float(line_parts[0])
                    block_data.extend(line_parts)
                except (ValueError, IndexError):
                    continue
            
            block_array = np.array(block_data, dtype=np.float64)
            
            # Reshape if it matches EIRENE grid
            if npoints % (nx * ny) == 0:
                n_species = npoints // (nx * ny)
                if n_species > 1:
                    block_array = block_array.reshape((n_species, ny, nx))
                else:
                    block_array = block_array.reshape((ny, nx))
            
            data[name] = block_array
            
    return data
