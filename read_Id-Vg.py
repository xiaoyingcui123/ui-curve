import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import re

def parse_list(s):
    if isinstance(s, str):
        # Handle 'nan' in the string representation of lists
        s = s.replace('nan', 'np.nan')
        if ',' not in s:
            clean_s = s.strip('[]').replace('\n', ' ')
            clean_s = re.sub(r'\s+', ',', clean_s.strip())
            s = '[' + clean_s + ']'
        try:
            return eval(s)
        except Exception:
            return []
    elif isinstance(s, list):
        return s
    return []

def main():
    # Ensure working directory is correct
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # Find all xlsx files in the directory
    xlsx_files = [f for f in glob.glob('*.xlsx') if not f.startswith('~$')]
    
    # Setup figure and axes
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    
    # Adjust layout to make room for bottom legend
    plt.subplots_adjust(bottom=0.25, wspace=0.05)
    
    # Use a colormap with enough colors for all materials
    cmap = plt.get_cmap('tab20')
    colors = cmap(np.linspace(0, 1, len(xlsx_files)))
    
    materials = []
    
    for idx, file in enumerate(xlsx_files):
        # Extract material name from file name
        material_name = file.replace('_DGFET.xlsx', '').replace('.xlsx', '')
        materials.append(material_name)
        
        try:
            df = pd.read_excel(file)
        except Exception as e:
            print(f"Error reading {file}: {e}")
            continue
            
        color = colors[idx]
        
        if 'Vg' not in df.columns or 'current' not in df.columns or 'type' not in df.columns:
            print(f"Missing essential columns in {file}")
            continue
            
        # Process each row (each curve)
        for index, row in df.iterrows():
            vg = parse_list(row['Vg'])
            current = parse_list(row['current'])
            dev_type = row['type']
            
            if not vg or not current:
                continue
                
            # Filter out NaN values for plotting
            valid_pairs = [(v, i) for v, i in zip(vg, current) if not np.isnan(v) and not np.isnan(i)]
            if not valid_pairs:
                continue
                
            # Sort by Vg to ensure line connects points in order
            sorted_pairs = sorted(valid_pairs)
            vg_sorted = [p[0] for p in sorted_pairs]
            i_sorted = [p[1] for p in sorted_pairs]
            
            # Identify n-type or p-type and plot
            if isinstance(dev_type, str):
                dev_type_lower = dev_type.lower()
                if 'n' in dev_type_lower:
                    ax1.plot(vg_sorted, i_sorted, marker='o', linestyle='-', color=color, markersize=3, alpha=0.7, linewidth=1)
                elif 'p' in dev_type_lower:
                    ax2.plot(vg_sorted, i_sorted, marker='o', linestyle='-', color=color, markersize=3, alpha=0.7, linewidth=1)
                    
    # Styling ax1 (n-type)
    ax1.set_yscale('log')
    ax1.set_ylabel(r'$I_{ds}$ ($\mu$A/$\mu$m)', fontsize=14)
    ax1.set_xlabel(r'$V_{gs}$ (V)', fontsize=14)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.text(0.05, 0.95, 'n-type', transform=ax1.transAxes, fontsize=16, fontstyle='italic', verticalalignment='top')
    ax1.set_title('(a)', loc='left', fontsize=14)
    
    # Styling ax2 (p-type)
    ax2.set_yscale('log')
    ax2.set_xlabel(r'$V_{gs}$ (V)', fontsize=14)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.text(0.95, 0.95, 'p-type', transform=ax2.transAxes, fontsize=16, fontstyle='italic', verticalalignment='top', horizontalalignment='right')
    ax2.set_title('(b)', loc='left', fontsize=14)
    
    # Create custom legend at the bottom
    custom_lines = [Line2D([0], [0], color=colors[i], marker='o', linestyle='-', markersize=4) for i in range(len(xlsx_files))]
    fig.legend(custom_lines, materials, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.02), fontsize=10, frameon=True)
    
    # Save the figure
    plt.savefig('Id_Vg_plot.png', dpi=300, bbox_inches='tight')
    print("Plot saved as Id_Vg_plot.png")
    plt.show()

if __name__ == '__main__':
    main()
