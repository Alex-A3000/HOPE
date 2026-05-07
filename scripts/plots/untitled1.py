# -*- coding: utf-8 -*-
"""
Created on Tue Oct 28 16:34:57 2025

@author: s9503
"""

# Replot with larger boxes for clearer text and better spacing

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, ConnectionPatch

fig, ax = plt.subplots(figsize=(11, 8))
ax.set_xlim(0, 14)
ax.set_ylim(0, 8)
ax.axis('off')

def add_box(x, y, w, h, text, fc='white', ec='black', lw=2, text_color='#1f4e8c', fontsize=16):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.02,rounding_size=0.06",
                         linewidth=lw, edgecolor=ec, facecolor=fc)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', color=text_color, fontsize=fontsize)
    return box

def connect(box1, box2):
    x1 = box1.get_x() + box1.get_width()/2
    y1 = box1.get_y()
    x2 = box2.get_x() + box2.get_width()/2
    y2 = box2.get_y() + box2.get_height()
    con = ConnectionPatch((x1, y1), (x2, y2), "data", "data", arrowstyle='-|>', mutation_scale=18, lw=2, color='black')
    ax.add_patch(con)

# Top node
top = add_box(4, 6.5, 4, 1.2, r"Hadronic tensor", fontsize=20)

# Second layer
even = add_box(1.0, 4.5, 4, 1.2, r"Even moments", fontsize=18)
odd  = add_box(7.0, 4.5, 4, 1.2, r"Odd moments", fontsize=18)
connect(top, even)
connect(top, odd)

# Third layer: Even Re/Im
even_re = add_box(0.8, 2.5, 2.4, 1.1, "Real part\n(Re)", fontsize=16)
even_im = add_box(3.8, 2.5, 2.4, 1.1, "Imag part\n(Im)", fontsize=16)
connect(even, even_re)
connect(even, even_im)

# Third layer: Odd Re/Im
odd_re = add_box(6.8, 2.5, 2.4, 1.1, "Real part\n(Re)", fontsize=16)
odd_im = add_box(9.8, 2.5, 2.4, 1.1, "Imag part\n(Im)", fontsize=16)
connect(odd, odd_re)
connect(odd, odd_im)

# Subtitle
ax.text(6, 1.0, "First split by Mellin moment parity → then decompose into Re / Im parts",
        ha='center', va='center', fontsize=13, color='gray')

out_path = "/mnt/data/hadronic_tensor_tree_Vpq_large.png"

out_path
