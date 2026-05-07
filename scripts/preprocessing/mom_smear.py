# -*- coding: utf-8 -*-
"""
Created on Fri Nov 21 08:31:55 2025

@author: s9503
"""

import numpy as np
import glob
import matplotlib.pyplot as plt
import function_kaon as tb

def load_corr(filename):
    """
    Load correlator file (64 x 2) and return the real part only.
    The imaginary part is ignored.
    """
    data = np.loadtxt(filename)
    return data[:64, 0]

# z-range groups to compare
z_groups = {
    "0-0": "z-0.000000-0.000000",
    "0.7-0.7": "z-0.700000-0.700000",
    "0.8-0.7": "z-0.800000-0.700000",
    "0.8-0.8": "z-0.800000-0.800000",
}

results = {}
corrss = []

for group_name, ztag in z_groups.items():
    # Restrict to files starting with "correlator-15-15"
    files = sorted(glob.glob(f"mom_smear/correlator-15-15-0.136000-0.136000-300-*{ztag}.dat"))

    corrs = []
    for f in files:
        c = load_corr(f)
        corrs.append(c)
    
    corrs = np.array(corrs)
    corrss.append(corrs)
    avg = np.mean(corrs, axis=0)
    err = tb.Bootstrap(corrs, 10)
    results[group_name] = (avg, err)

# Plot the averaged correlators
plt.figure(figsize=(8, 6))

shift=0.0
for name, (avg, err) in results.items():
    plt.errorbar(
        np.arange(len(avg)-1)+shift,
        tb.Effectmass_ln(avg),
        yerr=tb.Bootstrap_erro(tb.Effectmass_ln(err.T),1),
        fmt='o',
        ms=2,
        label=name,
        alpha=0.5
    )
    shift+=0.2

# shift=0.0
# for name, (avg, err) in results.items():
#     plt.errorbar(
#         np.arange(len(avg))+shift,
#         avg,
#         yerr=tb.Bootstrap_erro(err),
#         fmt='o',
#         ms=3,
#         label=name
#     )
#     shift+=0.25

plt.legend()
plt.xlabel("t")
plt.ylabel("C(t)")
plt.title("Correlator comparison (effective mass, p=3,0,0)")
plt.show()
