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
    return data[:1280, 0]

def con_fun(x, *a):
    return a[0]

# z-range groups to compare
z_groups = {
    # "non": "0.0000000.0000000.000000",
    "0.00 GeV": "3.2000000.0000000.000000",
    "0.05 GeV": "3.2000000.1000000.000000",
    "0.10 GeV": "3.2000000.2000000.000000",
    "0.20 GeV": "3.2000000.4000000.000000",
    "0.30 GeV": "3.2000000.6000000.000000",
    "0.40 GeV": "3.2000000.8000000.000000",
    "0.50 GeV": "3.2000001.0000000.000000",
    "0.60 GeV": "3.2000001.2000000.000000",
    # "0.0 GeV": "2.4000000.0000000.000000",
    # "0.1 GeV": "2.4000000.2000000.000000",
    # "0.2 GeV": "2.4000000.4000000.000000",
    # "0.3 GeV": "2.4000000.6000000.000000",
    # "0.4 GeV": "2.4000000.8000000.000000",
}

results = {}
corrss = []
fittings = []

for group_name, ztag in z_groups.items():
    # Restrict to files starting with "correlator-15-15"
    files = sorted(glob.glob(f"mom_smear/2pt_data/correlator-15-15-0.136000-0.136000-400-*{ztag}.dat"))

    corrs = []
    for f in files:
        c = load_corr(f)
        corrs.append(c)
    
    corrs = np.array(corrs)[0]
    corrs = corrs.reshape((20,64))
    corrss.append(corrs)
    avg = np.mean(corrs, axis=0)
    err = tb.Bootstrap(corrs, 100)
    results[group_name] = (avg, err)

# Plot the averaged correlators
plt.figure(figsize=(8, 6))

shift=0
# for name, (avg, err) in results.items():
#     plt.errorbar(
#         np.arange(len(avg)-1)+0.1*shift,
#         tb.Effectmass_ln(avg),
#         yerr=tb.Bootstrap_erro(tb.Effectmass_ln(err.T),1),
#         fmt='o',
#         ms=2,
#         label=name,
#         alpha=0.5
#     )
#     # fit = tb.Fit_cov_AIC(con_fun, np.arange(len(avg)-1)[:8], tb.Effectmass_ln(avg)[:8], tb.Effectmass_ln(err.T)[:8,:],min_subset_size=4)
#     # fittings.append(fit)
#     # plt.fill_between(np.arange(len(avg)-1), fit.res[0] - tb.Bootstrap_erro(fit.boots_res[:,0]), fit.res[0] + tb.Bootstrap_erro(fit.boots_res[:,0]), alpha=0.3, color=f"C{shift}")
#     shift+=1
# shift=0.0
for name, (avg, err) in results.items():
    plt.errorbar(
        np.arange(len(avg))+shift,
        avg,
        yerr=tb.Bootstrap_erro(err),
        fmt='o',
        ms=3,
        label=name
    )
    shift+=0.1

plt.legend()
plt.xlabel("t")
plt.ylabel("C(t)")
plt.title("Correlator comparison (p=4,0,0 {2.0GeV})") #effective mass 
plt.show()
