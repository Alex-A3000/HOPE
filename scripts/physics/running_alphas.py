# -*- coding: utf-8 -*-
"""
Created on Thu Jul 17 04:22:52 2025

@author: s9503
"""

import numpy as np
from scipy.optimize import root_scalar

# 3-loop beta coefficients in MSbar scheme
def beta_coeffs(nf):
    beta0 = 11 - 2/3 * nf
    beta1 = 102 - 38/3 * nf
    beta2 = 2857/2 - 5033/18 * nf + 325/54 * nf**2
    return beta0, beta1, beta2

# NNLO alpha_s(mu) given Lambda_QCD
def alpha_s(mu, Lambda, nf):
    beta0, beta1, beta2 = beta_coeffs(nf)
    L = np.log(mu**2 / Lambda**2)
    logL = np.log(L)
    term1 = 1
    term2 = -(beta1 / beta0**2) * logL / L
    term3 = (1 / (beta0**2 * L**2)) * ((beta1 / beta0)**2 * (logL**2 - logL - 1) + beta2 / beta0)
    return (4 * np.pi / (beta0 * L)) * (term1 + term2)

# Invert alpha_s(mu) to find Lambda for a given alpha_ref
def find_Lambda(alpha_ref, mu_ref, nf):
    def objective(Lambda):
        return alpha_s(mu_ref, Lambda, nf) - alpha_ref
    sol = root_scalar(objective, bracket=[0.01, 1.0], method='bisect')
    return sol.root

def match_alpha_down(alpha_high, nf_high, nf_low):
    nf = nf_low  # flavor after decoupling
    a = alpha_high / np.pi
    c2 = 11 / 72
    c3 = 564731/124416 - (82043/27648)*np.pi**(-1)*1.202057 - 2633/31104 * nf  
    return alpha_high * (1 + c2 * a**2 + c3 * a**3)

# === Run from MZ down to 2 GeV with threshold matching ===
alpha_MZ = 0.1179  # PDG world average
MZ = 91.1876       # Z boson mass in GeV
nf_5 = 5

# Step 1: find Lambda_5 from alpha_s(MZ)
Lambda_5 = find_Lambda(alpha_MZ, MZ, nf_5)

# Step 2: run down to m_b = 4.18 GeV with nf=5
mb = 4.18
alpha_mb_5f = alpha_s(mb, Lambda_5, nf_5)

# Step 3: match to nf=4 at mb
alpha_mb_4f = match_alpha_down(alpha_mb_5f, 5, 4)

# Step 4: find Lambda_4 from matched alpha_s at mb
Lambda_4 = find_Lambda(alpha_mb_4f, mb, 4)

# Step 5: run down to 2 GeV with nf=4
alpha_2GeV = alpha_s(2.0, Lambda_4, 4)

info_label = (
    rf"$\alpha_s(MZ={MZ:.2f}GeV, n_f=5) = {alpha_MZ:.3f}$" + "\n" +
    rf"$\Lambda_5 = {Lambda_5:.3f}$ GeV" + "\n" +
    rf"$\alpha_s(m_b, n_f=5) = {alpha_mb_5f:.5f}$" + "\n" +
    rf"$\alpha_s(m_b, n_f=4) = {alpha_mb_4f:.5f}$" + "\n" +
    rf"$\Lambda_4 = {Lambda_4:.3f}$ GeV" + "\n" +
    rf"$\alpha_s(2\,\mathrm{{GeV}}, n_f=4) = {alpha_2GeV:.3f}$"
)

import matplotlib.pyplot as plt

# Construct piecewise running: nf = 5 above mb, nf = 4 below
mu_vals_high = np.logspace(np.log10(MZ), np.log10(mb), 200)
mu_vals_low = np.logspace(np.log10(mb), np.log10(1), 200)

alpha_vals_high = [alpha_s(mu, Lambda_5, 5) for mu in mu_vals_high]
alpha_vals_low = [alpha_s(mu, Lambda_4, 4) for mu in mu_vals_low]

# Combine for plotting
mu_all = np.concatenate([mu_vals_high, mu_vals_low])
alpha_all = np.concatenate([alpha_vals_high, alpha_vals_low])

# Plot
plt.rcParams.update({
    "font.size": 18,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 16,
    "ytick.labelsize": 14,
    "legend.fontsize": 16,
    "figure.titlesize": 20
})
plt.figure(figsize=(9, 6))
plt.plot(mu_all, alpha_all, label=r'$\alpha_s(\mu)$ (NLO) ', color='blue')
plt.axvline(mb, color='gray', linestyle='--', label=r'$m_b$ ' + f"{mb}" + r'$\mathrm{GeV}$')
plt.axhline(alpha_2GeV, color='red', linestyle=':', label=r'$\alpha_s(2\,\mathrm{GeV}) \approx$' + f"{alpha_2GeV:.3f}")
plt.text(0.02, 0.35, info_label, transform=plt.gca().transAxes,
         fontsize=14, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.xscale('log')
plt.xlabel(r'$\mu$ [GeV]')
plt.ylabel(r'$\alpha_s(\mu)$')
plt.title(r'Running of $\alpha_s(\mu)$')
plt.grid(True, which='both', linestyle=':')
plt.legend(loc=1)
plt.tight_layout()
plt.show()
