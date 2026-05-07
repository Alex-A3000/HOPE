# -*- coding: utf-8 -*-
"""
Created on Tue Sep 17 18:11:44 2024

@author: s9503
"""

import numpy as np
import matplotlib.pyplot as plt
import math

L = 4  # Lattice size (L x L x L x L)
N_STEPS = 5000  # Number of Monte Carlo steps per beta
BETAS = np.linspace(0.5, 1.5, 10)  # Range of beta values for the phase transition

# Initialize lattice of U(1) gauge fields (angles between 0 and 2*pi)
def initialize_gauge_field():
    return np.random.uniform(0, 2 * np.pi, (L, L, L, L, 4))

# Compute the local action for a specific link in the mu direction
def local_action(U, x, y, z, t, mu, beta):
    action = 0.0
    for nu in range(4):
        if nu != mu:
            # Periodic boundary conditions
            x_mu = (x + (mu == 0)) % L
            y_mu = (y + (mu == 1)) % L
            z_mu = (z + (mu == 2)) % L
            t_mu = (t + (mu == 3)) % L

            x_nu = (x + (nu == 0)) % L
            y_nu = (y + (nu == 1)) % L
            z_nu = (z + (nu == 2)) % L
            t_nu = (t + (nu == 3)) % L

            U_P = (U[x, y, z, t, mu] + U[x_mu, y_mu, z_mu, t_mu, nu] 
                   - U[x_nu, y_nu, z_nu, t_nu, mu] - U[x, y, z, t, nu])
            action += np.cos(U_P)
    return beta * action

# Perform a single Metropolis update
def metropolis_update(U, beta):
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for t in range(L):
                    for mu in range(4):
                        # Compute old action
                        S_old = local_action(U, x, y, z, t, mu, beta)
                        # Propose a new angle for the link
                        delta_theta = np.random.uniform(-np.pi, np.pi)
                        U_old = U[x, y, z, t, mu]
                        U[x, y, z, t, mu] = (U[x, y, z, t, mu] + delta_theta) % (2 * np.pi)
                        # Compute new action
                        S_new = local_action(U, x, y, z, t, mu, beta)
                        dS = S_new - S_old
                        # Metropolis acceptance criterion
                        if np.random.rand() > np.exp(-dS):
                            U[x, y, z, t, mu] = U_old  # Reject the update

# Compute the plaquette expectation value
def plaquette_expectation(U, beta):
    total_plaquette = 0.0
    num_plaquettes = 0
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for t in range(L):
                    for mu in range(4):
                        for nu in range(mu + 1, 4):
                            # Calculate plaquette
                            x_mu = (x + (mu == 0)) % L
                            y_mu = (y + (mu == 1)) % L
                            z_mu = (z + (mu == 2)) % L
                            t_mu = (t + (mu == 3)) % L
                            x_nu = (x + (nu == 0)) % L
                            y_nu = (y + (nu == 1)) % L
                            z_nu = (z + (nu == 2)) % L
                            t_nu = (t + (nu == 3)) % L

                            U_P = (U[x, y, z, t, mu] + U[x_mu, y_mu, z_mu, t_mu, nu] 
                                   - U[x_nu, y_nu, z_nu, t_nu, mu] - U[x, y, z, t, nu])
                            total_plaquette += np.cos(U_P)
                            num_plaquettes += 1
    return total_plaquette / num_plaquettes

# Run the simulation for multiple beta values
plaquette_values = []

for beta in BETAS:
    U = initialize_gauge_field()
    for step in range(N_STEPS):
        metropolis_update(U, beta)
    # Compute the plaquette expectation value after thermalization
    avg_plaquette = plaquette_expectation(U, beta)
    plaquette_values.append(avg_plaquette)
    print(f"Beta: {beta:.2f}, Plaquette: {avg_plaquette:.5f}")

# Plot the plaquette expectation value vs beta
plt.figure(figsize=(8, 6))
plt.plot(BETAS, plaquette_values, marker='o', linestyle='-', color='b')
plt.xlabel(r'$\beta$ (Inverse Coupling)')
plt.ylabel('Plaquette Expectation Value')
plt.title('Phase Transition in U(1) Lattice Gauge Theory')
plt.grid(True)
plt.show()
