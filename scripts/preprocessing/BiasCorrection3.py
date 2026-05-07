# -*- coding: utf-8 -*-
"""
Created on Wed Aug 13 15:04:01 2025

@author: s9503
"""

import numpy as np
import matplotlib.pyplot as plt
import function_kaon as tb


def Bias_Correction(data_bias_L,data_bias_S,data_true,A): 
    return A*data_bias_L + data_true - A*data_bias_S

def Bias_Correction_Matrix(data_bias_L,data_bias_S,data_true,A): 
    Data_bias_L = data_bias_L.T
    Data_bias_S = data_bias_S.T
    Data_true = data_true.T
    return A @ Data_bias_L + Data_true - A @ Data_bias_S

def covariance(A, B):
    A = np.asarray(A)
    B = np.asarray(B)
    mean_A = np.mean(A,0)
    mean_B = np.mean(B,0)
    return np.mean((A - mean_A) * (B - mean_B),0)

def covarianceB(A, B):
    A = np.asarray(A)
    B = np.asarray(B)
    mean_A = np.mean(A,0)
    mean_B = np.mean(B,0)
    return (A - mean_A) * (B - mean_B)

def covariance_Matrix(A, B):
    A = np.asarray(A)
    B = np.asarray(B)
    Lt = A.shape[1]
    Matrix = np.zeros((Lt, Lt))
    for i in range(Lt):
        for j in range(Lt):
            Matrix[j,i] = covariance(A[:,i], B[:,j])
    return Matrix

def compute_optimal_A(O1,O1_bar,O2):
    #O1 bias O1_bar average source 
    O1 = np.asarray(O1)
    O2 = np.asarray(O2)
    delta = O1 - O1_bar
    return (covariance(delta, delta) / covariance(O2, delta))**-1

def compute_optimal_Matrix(data_bias_L,data_bias_S,data_true):
    Delta = data_bias_L - data_bias_S
    cov_matrix_A = covariance_Matrix(Delta, data_true)   
    cov_matrix_B = covariance_Matrix(Delta, Delta)
    res = np.linalg.solve(cov_matrix_B.T, cov_matrix_A.T).T
    # plt.figure(figsize=(5,5))
    # plt.imshow(cov_matrix_A - res @ cov_matrix_B, cmap="viridis", interpolation="nearest")
    #x, residuals, rank, s = np.linalg.lstsq(cov_matrix_B.T, cov_matrix_A.T, rcond=None)
    return -1*res
    
    

List = [
    ["B451", 500, 0.136981, 0.136409, 64,  [10, 12, 14, 16], 0.075, 32],
    ["B452", 400, 0.137045, 0.136378, 64,  [4, 6, 8, 10, 12, 14, 16], 0.075, 32],
    ["N450", 280, 0.137099, 0.136353, 128, [10, 12, 14, 16], 0.075, 48],
    ["N304", 420, 0.137079, 0.136665, 128, [15, 18, 21, 24], 0.049, 48],
    ["N305", 250, 0.137025, 0.136676, 128, [15, 18, 21, 24], 0.049, 48],
]

fminv_to_GEV = 1/5.068
i = 1
latt_space = List[i][6]
Lx = List[i][7]
conf_name = List[i][0]
Lt = List[i][4]
Nconf = List[i][1]
kappa_l = str(List[i][2])
kappa_s = str(List[i][3])
tau_es = np.array(List[i][5])
kappa_hs = ["0.104000","0.115000","0.124500"]
kaon = ["l-s","s-l"]
gamma_k = ["15","7"]

p1 = [0, 0, 1]
p2 = [1, 0,-1]
Boot = tb.Bootstrap
Berr = tb.Bootstrap_erro

t_space = np.linspace(0,Lt-1,Lt)
# === Load data ===
dirs = ["all-source-combined", "one-source-combined", "others-source-combined"]
labels = ["All 32", "One source only", "Remaining 31 avg"]
srcs = ["1","2","3","5","15"]
three_pt_data = np.zeros((len(dirs)
                         ,len(gamma_k)
                         ,len(tau_es)
                         ,len(kappa_hs)
                         ,len(kaon)
                         ,2 # swape pe pm
                         ,Nconf
                         ,Lt
                         ,2))

Bias = []
Bias_matrix = []
Bias_B = []
Bias_matrix_B = []

fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
plt.rcParams.update({"text.usetex": False})
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title("Source-Dependent Bias Correction Analysis")

for n, src in enumerate(srcs):
    for i_d, d in enumerate(dirs):
        for i_kh, kappa_h in enumerate(kappa_hs):
            for i_te, tau_e in enumerate(tau_es):
                for i_gk, g_k in enumerate(gamma_k):
                    for i_sl, sl in enumerate(kaon):
                        for swap in range(2):
                            if swap == 0:
                                p_e = p1
                                p_m = p2
                            if swap == 1:
                                p_e = p2
                                p_m = p1
                            
                            filename = (f"3pt_correlator-kl-{kappa_l}-ks-{kappa_s}-{sl}-kh-{kappa_h}-"
                                        f"{g_k}-tau_e-{tau_e}-ge-14-gm-13-pe-{p_e[0]}{p_e[1]}{p_e[2]}-pm-{p_m[0]}{p_m[1]}{p_m[2]}.dat")
                            path = f"{conf_name}-bias"+src+f"/{d}/{filename}"
                            data = np.loadtxt(path)
                            data = tb.Cut_conf(data, Lt) 
                            three_pt_data[i_d,i_gk,i_te,i_kh,i_sl,swap] = data
    
    i_gk,i_te,i_sl,swap = 0,-1,0,1
    
    data_A_s = three_pt_data[1,i_gk,i_te,1,i_sl,swap,:,:,1]
    data_A_l = three_pt_data[2,i_gk,i_te,1,i_sl,swap,:,:,1]
    data_B_s = three_pt_data[1,i_gk,i_te,1,i_sl,swap,:,:,1]
    data_B = three_pt_data[0,i_gk,i_te,1,i_sl,swap,:,:,1]
    
    AB = compute_optimal_A(data_A_s, data_A_l, data_B_s)
    data_B_bias = Bias_Correction(data_A_l, data_A_s, data_B_s, AB)
    
    OptMatrix = compute_optimal_Matrix(data_A_l, data_A_s, data_B_s)
    data_B_bias_matrix = Bias_Correction_Matrix(data_A_l, data_A_s, data_B_s, OptMatrix).T
    
    Bias.append(covariance(data_B_bias, data_B_bias))
    Bias_matrix.append(covariance(data_B_bias_matrix, data_B_bias_matrix))
    Bias_B.append(Berr(Boot(covarianceB(data_B_bias, data_B_bias),4)))
    Bias_matrix_B.append(Berr(Boot(covarianceB(data_B_bias_matrix, data_B_bias_matrix),4)))
    
    # if n == 0:        
    #     ax.hist(Boot(data_B,4)[:,11], 50, label="#src: 32", alpha=0.3)
    #     ax.errorbar(np.mean(data_B[:,11]), 80, xerr=Berr(Boot(data_B,4))[11], fmt='k.', alpha=1., color='C0')
    #     ax.hist(Boot(data_B_s,4)[:,11], 50, label="#src: 1",  alpha=0.3)
    #     ax.errorbar(np.mean(data_B_s[:,11]), 85, xerr=Berr(Boot(data_B_s,4))[11], fmt='k.', alpha=1., color='C1')
    # ax.hist(Boot(data_B_bias,4)[:,11], 50, label=f"BiasCorrection #src: {src}",  alpha=0.3)
    # ax.errorbar(np.mean(data_B_bias[:,11]), 90, xerr=Berr(Boot(data_B_bias,4))[11], fmt='k.', alpha=1., color='C2')
    # ax.hist(Boot(data_B_bias_matrix,4)[:,11], 50, label=f"BiasCorrection Matrix #src: {src}",  alpha=0.3)
    # ax.errorbar(np.mean(data_B_bias_matrix[:,11]), 95, xerr=Berr(Boot(data_B_bias_matrix,4))[11], fmt='k.', alpha=1., color='C3')
    if n == 0:        
        ax.errorbar(t_space, np.mean(data_B,0),
                Berr(Boot(data_B,4)),
                linestyle='', marker='s', ms=4, label="#src: 32")
        ax.errorbar(t_space + 0.05, np.mean(data_B_s,0),
                Berr(Boot(data_B_s,4)),
                linestyle='', marker='x', ms=4, label="#src: 1")
    ax.errorbar(t_space + 0.1 + 0.05*n, np.mean(data_B_bias,0),
                Berr(Boot(data_B_bias,4)),
                linestyle='', marker='o', ms=4, label=f"BiasCorrection #src: {src}")
    ax.errorbar(t_space + 0.1 + 0.025 + 0.05*n, np.mean(data_B_bias_matrix,0),
                Berr(Boot(data_B_bias_matrix,4)),
                linestyle='', marker='o', ms=4, label=f"BiasCorrection Matrix #src: {src}")

ax.legend()
plt.ylabel('3pt corr')
plt.xlabel('tau_m')
plt.show()

#%%

for tau in range(0,63):
    fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
    plt.rcParams.update({"text.usetex": False})
    plt.grid(color='gray', linestyle='--', linewidth=1)
    plt.title(f"Source-Dependent Bias Correction Analysis, tau_m={tau}")
    ax.errorbar([1,2,3,5,15],np.array(Bias).T[tau],np.array(Bias_B).T[tau],color='r',marker='o', ms=4,label='BiasCorrection (diff #Sources)')
    ax.errorbar([1,2,3,5,15],np.array(Bias_matrix).T[tau],np.array(Bias_B).T[tau],color='b',marker='o', ms=4,label='BiasCorrectionMatrix (diff #Sources)')
    mean = np.array(2*[covariance(data_B[:,tau], data_B[:,tau])])
    err = np.array(2*[Berr(Boot(covarianceB(data_B[:,tau], data_B[:,tau]),4))])
    ax.fill_between([0,15], mean - err, mean + err, color='g', linestyle='-', label="#src 32 (without BiasCorrection)",alpha=0.2)
    ax.legend()
    plt.ylabel('Var')
    plt.xlabel('#src')
    plt.show()
#%%
import pandas as pd
import seaborn as sns

def create_correlation_matrix(data_array: np.ndarray) -> pd.DataFrame:
    # Check if the input is a NumPy array to ensure compatibility
    if not isinstance(data_array, np.ndarray):
        print("Error: Input is not a NumPy array. Please provide a NumPy array.")
        return pd.DataFrame()
    df = pd.DataFrame(data_array)
    correlation_matrix = df.corr()
    return correlation_matrix

corr_matrix = create_correlation_matrix(data_B)
corr_matrixA = create_correlation_matrix(data_B_bias)
corr_matrixB = create_correlation_matrix(data_B_bias_matrix)

ratioA = (corr_matrixA - corr_matrix)/corr_matrix
ratioB = (corr_matrixB - corr_matrix)/corr_matrix
ratioC = (corr_matrixB - corr_matrixA)/corr_matrixA

# Plotting the three matrices for comparison.
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
fig.suptitle('Comparison of Three Correlation Matrices', fontsize=16)

# Plot the first matrix
sns.heatmap(corr_matrix, cmap='coolwarm', linewidths=.5, ax=axes[0])
axes[0].set_title('Orin data')
axes[0].set_aspect('equal', adjustable='box')

# Plot the second matrix
sns.heatmap(corr_matrixA, cmap='coolwarm', linewidths=.5, ax=axes[1])
axes[1].set_title('bias correc')
axes[1].set_aspect('equal', adjustable='box')

# Plot the third matrix
sns.heatmap(corr_matrixB, cmap='coolwarm', linewidths=.5, ax=axes[2])
axes[2].set_title('bias correc matrix')
axes[2].set_aspect('equal', adjustable='box')

# Adjust layout to prevent titles from overlapping
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
# plt.savefig('correlation_matrices_comparison.png')
# print("Comparison plot saved as 'correlation_matrices_comparison.png'")