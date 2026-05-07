# -*- coding: utf-8 -*-
"""
Created on Wed Sep 17 06:47:27 2025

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

src = '1'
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
#%%
kappa_h = "0.124500"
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
                
                data_A_s = three_pt_data[1,i_gk,i_te,1,i_sl,swap,:,:,1]
                data_A_l = three_pt_data[2,i_gk,i_te,1,i_sl,swap,:,:,1]
                data_B_s = three_pt_data[1,i_gk,i_te,-1,i_sl,swap,:,:,1]
                data_B = three_pt_data[0,i_gk,i_te,-1,i_sl,swap,:,:,1]
                
                AB = compute_optimal_A(data_A_s, data_A_l, data_B_s)
                data_B_bias = Bias_Correction(data_A_l, data_A_s, data_B_s, AB)
                np.savetxt("B452-B/"+filename,np.reshape(data_B_bias,(-1,1)))
                OptMatrix = compute_optimal_Matrix(data_A_l, data_A_s, data_B_s)
                
                data_B_bias_matrix = Bias_Correction_Matrix(data_A_l, data_A_s, data_B_s, OptMatrix).T
                np.savetxt("B452-M/"+filename,np.reshape(data_B_bias_matrix,(-1,1)))
