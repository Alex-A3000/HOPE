# -*- coding: utf-8 -*-
"""
Created on Mon Nov 11 20:26:06 2024

@author: s9503
"""

import numpy as np
import Toolbox as tb
import matplotlib.pyplot as plt

def three_pt_file_name(kappa_l,kappa_s,s_l,k_h,g_k,tau_e,g_h,p_e,p_m,x,y,z,t):
    return ("B451/correlator-kl-"
                + kappa_l + "-ks-"
                + kappa_s + "-"
                + s_l + "-kh-"
                + k_h + "-"
                + g_k + "-"
                + "tau_e-" + str(tau_e) + "-"
                + g_h
                + "-pe-"
                + str(p_e[0])
                + str(p_e[1])
                + str(p_e[2])
                + "-pm-"
                + str(p_m[0])
                + str(p_m[1])
                + str(p_m[2])
                + "-"
                + str(x)
                + str(y)
                + str(z)
                + str(t)
                + ".dat")

def Autocorrection_Function(data,t):
    data = np.array(data)
    mean_data = np.mean(data,0)
    correlation = 0
    for i in range(data.shape[0] - t):
        correlation += (data[i] - mean_data) * (data[i + t] - mean_data)
    return correlation / (data.shape[0] - t)

def Normalize_Autocorrection_Function(data,T):
    correlation = []
    for t in range(T):
        correlation.append(Autocorrection_Function(data, t))
    return np.array(correlation) / Autocorrection_Function(data, 0)

def Autocorrection_Time(data,T):
    time = 0
    correlation_time = []
    correlation_time.append(time)
    for t in range(1,T):
        time += Autocorrection_Function(data,t)
        correlation_time.append(time)
    return 0.5 + np.array(correlation_time) / Autocorrection_Function(data, 0)

def Cut_conf(data,T):
    a = 0
    A = np.zeros((np.int64(data.shape[0]/T),T))
    for i in range(np.int64(data.shape[0]/T)):
        A[i] = data[a:a+T]
        a += T
    return A

def Binding(data,L):
    bindata = np.zeros((np.int64(data.shape[0]/L),1)).tolist()
    for l in range(np.int64(data.shape[0]/L)):
        for i_l in range(L):            
            bindata[l] += data[i_l + l*L] / L 
    return np.array(bindata)

gamma_k = ["7"]#,"15"]
gamma_h = ["ge-14-gm-13","ge-13-gm-14"]
kappa_l = "0.136981"
kappa_s = "0.136409"
kappa_h = ["0.104000"]
kaon = ["l-s","s-l"]
tau_e_max = 4
tau_e_min = 4
tau_e_sep = 2 
###
all_p = [
    [ 0, 0,-1],
    [-1, 0, 1],
    [ 1, 0, 1],
    [ 0, 1, 1],
    [ 0,-1, 1],
]
###
nx, ny, nz, nt = 2, 2, 2, 2
###
three_pt_data = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep))
                         ,len(kappa_h)
                         ,len(gamma_k)
                         ,len(gamma_h)
                         ,len(kaon)
                         ,4
                         ,2
                         ,2
                         #space time
                         ,2
                         ,2
                         ,2
                         ,4)).tolist()

###
for i_kh, k_h in enumerate(kappa_h):
    for i_te, tau_e in enumerate(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)):
        for i_gk, g_k in enumerate(gamma_k):
            for i_sl, s_l in enumerate(kaon):
                for i_gh, g_h in enumerate(gamma_h):
                    for i_inv, inv in enumerate([1,-1]):
                        p = inv*np.array(all_p)
                        p1 = p[0]
                        for i_p, p2 in enumerate(p[1:]):
                            for swap in range(2):
                                if swap == 0:
                                    p_e = p1
                                    p_m = p2
                                if swap == 1:
                                    p_e = p2
                                    p_m = p1
                                for x in range(nx):
                                    for y in range(ny):
                                        for z in range(nz):
                                            for t in range(nt):                            
                                                three_pt_data[i_te] [i_kh] [i_gk] [i_gh] [i_sl] [i_p] [i_inv] [swap] [x] [y] [z] [t] = np.loadtxt(three_pt_file_name(kappa_l,kappa_s,s_l,k_h,g_k,tau_e,g_h,p_e,p_m,x,y,z,t))
                                
i_te = 0
i_kh = 0
i_gk = 0
Lt = 64
L = 16
bindL = 6
autoL = 50
t_vals = np.arange(Lt)

for x in range(nx):
    for y in range(ny):
        for z in range(nz):                                                
            fig, axs = plt.subplots(2, 1, figsize=(14, 10))
            for t, ax in enumerate(axs.flat):
                ax.set_title(f"Correlator for x={L*x}, y={L*y}, z={L*z}, t={L*t} -bind{bindL}")
                datalist = []
                errolist = []
                for swap in range(2):
                    for i_inv, inv in enumerate([1,-1]):
                        for i_gh in range(1):
                            for i_p in range(1):
                                for i_sl in range(1):
                                    adata = three_pt_data[i_te] [i_kh] [i_gk] [swap] [swap] [i_p] [i_inv] [swap] [x] [y] [z] [t]
                                    datalist.append(-1*float(inv)*np.mean(Binding(Cut_conf(adata, Lt), bindL), 0))
                                    errolist.append(tb.Bootstrap_erro(tb.Bootstrap(Binding(Cut_conf(adata, Lt), bindL),4,0),0))
                for i in range(4):                    
                    ax.errorbar(t_vals + 0.05*i, datalist[i], yerr=errolist[i], fmt='o', capsize=4)
                ax.set_xlim(3.95, 4.2)
                ax.set_ylim(1.0e-6, 2.0e-6)
                ax.set_xlabel(r"$\tau_m$")
                ax.set_ylabel("Correlator")
                                                
            plt.tight_layout()
            plt.savefig(f"plotresult/B451/3ptcorrelatordata_souce{L*x}-{L*y}-{L*z}-bind{bindL}.png")
            plt.show()
            
for x in range(nx):
    for y in range(ny):
        for z in range(nz):                                                
            fig, axs = plt.subplots(2, 1, figsize=(14, 10))
            for t, ax in enumerate(axs.flat):
                ax.set_title(f"Correlator diff for x={L*x}, y={L*y}, z={L*z}, t={L*t} -bind{bindL}")
                datalist = []
                errolist = []
                for swap in range(1):
                    for i_gh in range(1):
                        for i_p in range(1):
                            for i_sl in range(1):
                                adata = three_pt_data[i_te] [i_kh] [i_gk] [swap] [swap] [i_p] [0] [swap] [x] [y] [z] [t]
                                adata_inv = three_pt_data[i_te] [i_kh] [i_gk] [swap] [swap] [i_p] [1] [swap] [x] [y] [z] [t]
                                datalist.append(-1*np.mean(Binding(Cut_conf(adata, Lt), bindL), 0) + -1*np.mean(Binding(Cut_conf(adata_inv, Lt), bindL), 0))
                                errolist.append(tb.Bootstrap_erro(tb.Bootstrap(Binding(Cut_conf(adata, Lt), bindL),4,0) + tb.Bootstrap(Binding(Cut_conf(adata_inv, Lt), bindL),4,0),0))                
                ax.errorbar(t_vals, datalist[0], yerr=errolist[0], fmt='-o', capsize=4)
                ax.set_xlim(1.8, 6.2)
                ax.set_ylim(-1.0e-6, 1.0e-6)
                ax.set_xlabel(r"$\tau_m$")
                ax.set_ylabel("Correlator")
                                                
            plt.tight_layout()
            plt.savefig(f"plotresult/B451/3ptcorrelatordata_diff_souce{L*x}-{L*y}-{L*z}-bind{bindL}.png")
            plt.show()
            
for x in range(nx):
    for y in range(ny):
        for z in range(nz):                                                
            fig, axs = plt.subplots(2, 1, figsize=(14, 10))
            for t, ax in enumerate(axs.flat):
                ax.set_title(f"Autocorrection for x={L*x}, y={L*y}, z={L*z}, t={L*t}")
                adata = three_pt_data[i_te] [i_kh] [i_gk] [0] [0] [0] [0] [0] [x] [y] [z] [t]
                ax.plot(Normalize_Autocorrection_Function(-1*float(inv)*Binding(Cut_conf(adata, Lt), bindL)[:,4],autoL),label="Autocorrection_Function")
                ax.plot(Autocorrection_Time(-1*float(inv)*Binding(Cut_conf(adata, Lt), bindL)[:,4],autoL),label="Autocorrection_Time")
                ax.legend()
            plt.tight_layout()
            plt.savefig(f"plotresult/B451/3ptdataAutocorrection-{L*x}-{L*y}-{L*z}-bind{bindL}.png")
            plt.show()

plt.figure(figsize=(14, 10))
datalist = []
errolist = []
for swap in range(2):
    for i_inv, inv in enumerate([1,-1]):
        for i_gh in range(1):
            for i_p in range(1):
                for i_sl in range(1):
                    adata = 0
                    for x in range(nx):
                        for y in range(ny):
                            for z in range(nz):                                                
                                for t in range(nt):
                                    adata += three_pt_data[i_te] [i_kh] [i_gk] [swap] [swap] [i_p] [i_inv] [swap] [x] [y] [z] [t] / (nx*ny*nz*nt)
                    datalist.append(-1*float(inv)*np.mean(Binding(Cut_conf(adata, Lt), bindL), 0))
                    errolist.append(tb.Bootstrap_erro(tb.Bootstrap(Binding(Cut_conf(adata, Lt), bindL),4,0),0))
for i in range(4):                    
        plt.errorbar(t_vals + 0.05*i, datalist[i], yerr=errolist[i], fmt='o', capsize=4)
plt.xlim(3.95, 4.2)
plt.ylim(1.0e-6, 2.0e-6)
plt.xlabel(r"$\tau_m$")
plt.ylabel("Correlator")                                 
plt.tight_layout()
plt.savefig(f"plotresult/B451/3ptcorrelatordata_average-bind{bindL}.png")
plt.show()

plt.figure(figsize=(14, 10))
datalist = []
errolist = []
for swap in range(1):
    for i_inv, inv in enumerate([1]):
        for i_gh in range(1):
            for i_p in range(1):
                for i_sl in range(1):
                    adata = 0
                    adata_inv = 0
                    for x in range(nx):
                        for y in range(ny):
                            for z in range(nz):                                                
                                for t in range(nt):
                                    adata += three_pt_data[i_te] [i_kh] [i_gk] [swap] [swap] [i_p] [0] [swap] [x] [y] [z] [t] / (nx*ny*nz*nt)
                                    adata_inv += three_pt_data[i_te] [i_kh] [i_gk] [swap] [swap] [i_p] [1] [swap] [x] [y] [z] [t] / (nx*ny*nz*nt)
                    datalist.append(-1*np.mean(Binding(Cut_conf(adata, Lt), bindL), 0) + -1*np.mean(Binding(Cut_conf(adata_inv, Lt), bindL), 0))
                    errolist.append(tb.Bootstrap_erro(tb.Bootstrap(Binding(Cut_conf(adata, Lt), bindL),4,0) + tb.Bootstrap(Binding(Cut_conf(adata_inv, Lt), bindL),4,0),0))  
                    
plt.errorbar(t_vals, datalist[0], yerr=errolist[0], fmt='o', capsize=4)
plt.xlim(1.8, 6.2)
plt.ylim(-3.0e-7, 1.0e-7)
plt.xlabel(r"$\tau_m$")
plt.ylabel("Correlator_diff")                                 
plt.tight_layout()
plt.savefig(f"plotresult/B451/3ptcorrelatordata_diff_average-bind{bindL}.png")
plt.show()

for x in range(nx):
    for y in range(ny):
        for z in range(nz):                                                
            fig, axs = plt.subplots(2, 4, figsize=(14, 10))
            datalist = []
            for t in range(nt):
                for swap in range(2):
                    for i_inv, inv in enumerate([1,-1]):
                        for i_gh in range(1):
                            for i_p in range(1):
                                for i_sl in range(1):
                                    adata = three_pt_data[i_te] [i_kh] [i_gk] [swap] [swap] [i_p] [i_inv] [swap] [x] [y] [z] [t]
                                    datalist.append(-1*float(inv)*Binding(Cut_conf(adata, Lt), bindL))
            for i, ax in enumerate(axs.flat):
                ax.hist(datalist[i][:,4],20)
            plt.show()