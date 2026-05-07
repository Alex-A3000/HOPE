# -*- coding: utf-8 -*-
"""
Created on Sun Feb 16 23:14:11 2025

@author: s9503
"""

import numpy as np

Ncfg=1
Lt=1
Nsou=24

spacingt=24
spacing=24

# Define start and end points for loops
startX=0
startY=0
startZ=0
startT=0

endX=1
endY=1
endZ=1
endT=2

# Define offsets for each dimension (odd)
x0_o=0
y0_o=0
z0_o=0
t0_o=24

# Define offsets for each dimension (even)
x0_e=12
y0_e=12
z0_e=12
t0_e=24

# Define filename
gamma_k = ["15","7"]
gamma_h = ["ge-14-gm-13","ge-13-gm-14"]
kappa_l = "0.136981"
kappa_s = "0.136409"
kappa_h = ["0.124500"]
kaon = ["l-s-","s-l-"]
tau_e_max = 14
tau_e_min = 12
tau_e_sep = 2
###
all_p = [                                                                                                                   
    [ 0, 0,-1],
    [-1, 0, 1],
    [ 1, 0, 1],
    [ 0, 1, 1],
    [ 0,-1, 1],
]               

def filename_3pt(kappa_l, kappa_s, sl, k_h, g_k, tau_e, g_h, p_e_i, p_m_i, cfgi, cfgf):
    return (
        "correlator-kl-" + kappa_l + "-"
        + "ks-" + kappa_s + "-"
        + sl + "-"
        + "kh-" + k_h + "-"
        + g_k + "-"
        + "tau_e-" + str(tau_e) + "-"
        + g_h + "-pe-"
        + str(p_e_i[0]) + str(p_e_i[1]) + str(p_e_i[2]) + "-pm-"
        + str(p_m_i[0]) + str(p_m_i[1]) + str(p_m_i[2]) + "-"
        + str(cfgi) + "-" + str(cfgf) + "-1.dat"
    )

def filename_3p_all(kappa_l, kappa_s, sl, k_h, g_k, tau_e, g_h, p_e_i, p_m_i):
    return (
        "correlator-kl-" + kappa_l + "-"
        + "ks-" + kappa_s + "-"
        + sl + "-"
        + "kh-" + k_h + "-"
        + g_k + "-"
        + "tau_e-" + str(tau_e) + "-"
        + g_h + "-pe-"
        + str(p_e_i[0]) + str(p_e_i[1]) + str(p_e_i[2]) + "-pm-"
        + str(p_m_i[0]) + str(p_m_i[1]) + str(p_m_i[2]) + "-"
        ".dat"
    )


for g_k in gamma_k:
    for g_h in gamma_h:                                                                                                         
        for k_h in kappa_h:
            for tau_e in range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep):
                for sl in kaon:
                    for inv in range(2):
                        for p_e in all_p:
                            if p_e == all_p[0]:                                                                                                         
                                all_p_m = all_p[1:]
                            else :
                                all_p_m = [all_p[0]]
                            for p_m in all_p_m:
                                p_e_i = np.array(p_e)
                                p_m_i = np.array(p_m)
                                if inv == 1:
                                    p_e_i[2] = -1*p_e[2]
                                    p_m_i[2] = -1*p_m[2]                                                                                                
                                Data = np.zeros((Ncfg*Lt,2))
                                
                                for x in range(startX, endX + 1):
                                    for y in range(startY, endY + 1):
                                        for z in range(startZ, endZ + 1):
                                            for t in range(startT, endT + 1):
                                                data = []
                                                for cfg in range(Ncfg):
                                                    configini = cfg + 1
                                                    configfin = configini
                                                    
                                                    if configini % 2 == 0:
                                                        # Calculate positions with offsets
                                                        posX = spacing * x + x0_e
                                                        posY = spacing * y + y0_e
                                                        posZ = spacing * z + z0_e
                                                        posT = spacingt * t + t0_e
                                                    else:
                                                        # Calculate positions with offsets
                                                        posX = spacing * x + x0_o
                                                        posY = spacing * y + y0_o
                                                        posZ = spacing * z + z0_o
                                                        posT = spacingt * t + t0_o

                                                    dir_name = f"{posX}-{posY}-{posZ}-{posT}"
                                                    filename = filename_3pt(kappa_l, kappa_s, sl, k_h, g_k, tau_e, g_h, p_e_i, p_m_i, configini, configfin)
                                                    adata = np.loadtxt("souce/"+dir_name+"/3pt_data/"+f"{configini}-{configfin}/"+filename)
                                                    adata = np.roll(adata, -posT, 0)
                                                    data.append(adata)
                                                    
                                                Data += np.reshape((-1)**float(x*p_e_i[0] + y*p_e_i[1] + z*p_e_i[2])*np.array(data),(Ncfg*Lt,2))
                                    
                                np.savetxt("average_data/3pt_data/"+filename_3p_all(kappa_l, kappa_s, sl, k_h, g_k, tau_e, g_h, p_e_i, p_m_i),Data/Nsou)





