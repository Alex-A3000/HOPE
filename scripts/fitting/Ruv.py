# -*- coding: utf-8 -*-
"""
Created on Tue Jun 18 01:51:59 2024

@author: s9503
"""

import numpy as np
import Toolbox as tb

def R_uv(corre,E_p,Z_p,tau_e,T):
    corre = np.array(corre)
    R = np.zeros(corre.shape)
    for tau_m in range(T):
        R[tau_e - tau_m] = 2*E_p*corre[tau_m]/(Z_p*np.exp(-E_p*(tau_e + tau_m)/2))
    return R

def V_uv(i,j):
    R_tau_p_even =  (R[i,j,0] + R[i,j,2])/2
    R_tau_n_even =  (- R[i,j,3]- R[i,j,1])/2
    R_tau_p_b_even = (R_b[i,j,0] + R_b[i,j,2])/2
    R_tau_n_b_even = (- R_b[i,j,3] - R_b[i,j,1])/2

    R_tau_sym_even =  R_tau_p_even + R_tau_n_even 
    R_tau_ant_even =  R_tau_p_even - R_tau_n_even
    R_tau_sym_b_even = R_tau_p_b_even + R_tau_n_b_even
    R_tau_ant_b_even = R_tau_p_b_even - R_tau_n_b_even

    r = 12
    q_max = np.pi
    t_space = np.linspace(-r,0,r+1)
    k_space = np.linspace(-q_max,q_max,2*r+1)

    V_re_even = tb.DFTsin(1j*R_tau_ant_even, k_space, t_space)
    V_re_b_even = tb.DFTsin(1j*R_tau_ant_b_even.T, k_space, t_space).T
    V_im_even = tb.DFTcos(1j*R_tau_sym_even, k_space, t_space)
    V_im_b_even = tb.DFTcos(1j*R_tau_sym_b_even.T, k_space, t_space).T

    tb.Plot(V_re_even.real/af/beta,tb.Bootstrap_erro(V_re_b_even.real,0)/af/beta
            ,Title="$Re[V^{uv}_{even}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$")
    tb.Plot(V_im_even.imag/af/beta,tb.Bootstrap_erro(V_im_b_even.imag,0)/af/beta
            ,Title="$Im[V^{uv}_{even}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$")  

    R_tau_p_odd =  (R[i,j,0] - R[i,j,2])/2
    R_tau_n_odd =   (- R[i,j,3] + R[i,j,1])/2
    R_tau_p_b_odd = (R_b[i,j,0] - R_b[i,j,2])/2
    R_tau_n_b_odd = (- R_b[i,j,3] + R_b[i,j,1])/2

    R_tau_sym_odd =  R_tau_p_odd + R_tau_n_odd 
    R_tau_ant_odd =  R_tau_p_odd - R_tau_n_odd
    R_tau_sym_b_odd = R_tau_p_b_odd + R_tau_n_b_odd 
    R_tau_ant_b_odd = R_tau_p_b_odd - R_tau_n_b_odd

    V_re_odd = tb.DFTsin(1j*R_tau_ant_odd, k_space, t_space)
    V_re_b_odd = tb.DFTsin(1j*R_tau_ant_b_odd.T, k_space, t_space).T
    V_im_odd = tb.DFTcos(1j*R_tau_sym_odd, k_space, t_space)
    V_im_b_odd = tb.DFTcos(1j*R_tau_sym_b_odd.T, k_space, t_space).T

    tb.Plot(V_re_odd.real/af/beta,tb.Bootstrap_erro(V_re_b_odd.real/af/beta,0)
            ,Title="$Re[V^{uv}_{odd}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$")
    tb.Plot(V_im_odd.imag/af/beta,tb.Bootstrap_erro(V_im_b_odd.imag/af/beta,0)
            ,Title="$Im[V^{uv}_{odd}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$") 


    np.savetxt("V_uv/even_real_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_re_even.real)
    np.savetxt("V_uv/odd_real_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_re_odd.real)
    np.savetxt("V_uv/even_imag_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_im_even.imag)
    np.savetxt("V_uv/odd_imag_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_im_odd.imag)
    np.savetxt("V_uv/even_real_Bootstrap_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_re_b_even.real)
    np.savetxt("V_uv/odd_real_Bootstrap_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_re_b_odd.real)
    np.savetxt("V_uv/even_imag_Bootstrap_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_im_b_even.imag)
    np.savetxt("V_uv/odd_imag_Bootstrap_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_im_b_odd.imag)
    return [V_re_even,V_re_odd,V_im_even,V_im_odd,V_re_b_even,V_re_b_odd,V_im_b_even,V_im_b_odd]

Lt = 64
Lx = 32
af = 0.075
beta = 5.068
Nconf = 500
twopt_result = np.load('2pt_kaonfittingresult.npz')
Ek = twopt_result['arr_0'][1]
Zk = (twopt_result['arr_0'][0]*2*twopt_result['arr_0'][1])**0.5
# Ek_b = twopt_result['arr_1'][:,1]
# Zk_b = (twopt_result['arr_1'][:,0]*2*twopt_result['arr_1'][:,1])**0.5
Ek = 0.2948
Zk = (1.351e-4*2*Ek)**0.5
A,B = [ 0.77105264, -0.63677141]
# A,B = [1,0]
# Zk = (1.159e-4*2*Ek)**0.5
###
Lsize = "L32"
gamma_k = "15"
gamma_h = "ge-14-gm-13"
kappa_l = "0.136981"
kappa_s = "0.136409"
kappa_h = ["0.124500","0.115000","0.104000"]
kappa_h = ["0.104000"]
tau_e_max = 16
tau_e_min = 16
tau_e_sep = 2
###
Data = np.zeros((len(kappa_h),len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Lt))
Data_b = np.zeros((len(kappa_h),len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,4*Nconf,Lt))
R = np.zeros((len(kappa_h),len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Lt))
R_b = np.zeros((len(kappa_h),len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,4*Nconf,Lt))
###

for n_h in range(len(kappa_h)):
    n_t = -1
    for tau_e in range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep):
        n_t += 1
        gamma_k = "15"
        filenameA = [
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "l-s" + "-kh-"
            + kappa_h[n_h] + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-001-pm-10-1.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "l-s" + "-kh-"
            + kappa_h[n_h] + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-10-1-pm-001.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "s-l" + "-kh-"
            + kappa_h[n_h] + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-001-pm-10-1.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "s-l" + "-kh-"
            + kappa_h[n_h] + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-10-1-pm-001.dat"
            ]
        
        gamma_k = "7"
        filenameB = [
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "l-s" + "-kh-"
            + kappa_h[n_h] + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-001-pm-10-1.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "l-s" + "-kh-"
            + kappa_h[n_h] + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-10-1-pm-001.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "s-l" + "-kh-"
            + kappa_h[n_h] + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-001-pm-10-1.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "s-l" + "-kh-"
            + kappa_h[n_h] + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-10-1-pm-001.dat"
            ]

        for n_f in range(4):
            data_A = tb.Cut_conf(np.loadtxt(filenameA[n_f]),Lt)[:,:,1]
            data_B = tb.Cut_conf(np.loadtxt(filenameB[n_f]),Lt)[:,:,1]
            data_f = A*data_A - B*data_B
            Data[n_h,n_t,n_f,:] = np.mean(data_f,0)
            Data_b[n_h,n_t,n_f,:,:] = tb.Bootstrap(data_f,4,0)
            R[n_h,n_t,n_f,:] = R_uv(np.mean(data_f,0), Ek, Zk, tau_e, Lt)
            R_b[n_h,n_t,n_f,:,:] = R_uv(tb.Bootstrap(data_f,4,0).T, Ek, Zk, tau_e, Lt).T
            # for n_c in range(4*Nconf):
            #     R_b[n_h,n_t,n_f,n_c,:] = R_uv(tb.Bootstrap(data_f,4,0)[n_c], Ek_b[n_c], Zk_b[n_c], tau_e, Lt).T
i = 0
j = 0

R_tau_p_even =  (R[i,j,0] + R[i,j,2])/2
R_tau_n_even =  (- R[i,j,3]- R[i,j,1])/2
R_tau_p_b_even = (R_b[i,j,0] + R_b[i,j,2])/2
R_tau_n_b_even = (- R_b[i,j,3] - R_b[i,j,1])/2

R_tau_sym_even =  R_tau_p_even + R_tau_n_even 
R_tau_ant_even =  R_tau_p_even - R_tau_n_even
R_tau_sym_b_even = R_tau_p_b_even + R_tau_n_b_even
R_tau_ant_b_even = R_tau_p_b_even - R_tau_n_b_even

r = 12
q_max = np.pi
t_space = np.linspace(-r,0,r+1)
k_space = np.linspace(-q_max,q_max,2*r+1)

V_re_even = tb.DFTsin(1j*R_tau_ant_even, k_space, t_space)
V_re_b_even = tb.DFTsin(1j*R_tau_ant_b_even.T, k_space, t_space).T
V_im_even = tb.DFTcos(1j*R_tau_sym_even, k_space, t_space)
V_im_b_even = tb.DFTcos(1j*R_tau_sym_b_even.T, k_space, t_space).T

tb.Plot(V_re_even.real/af/beta,tb.Bootstrap_erro(V_re_b_even.real,0)/af/beta
        ,Title="$Re[V^{uv}_{even}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$")
tb.Plot(V_im_even.imag/af/beta,tb.Bootstrap_erro(V_im_b_even.imag,0)/af/beta
        ,Title="$Im[V^{uv}_{even}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$")  

R_tau_p_odd =  (R[i,j,0] - R[i,j,2])/2
R_tau_n_odd =   (- R[i,j,3] + R[i,j,1])/2
R_tau_p_b_odd = (R_b[i,j,0] - R_b[i,j,2])/2
R_tau_n_b_odd = (- R_b[i,j,3] + R_b[i,j,1])/2

R_tau_sym_odd =  R_tau_p_odd + R_tau_n_odd 
R_tau_ant_odd =  R_tau_p_odd - R_tau_n_odd
R_tau_sym_b_odd = R_tau_p_b_odd + R_tau_n_b_odd 
R_tau_ant_b_odd = R_tau_p_b_odd - R_tau_n_b_odd

V_re_odd = tb.DFTsin(1j*R_tau_ant_odd, k_space, t_space)
V_re_b_odd = tb.DFTsin(1j*R_tau_ant_b_odd.T, k_space, t_space).T
V_im_odd = tb.DFTcos(1j*R_tau_sym_odd, k_space, t_space)
V_im_b_odd = tb.DFTcos(1j*R_tau_sym_b_odd.T, k_space, t_space).T

tb.Plot(V_re_odd.real/af/beta,tb.Bootstrap_erro(V_re_b_odd.real/af/beta,0)
        ,Title="$Re[V^{uv}_{odd}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$")
tb.Plot(V_im_odd.imag/af/beta,tb.Bootstrap_erro(V_im_b_odd.imag/af/beta,0)
        ,Title="$Im[V^{uv}_{odd}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$") 


# np.savetxt("V_uv/even_real_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_re_even.real)
# np.savetxt("V_uv/odd_real_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_re_odd.real)
# np.savetxt("V_uv/even_imag_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_im_even.imag)
# np.savetxt("V_uv/odd_imag_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_im_odd.imag)
# np.savetxt("V_uv/even_real_Bootstrap_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_re_b_even.real)
# np.savetxt("V_uv/odd_real_Bootstrap_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_re_b_odd.real)
# np.savetxt("V_uv/even_imag_Bootstrap_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_im_b_even.imag)
# np.savetxt("V_uv/odd_imag_Bootstrap_tau_e_"+str(tau_e_min+j*tau_e_sep)+ ".txt", V_im_b_odd.imag)

# i = 2
# j = 2
# # tb.Plot(Data[i,j,:,:]*[1*np.ones(Lt),-1*np.ones(Lt),1*np.ones(Lt),-1*np.ones(Lt)],tb.Bootstrap_erro(Data_b[i,j,:,:,:],1),xshift=0.1,Label=["l-s-pe-001-pm-10-1","l-s-pe--101-pm-00-1",
# #                                                                                 "s-l-pe-001-pm-10-1","s-l-pe--101-pm-00-1"],Xlabel="tau_m",Title="3pt_corr_L32-kappa-"+kappa_h[i]+'-tau_e-'+str(tau_e_min+j*tau_e_sep))
# # tb.Plot(R[i,j,:,:]*[1*np.ones(Lt),-1*np.ones(Lt),1*np.ones(Lt),-1*np.ones(Lt)],tb.Bootstrap_erro(R_b[i,j,:,:,:],1),xshift=0.1,Label=["l-s-pe-001-pm-10-1","l-s-pe--101-pm-00-1",
# #                                                                                "s-l-pe-001-pm-10-1","s-l-pe--101-pm-00-1"],Xlabel="tau_e-tau_m",Title="Ruv_L32-kappa-"+kappa_h[i]+'-tau_e-'+str(tau_e_min+j*tau_e_sep))

# R_tau_p =  R[i,j,0] + R[i,j,2]
# R_tau_n =  - R[i,j,1] - R[i,j,3]
# R_tau_p_b = R_b[i,j,0] + R_b[i,j,2]
# R_tau_n_b = - R_b[i,j,1] - R_b[i,j,3]

# R_tau_sym =  R_tau_p + R_tau_n 
# R_tau_ant =  R_tau_p - R_tau_n
# R_tau_sym_b = R_tau_p_b + R_tau_n_b 
# R_tau_ant_b = R_tau_p_b - R_tau_n_b

# aR_tau_sym = np.zeros_like(R_tau_p)
# aR_tau_ant = np.zeros_like(R_tau_p)
# aR_tau_sym_b = np.zeros_like(R_tau_p_b)
# aR_tau_ant_b = np.zeros_like(R_tau_p_b)
# aR_tau_sym[1:] =  R_tau_n[1:] + R_tau_n[1:][::-1]
# aR_tau_sym[0]  =  R_tau_n[0] + R_tau_n[0]
# aR_tau_ant[1:] =  R_tau_n[1:] - R_tau_n[1:][::-1]
# aR_tau_sym_b[:,1:] =  R_tau_n_b[:,1:] + R_tau_n_b[:,1:][::-1]
# aR_tau_sym_b[:,0]  =  R_tau_n_b[:,0] + R_tau_n_b[:,0]
# aR_tau_ant_b[:,1:] =  R_tau_n_b[:,1:] - R_tau_n_b[:,1:][::-1]

# r = tau_e_min+j*tau_e_sep
# q_max = np.pi
# t_space = np.linspace(0,r,r+1)
# k_space = np.linspace(-q_max,q_max,2*r+1)

# V_re = tb.DFTsin(1j*R_tau_ant, k_space, t_space)
# V_re_b = tb.DFTsin(1j*R_tau_ant_b.T, k_space, t_space).T
# V_im = tb.DFTcos(1j*R_tau_sym, k_space, t_space)
# V_im_b = tb.DFTcos(1j*R_tau_sym_b.T, k_space, t_space).T

# aV_re = tb.DFTsin(1j*aR_tau_ant, k_space, t_space)
# aV_re_b = tb.DFTsin(1j*aR_tau_ant_b.T, k_space, t_space).T
# aV_im = tb.DFTcos(1j*aR_tau_sym, k_space, t_space)
# aV_im_b = tb.DFTcos(1j*aR_tau_sym_b.T, k_space, t_space).T

# tb.Plot(V_re.real/af/beta,tb.Bootstrap_erro(V_re_b.real/af/beta,0)
#         ,Title="$Re[V^{uv}_{odd}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$")
# tb.Plot(V_im.imag/af/beta,tb.Bootstrap_erro(V_im_b.imag/af/beta,0)
#         ,Title="$Im[V^{uv}_{odd}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$")  

# # tb.Plot([V_re.real/af/beta,aV_re.real/af/beta],[tb.Bootstrap_erro(V_re_b.real/af/beta,0),tb.Bootstrap_erro(aV_re_b.real/af/beta,0)]
# #         ,xshift=0.01
# #         ,Title="V_re "+kappa_h[i]+'-tau_e-'+str(tau_e_min+j*tau_e_sep),x=k_space,Ylabel="GeV",Xlabel="$q_4$")
# # tb.Plot([V_im.imag/af/beta,aV_im.imag/af/beta],[tb.Bootstrap_erro(V_im_b.imag/af/beta,0),tb.Bootstrap_erro(aV_im_b.imag/af/beta,0)]
# #         ,xshift=0.01
# #         ,Title="V_im "+kappa_h[i]+'-tau_e-'+str(tau_e_min+j*tau_e_sep),x=k_space,Ylabel="GeV",Xlabel="$q_4$")

# R_tau_p =  R[i,j,0] - R[i,j,2]
# R_tau_n =   R[i,j,1] - R[i,j,3]
# R_tau_p_b = R_b[i,j,0] - R_b[i,j,2]
# R_tau_n_b = R_b[i,j,1] - R_b[i,j,3]

# R_tau_sym =  R_tau_p + R_tau_n 
# R_tau_ant =  R_tau_p - R_tau_n
# R_tau_sym_b = R_tau_p_b + R_tau_n_b 
# R_tau_ant_b = R_tau_p_b - R_tau_n_b

# aR_tau_sym = np.zeros_like(R_tau_p)
# aR_tau_ant = np.zeros_like(R_tau_p)
# aR_tau_sym_b = np.zeros_like(R_tau_p_b)
# aR_tau_ant_b = np.zeros_like(R_tau_p_b)
# aR_tau_sym[1:] =  R_tau_n[1:] + R_tau_n[1:][::-1]
# aR_tau_sym[0]  =  R_tau_n[0] + R_tau_n[0]
# aR_tau_ant[1:] =  R_tau_n[1:] - R_tau_n[1:][::-1]
# aR_tau_sym_b[:,1:] =  R_tau_n_b[:,1:] + R_tau_n_b[:,1:][::-1]
# aR_tau_sym_b[:,0]  =  R_tau_n_b[:,0] + R_tau_n_b[:,0]
# aR_tau_ant_b[:,1:] =  R_tau_n_b[:,1:] - R_tau_n_b[:,1:][::-1]

# r = tau_e_min+j*tau_e_sep
# q_max = np.pi
# t_space = np.linspace(0,r,r+1)
# k_space = np.linspace(-q_max,q_max,2*r+1)

# V_re = tb.DFTsin(1j*R_tau_ant, k_space, t_space)
# V_re_b = tb.DFTsin(1j*R_tau_ant_b.T, k_space, t_space).T
# V_im = tb.DFTcos(1j*R_tau_sym, k_space, t_space)
# V_im_b = tb.DFTcos(1j*R_tau_sym_b.T, k_space, t_space).T

# aV_re = tb.DFTsin(1j*aR_tau_ant, k_space, t_space)
# aV_re_b = tb.DFTsin(1j*aR_tau_ant_b.T, k_space, t_space).T
# aV_im = tb.DFTcos(1j*aR_tau_sym, k_space, t_space)
# aV_im_b = tb.DFTcos(1j*aR_tau_sym_b.T, k_space, t_space).T

# tb.Plot(V_re.real/af/beta,tb.Bootstrap_erro(V_re_b.real/af/beta,0)
#         ,Title="$Re[V^{uv}_{even}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$")
# tb.Plot(V_im.imag/af/beta,tb.Bootstrap_erro(V_im_b.imag/af/beta,0)
#         ,Title="$Im[V^{uv}_{even}]$",x=k_space,Ylabel="GeV",Xlabel="$q_4$")  

# tb.Plot([V_re.real/af/beta,aV_re.real/af/beta],[tb.Bootstrap_erro(V_re_b.real/af/beta,0),tb.Bootstrap_erro(aV_re_b.real/af/beta,0)]
#         ,xshift=0.01
#         ,Title="V_re "+kappa_h[i]+'-tau_e-'+str(tau_e_min+j*tau_e_sep),x=k_space,Ylabel="GeV",Xlabel="$q_4$")
# tb.Plot([V_im.imag/af/beta,aV_im.imag/af/beta],[tb.Bootstrap_erro(V_im_b.imag/af/beta,0),tb.Bootstrap_erro(aV_im_b.imag/af/beta,0)]
#         ,xshift=0.01
#         ,Title="V_im "+kappa_h[i]+'-tau_e-'+str(tau_e_min+j*tau_e_sep),x=k_space,Ylabel="GeV",Xlabel="$q_4$")  
'''
"""(t & -t)"""
A = np.zeros((4,Lt)) #R antisym 
A_e = np.zeros((4,Lt))
A_b = np.zeros((4,4*Nconf,Lt))
C = np.zeros((4,Lt)) #R sym
C_e = np.zeros((4,Lt)) 
C_b = np.zeros((4,4*Nconf,Lt))
for t in range(4):
    A[t,1:] = (R[i,j,t,1:] - R[i,j,t,::-1][:-1])
    C[t,1:] = (R[i,j,t,1:] + R[i,j,t,::-1][:-1])
    C[t,0] = 2*R[i,j,t,0]
    A_e[t,1:] = tb.Bootstrap_erro(R_b[i,j,t,:,1:] - R_b[i,j,t,:,:0:-1])
    A_b[t,:,1:] = R_b[i,j,t,:,1:] - R_b[i,j,t,:,:0:-1]
    C_e[t,1:] = tb.Bootstrap_erro(R_b[i,j,t,:,1:] + R_b[i,j,t,:,:0:-1])
    C_e[t,0] = tb.Bootstrap_erro(R_b[i,j,t,:,0] + R_b[i,j,t,:,0])
    C_b[t,:,1:] = R_b[i,j,t,:,1:] + R_b[i,j,t,:,:0:-1]
    C_b[t,:,0] = R_b[i,j,t,:,0] + R_b[i,j,t,:,0]
    
"""(P & -P)""" 
B = [
     R[i,j,0] + R[i,j,1],
     R[i,j,2] + R[i,j,3],
     R[i,j,0] + R[i,j,3],
     R[i,j,2] + R[i,j,1],
     ]

B_e = [
     tb.Bootstrap_erro(R_b[i,j,0] + R_b[i,j,1]),
     tb.Bootstrap_erro(R_b[i,j,2] + R_b[i,j,3]),
     tb.Bootstrap_erro(R_b[i,j,0] + R_b[i,j,3]),
     tb.Bootstrap_erro(R_b[i,j,2] + R_b[i,j,1]),
     ]

B_b = [
     R_b[i,j,0] + R_b[i,j,1],
     R_b[i,j,2] + R_b[i,j,3],
     R_b[i,j,0] + R_b[i,j,3],
     R_b[i,j,2] + R_b[i,j,1],
     ]

D = [
     R[i,j,0] - R[i,j,1],
     R[i,j,2] - R[i,j,3],
     R[i,j,0] - R[i,j,3],
     R[i,j,2] - R[i,j,1],
     ]

D_e = [
     tb.Bootstrap_erro(R_b[i,j,0] - R_b[i,j,1]),
     tb.Bootstrap_erro(R_b[i,j,2] - R_b[i,j,3]),
     tb.Bootstrap_erro(R_b[i,j,0] - R_b[i,j,3]),
     tb.Bootstrap_erro(R_b[i,j,2] - R_b[i,j,1]),
     ]

D_b = [
     R_b[i,j,0] - R_b[i,j,1],
     R_b[i,j,2] - R_b[i,j,3],
     R_b[i,j,0] - R_b[i,j,3],
     R_b[i,j,2] - R_b[i,j,1],
     ]

r = 16
q_max = np.pi
t_space = np.linspace(0,r,r+1)
k_space = np.linspace(-q_max,q_max,2*r+1)
FA = tb.FTsin(1j*A.T, k_space, t_space).T
FA_b = tb.FTsin(1j*A_b.T, k_space, t_space).T
FC = tb.FTcos(1j*C.T, k_space, t_space).T
FC_b = tb.FTcos(1j*C_b.T, k_space, t_space).T
FB = tb.FTsin(1j*np.array(B).T, k_space, t_space).T
FB_b = tb.FTsin(1j*np.array(B_b).T, k_space, t_space).T
FD = tb.FTcos(1j*np.array(D).T, k_space, t_space).T
FD_b = tb.FTcos(1j*np.array(D_b).T, k_space, t_space).T

tb.Plot([FA.real[0]/af/beta,FA.real[2]/af/beta,FB.real[2]/af/beta,FB.real[3]/af/beta],[tb.Bootstrap_erro(FA_b[0].real/af/beta,0),tb.Bootstrap_erro(FA_b[2].real/af/beta,0),tb.Bootstrap_erro(FB_b[2].real/af/beta,0),tb.Bootstrap_erro(FB_b[3].real/af/beta,0)],xshift=0.05,
                                                            Label=["$R^{[uv]}_{sl}[t;p,q] - R^{[uv]}_{sl}[-t;p,q]$",
                                                                   "$R^{[uv]}_{ls}[t;p,q] - R^{[uv]}_{ls}[-t;p,q]$",
                                                                   "$R^{[uv]}_{sl}[t;p,q] - R^{[uv]}_{ls}[t;-p,q]$",
                                                                   "$R^{[uv]}_{ls}[t;p,q] - R^{[uv]}_{sl}[t;-p,q]$",],Title="V_re "+kappa_h[i]+'-tau_e-'+str(tau_e_min+j*tau_e_sep),x=k_space,Ylabel="GeV",Xlabel="$q_4$")
tb.Plot([FC.imag[0]/af/beta,FC.imag[2]/af/beta,FD.imag[2]/af/beta,FD.imag[3]/af/beta],[tb.Bootstrap_erro(FC_b[0].imag/af/beta,0),tb.Bootstrap_erro(FC_b[2].imag/af/beta,0),tb.Bootstrap_erro(FD_b[2].imag/af/beta,0),tb.Bootstrap_erro(FD_b[3].imag/af/beta,0)],xshift=0.05,
                                                            Label=["$R^{[uv]}_{sl}[t;p,q] + R^{[uv]}_{sl}[-t;p,q]$",
                                                                   "$R^{[uv]}_{ls}[t;p,q] + R^{[uv]}_{ls}[-t;p,q]$",
                                                                   "$R^{[uv]}_{sl}[t;p,q] + R^{[uv]}_{ls}[t;-p,q]$",
                                                                   "$R^{[uv]}_{ls}[t;p,q] + R^{[uv]}_{sl}[t;-p,q]$",],Title="V_im "+kappa_h[i]+'-tau_e-'+str(tau_e_min+j*tau_e_sep),x=k_space,Ylabel="GeV",Xlabel="$q_4$")
# for i in range(len(kappa_h)):
#     for j in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep))):
#         tb.Plot(Data[i,j,:,:]*[1*np.ones(Lt),-1*np.ones(Lt),1*np.ones(Lt),-1*np.ones(Lt)],tb.Bootstrap_erro(Data_b[i,j,:,:,:],1),xshift=0.1,Label=["l-s-pe-001-pm-10-1","l-s-pe--101-pm-00-1",
#                                                                                         "s-l-pe-001-pm-10-1","s-l-pe--101-pm-00-1"],Xlabel="tau_m",Title="3pt_corr_L32-kappa-"+kappa_h[i]+'-tau_e-'+str(tau_e_min+j*tau_e_sep))
#         tb.Plot(R[i,j,:,:]*[1*np.ones(Lt),-1*np.ones(Lt),1*np.ones(Lt),-1*np.ones(Lt)],tb.Bootstrap_erro(R_b[i,j,:,:,:],1),xshift=0.1,Label=["l-s-pe-001-pm-10-1","l-s-pe--101-pm-00-1",
#                                                                                         "s-l-pe-001-pm-10-1","s-l-pe--101-pm-00-1"],Xlabel="tau_e-tau_m",Title="Ruv_L32-kappa-"+kappa_h[i]+'-tau_e-'+str(tau_e_min+j*tau_e_sep))

'''


























