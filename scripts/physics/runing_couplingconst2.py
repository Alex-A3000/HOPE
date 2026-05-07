# -*- coding: utf-8 -*-
"""
Created on Tue Jul 15 12:42:19 2025

@author: s9503
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
import pickle
warnings.filterwarnings("ignore")
import function_kaon as tb
from math import  pi
from scipy import special
from numpy.lib.scimath import sqrt
input("Press Enter to continue...")
# fitting model
def con_fun(x, *a):
    return a[0]

def exp_fun(x,*a):
    return a[0] - a[1]*np.exp(-1*a[2]*x)

def ExcitedStateContamination(x,data,data_b,tau):
    bounds = [(0,np.inf)]
    p0 = [1e-5]
    # bounds = [(0.5*data[-1],2*data[-1]), (0,np.inf), (0,np.inf)]
    # p0 = [data[-1],1e-1,1e-1]
    return tb.Fit_cov(con_fun, x, data[-3:], data_b[-3:], bounds=bounds, p0=p0)
    # bounds = [(0,np.inf)]
    # p0 = [1e-5]
    # A1 = tb.Fit_cov_AIC(con_fun, x, data, data_b, bounds=bounds, p0=p0, min_subset_size=3)
    # bounds = [(0.5*data[-1],1.5*data[-1]), (0,np.inf), (0,np.inf)]
    # p0 = [data[-1],1e-1,1e-1]
    # A2 = tb.Fit_cov_AIC(exp_fun, x, data, data_b, bounds=bounds, p0=p0)
    # if np.std(A1.boots_res[:,-1]) > np.std(A2.boots_res[:,-1]):
    #     print('exp')
    #     return A2
    # else:
    #     print('lin')
    #     return A1

def running_alpha_s(mu=2, Lambda_QCD=0.288, nf=4, order='NNLO'):
    """
    - mu: Renormalization scale in GeV 
    - nf: Number of active quark flavors (mu=2GeV: nf=4)
    """
    L = np.log(mu**2 / Lambda_QCD**2)   
    beta0 = 11 - 2/3 * nf
    beta1 = 102 - 38/3 * nf
    beta2 = (2857/2) - (5033/18)*nf + (325/54)*nf**2
    
    if order == 'LO':
        return 4 * np.pi / (beta0 * L)
    
    elif order == 'NLO':
        return (4 * np.pi / (beta0 * L)) * (1 - (beta1 / beta0**2) * np.log(L) / L)
    
    elif order == 'NNLO':
        term1 = 1
        term2 = -(beta1 / beta0**2) * np.log(L) / L
        term3 = beta1**2 / beta0**4 / L**2 \
            * (
                np.log(L)**2 - np.log(L) - 1 + beta2 * beta0 / beta1**2
                )
        return (4 * np.pi / (beta0 * L)) * (term1 + term2 + term3)
#%%  
List = [
    ["B451", 500, 0.136981, 0.136409, 64,  [10, 12, 14, 16], 0.075, 32],
    ["B452", 400, 0.137045, 0.136378, 64,  [4, 6, 8, 10, 12, 14, 16], 0.075, 32],
    ["N450", 280, 0.137099, 0.136353, 128, [10, 12, 14, 16], 0.075, 48],
    ["N304", 420, 0.137079, 0.136665, 128, [15, 18, 21, 24], 0.049, 48],
    ["N305", 250, 0.137025, 0.136676, 128, [15, 18, 21, 24], 0.049, 48],
]
i = 1
Ntau=21
kappa_hs = ["0.124500"]
fminv_to_GEV = 1/5.068
latt_space = List[i][6]
Lx = List[i][7]
conf_name = List[i][0]
Lt = List[i][4]
Nconf = List[i][1]
kappa_l = str(List[i][2])
kappa_s = str(List[i][3])
t_space = np.linspace(0,Ntau-1,Ntau)
t_spaces = np.linspace(0,Ntau-1,10*Ntau)
tau_es = np.array(List[i][5])

q_max = 0.4*np.pi
k_space = np.linspace(-q_max, q_max, 2*Ntau+1)
# fit_range = 9
# k_space = k_space[int(len(k_space)/2+1/2)-1-fit_range:int(len(k_space)/2+1/2)+fit_range]
k_spaces = np.linspace(k_space[0], k_space[-1], 10*Ntau + 1)
#%%
dir = "kaon_result/"
name = conf_name + "GEVP_OP_fitting_result.pickle"

with open(dir + name, 'rb') as f:
    fitting_result = pickle.load(f)

eigenvectors = fitting_result["eigenvector"]
OPfitting_exponential = fitting_result["exponential"]
three_pt_dir = conf_name + "/"

R_im_odd, R_re_odd, R_im_eve, R_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
MR_im_odd, MR_re_odd, MR_im_eve, MR_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
BR_im_odd, BR_re_odd, BR_im_eve, BR_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
Odd_im, Even_im, Odd_re, Even_re = [np.zeros((len(kappa_hs), Ntau, len(tau_es))) for _ in range(4)]
Odd_im_b, Even_im_b, Odd_re_b, Even_re_b = [np.zeros((len(kappa_hs), Ntau, len(tau_es), 4*Nconf)) for _ in range(4)]
R = np.zeros((len(kappa_hs), Ntau, len(tau_es), 4))
R_b = np.zeros((len(kappa_hs), Ntau, len(tau_es), 4, 4*Nconf))
for i, kappa_h in enumerate(kappa_hs):
    three_pt_data = tb.hadronic_tensor(three_pt_dir, kappa_l, kappa_s, kappa_h, Nconf, Lt, tau_es, fitting_result)
    for tau in range(Ntau):
        for t_e in range(len(tau_es)):
            R[i][tau][t_e] = 1*three_pt_data.R[t_e,:,-tau]
            R_b[i][tau][t_e] = 1*three_pt_data.R_b[t_e,:,:,-tau]
            Even_im[i][tau][t_e] = 1*three_pt_data.im_even[t_e][0][-tau]
            Even_im_b[i][tau][t_e] = 1*three_pt_data.im_even_b[t_e][0][:,-tau]
        R_im_eve[i][tau] = ExcitedStateContamination(tau_es, Even_im[i][tau][:], Even_im_b[i][tau][:][:], tau)
        MR_im_eve[i][tau] = R_im_eve[i][tau].res[0]
        BR_im_eve[i][tau] = np.array(R_im_eve[i][tau].boots_res)[:,0]
#%%
plt.rcParams.update({"text.usetex": False})  # Enable LaTeX rendering
for h, kappa_h in enumerate(kappa_hs):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    plt.title(f"$R_{{even,Im}}$ for kappa_h={kappa_h}")
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Even_im[h, :, i], tb.Bootstrap_erro(Even_im_b[h, :, i, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(Ntau):
        y_fit = MR_im_eve[h][j]
        y_err = tb.Bootstrap_erro(BR_im_eve[h][j], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)            
#%%
'''Fourier Transform'''
def DFTcos(data,k_space,t_space):
    Fdata = []
    for k in k_space:
        fdata = 0 + 0*1j
        for t in t_space:
            fdata += 2*1j*np.array(data[int(t)])*np.array(np.cos(k*t)) # set data is pure imag & have been /2
        Fdata.append(fdata)
    return np.array(Fdata)

def DFTsin(data,k_space,t_space):
    Fdata = []
    for k in k_space:
        fdata = 0 + 0*1j
        for t in t_space:
            fdata += 2*1j*np.array(data[int(t)])*np.array(np.sin(k*t))
        Fdata.append(fdata)
    return np.array(Fdata)*1j

MV_im_odd, MV_re_odd, MV_im_eve, MV_re_eve = [np.zeros((len(kappa_hs), 2*Ntau+1)).tolist() for _ in range(4)]
BV_im_odd, BV_re_odd, BV_im_eve, BV_re_eve = [np.zeros((len(kappa_hs), 2*Ntau+1)).tolist() for _ in range(4)]

for h, kappa_h in enumerate(kappa_hs):
    MV_im_eve[h] = DFTcos(MR_im_eve[h] , k_space, t_space)
    BV_im_eve[h] = DFTcos(BR_im_eve[h] , k_space, t_space)
#%%
from scipy.integrate import quad
from joblib import Parallel, delayed
'''Momentum Space Fitting form'''
CF = 4/3 # Nc**2 - 1 / 2*Nc
muGeV = 2
mu = muGeV /fminv_to_GEV *latt_space # renormalization scale 2GeV
n_jobs = 4

Ek = OPfitting_exponential[1].best_fit.res[0]
p_square_3d = 1 *2 *np.pi /Lx *2 *np.pi /Lx
q_square_3d = (1 + 1/4) *2 *np.pi /Lx *2 *np.pi /Lx

def running_mu0(tau,M_phi):
    mu0_squared = 2 * np.sqrt(q_square_3d + M_phi**2) / np.abs(tau)
    return np.sqrt(mu0_squared)

def Gegenbauer(mu1,n):
    # to 2 GeV
    ratio = running_alpha_s(2)/running_alpha_s(mu1 /latt_space *fminv_to_GEV)
    beta = 11 - 2 *4 /3
    s = 0
    for i in range(2, n+2):
        s+=i**-1
    gamma = 4/3 * (1 - 2/(n+1)/(n+2) + 4*s)
    return ratio**(gamma/beta)

def M2G_2(m):
    return 7/12*(5*m - 1)

q3 = 1 *2 *np.pi /Lx  # pe=(0,0,1) pm=(1,0,-1) -> p=(1,0,0) q=1/2(-1,0,2)
pq_3d = -0.5 *2 *np.pi /Lx *2 *np.pi /Lx # will flip sign
    
'''One Loop Coif MomentumSpace'''
def Cw0(Q2, mu, tau, omega2, alpha_s, CF):
    term1 = 1/2
    term2 = (alpha_s * CF) / (4 * pi) * (144 * (tau - 1) - 5 * omega2) / 48 * np.log(mu**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (96 * tau**4)) * (
        48 * (8 * tau - 11) * tau**4
        - 2 * (tau - 1)**2 * (144 * tau**3 + (5 * tau * (tau + 2) - 9) * omega2) * np.log(1 - tau)
        + (tau * (2 * (13 - 6 * tau) * tau - 47) + 18) * tau * omega2
    )
    return term1 + term2 + term3

def Cw1(Q2, mu, tau, omega2, alpha_s, CF):
    term1 = 1/4
    term2 = (alpha_s * CF) / (4 * pi) * (160 * (9 * tau - 7) - 33 * omega2) / 480 * np.log(mu**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (960 * tau**5)) * (
        80 * (tau * (tau * (48 * tau - 43) - 7) - 2) * tau**3
        - 2 * (tau - 1)**2 * (80 * (tau * (18 * tau + 5) + 1) * tau**2 + 
           3 * (tau * (11 * tau * (tau + 2) - 7) - 16) * omega2) * np.log(1 - tau)
        + (96 - tau * (tau * (2 * tau * (48 * tau - 77) + 163) + 102)) * tau * omega2
    )
    return term1 + term2 + term3

def Cw2(Q2, mu, tau, alpha_s, CF):
    term1 = 1/8
    term2 = (alpha_s * CF) / (4 * pi) * (108 * tau - 83) / 48 * np.log(mu**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (96 * tau**4)) * (
        tau * (tau * (2 * tau * (6 * tau * (24 * tau - 17) - 17) - 17) - 18)
        - 2 * (tau - 1)**2 * (tau * (tau * (108 * tau + 47) + 22) + 9) * np.log(1 - tau)
    )
    return term1 + term2 + term3

def Cw3(Q2, mu, tau, alpha_s, CF):
    term1 = 1/16
    term2 = (alpha_s * CF) / (4 * pi) * (720 * tau - 563) / 480 * np.log(mu**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (960 * tau**5)) * (
        tau * (tau * (tau * (2 * tau * (32 * tau * (30 * tau - 19) - 93) - 113) - 42) - 144)
        - 2 * (tau - 1)**2 * (tau * (tau * (tau * (720 * tau + 383) + 226) + 129) + 72) * np.log(1 - tau)
    )
    return term1 + term2 + term3

def One_Loop_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu, tau, omega2, alpha_s, CF):    
    return 2*1j*Ek*q3*f_M /Q2 *(Cw0(Q2, mu, tau, omega2, alpha_s, CF)*Gegenbauer(mu, 0) + 1/5* (12/7* Gegenbauer(mu, 2)* mom2 + Gegenbauer(mu, 0)* 1)* omega2* Cw2(Q2, mu, tau, alpha_s, CF)* (1 - p_square*q_square /(6*pq**2)) )

def One_Loop_V_odd(f_M, mom1, mom3, q3, pq, p_square, q_square, Q2, mu, tau, omega1, omega2, omega3, alpha_s, CF):    
    return 2*1j*Ek*q3*f_M /Q2 *(mom1* omega1* Cw1(Q2, mu, tau, omega2, alpha_s, CF) + mom3* omega3* Cw3(Q2, mu, tau, alpha_s, CF)* (1 - 3*p_square*q_square /(8*pq**2)) )

def Tree_Level_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu, tau, omega2, alpha_s, CF):    
    return 2*1j*Ek*q3*f_M /Q2 *(1 + (1/2)**2 * mom2* omega2) 

def Tree_Level_V_odd(f_M, mom1, mom3, q3, pq, p_square, q_square, Q2, mu, tau, omega1, omega2, omega3, alpha_s, CF):    
    return 2*1j*Ek*q3*f_M /Q2 *((1/2)* mom1* omega1 + (1/2)**3 * mom3* omega3)

def replacing_omega(order_n, pq, p_square, q_square, Q2, replacing=True):
    #C2n = special.gegenbauer(order_n, 2) # n:int, alpha:float
    #special.eval_gegenbauer
    if replacing == True:
        #return (sqrt(p_square*q_square) /Q2)**order_n *C2n(pq /sqrt(p_square*q_square)) /(order_n + 1) #/Q2
        return (sqrt(p_square*q_square) /Q2)**order_n *special.eval_gegenbauer(order_n, 2, pq /sqrt(p_square*q_square)) /(order_n + 1) #/Q2
    else:
        return (2*pq/Q2)**order_n
    
"""Time Momentum Space Fitting form"""

def TR_fourier_R_even_im(t, *a):
    f_M, M_phi = a[0], a[1]
    A = 2*Ek*q3*f_M
    phi = (q_square_3d + M_phi**2)**0.5
    C0 = (A/2/phi)*np.exp(-phi*t)
    return C0

def OL_fitting_V_q_even(mu0, q4, *a):
    muGeV = mu0 /latt_space * fminv_to_GEV
    alpha_s = running_alpha_s(muGeV,order='NNLO')
    f_M, M_phi, mom2 = a[0], a[1], a[2]
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return One_Loop_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu0, tau, omega2, alpha_s, CF)

def OL_fitting_V_q_even_q4_even(mu0, q4, *a):
    return (OL_fitting_V_q_even(mu0, q4, *a) + OL_fitting_V_q_even(mu0, -q4, *a)) / 2

def TR_fitting_V_q_even(q4, *a):
    muGeV = mu /latt_space * fminv_to_GEV
    alpha_s = running_alpha_s(muGeV,order='NNLO')
    f_M, M_phi, mom2 = a[0], a[1], a[2]
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return Tree_Level_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu, tau, omega2, alpha_s, CF)

def TR_fitting_V_q_even_q4_even(q4, *a):
    return (TR_fitting_V_q_even(q4, *a) + TR_fitting_V_q_even(-q4, *a)) / 2

quad_limit = 10000

def complex_integral(f, a, b, **kwargs):
    real_part = quad(lambda x: np.real(f(x)), a, b, **kwargs)[0]
    imag_part = quad(lambda x: np.imag(f(x)), a, b, **kwargs)[0]
    return real_part + 1j * imag_part

# === FULL scalar integrand ===
def C_Integrand_scalar_mu(tau, Q, fun, *a):
    int_limit_1 = Q
    int_limit_2 = np.inf
    
    M_phi = 0.7199
    mu0 = running_mu0(tau,M_phi)
    
    def integrand_1(q4):
        return np.exp(1j * q4 * tau) * fun(mu0, q4, *a)

    result_1 = complex_integral(integrand_1, -int_limit_1, int_limit_1, limit=quad_limit)

    def integrand_2(q4):
        return np.exp(-q4 * tau) * fun(mu0, Q + 1j * q4, *a)

    def integrand_3(q4):
        return np.exp(-q4 * tau) * fun(mu0, -Q + 1j * q4, *a)

    result_2 = complex_integral(integrand_2, 0, int_limit_2, limit=quad_limit)
    result_3 = complex_integral(integrand_3, 0, int_limit_2, limit=quad_limit)

    return (result_1 + 1j * np.exp(1j * Q * tau) * result_2 - 1j * np.exp(-1j * Q * tau) * result_3) / (2 * np.pi)

def C_Integrand_mu(taus, Q, fun, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, Q, fun, *a) for tau in taus
    )
    return np.array(results)
#%%
def OL_fitting_V_even_im_sub(q4, *a):
    alpha_s = running_alpha_s(muGeV,order='NNLO')
    f_M, M_phi, mom2, sub = a[0], a[1], a[2], a[3]
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return One_Loop_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu, tau, omega2, alpha_s, CF).imag + sub

def TR_fitting_V_even_im_sub(q4, *a):
    alpha_s = running_alpha_s(muGeV,order='NNLO')
    f_M, M_phi, mom2, sub = a[0], a[1], a[2], a[3]
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return Tree_Level_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu, tau, omega2, alpha_s, CF).imag + sub

#%%
reset = 0
if reset==0:
    TR_fit = list(np.zeros(4))
    OL_fit = list(np.zeros(4))
    TR_fit_R = list(np.zeros(4))
    OL_fit_R = list(np.zeros(4))
#%%
p0 = [0.06239345, 0.72388352, 0.0020647488, 0.069941]
bounds= [(0,100),(0,100),(0,0.25),(0,100)]
fit_data = np.array(MV_im_eve[h]).imag
fit_data_b = np.array(BV_im_eve[h]).imag
TR_fit[0] = tb.Fit_cov(TR_fitting_V_even_im_sub, k_space, fit_data, fit_data_b, shrinkage="LW", tol=1e-27, p0=p0, bounds=bounds, maxfev=100000)
OL_fit[0] = tb.Fit_cov(OL_fitting_V_even_im_sub, k_space, fit_data, fit_data_b, shrinkage="LW", tol=1e-27, p0=p0, bounds=bounds, maxfev=100000)
#%%
plt.rcParams.update({"text.usetex": False})
fit_data = np.array(MV_im_eve[h]).imag
fit_data_b = np.array(BV_im_eve[h]).imag
fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title(f"$V_{{even,Im}}$ for {conf_name} kappa_h={kappa_hs[h]}")
ax.errorbar(k_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='', marker='s', ms=4, label="data")
ax.plot(k_space, TR_fitting_V_even_im_sub(k_space,*TR_fit[0].res), linestyle='', marker='o', ms=4,
        label=f"tree level\n$\chi^2$: {TR_fit[0].chi:.2e}" + 
        "\n$f_k$: " + f"{TR_fit[0].res[0]:.3e} +- {tb.Bootstrap_erro(TR_fit[0].boots_res[:,0]):.3e}" + 
        "\n$m_{\Psi}$: " + f"{TR_fit[0].res[1]:.3e} +- {tb.Bootstrap_erro(TR_fit[0].boots_res[:,1]):.3e}")
ax.plot(k_space, OL_fitting_V_even_im_sub(k_space,*OL_fit[0].res), linestyle='', marker='x', ms=4,
        label=f"one loop\n$\chi^2$: {OL_fit[0].chi:.2e}" + 
        "\n$f_k$: " + f"{OL_fit[0].res[0]:.3e} +- {tb.Bootstrap_erro(OL_fit[0].boots_res[:,0]):.3e}" + 
        "\n$m_{\Psi}$: " + f"{OL_fit[0].res[1]:.3e} +- {tb.Bootstrap_erro(OL_fit[0].boots_res[:,1]):.3e}")

plt.legend(loc=0)
# Tree-level band
tree_vals = np.array([TR_fitting_V_even_im_sub(k_spaces, *params) for params in TR_fit[0].boots_res])
tree_mean = TR_fitting_V_even_im_sub(k_spaces,*TR_fit[0].res)
tree_std = tb.Bootstrap_erro(tree_vals, 0)
ax.plot(k_spaces, tree_mean, color='C1')
ax.fill_between(k_spaces, tree_mean - tree_std, tree_mean + tree_std, color='C1', alpha=0.2)
# One-loop band
one_loop_vals = np.array([OL_fitting_V_even_im_sub(k_spaces, *params) for params in OL_fit[0].boots_res])
one_loop_mean = OL_fitting_V_even_im_sub(k_spaces,*OL_fit[0].res)
one_loop_std = tb.Bootstrap_erro(one_loop_vals, 0)
ax.plot(k_spaces, one_loop_mean, color='C2')
ax.fill_between(k_spaces, one_loop_mean - one_loop_std, one_loop_mean + one_loop_std, color='C2', alpha=0.2)
plt.show()   
#%%
ini, fin = 5, 10
#%%
h=0
fit_data = np.array(MR_im_eve[h])
fit_data_b = np.array(BR_im_eve[h])
p0 = [1e-5, 1e-5]
bounds= [(0,100),(0,100)]
tree_level_res = tb.Fit_cov(TR_fourier_R_even_im, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds)
#%%
h=0
#input("Press Enter to continue...")  
fit_data = np.array(MR_im_eve[h])
fit_data_b = np.array(BR_im_eve[h])[:,:100]
def R_q_even_q4_even(taus,*a):
    return C_Integrand_mu(taus, 1, OL_fitting_V_q_even_q4_even, *a).imag
p0 = [2*tree_level_res.res[0], tree_level_res.res[1], 0.2]
bounds= [(0,np.inf),(0,np.inf),(0,np.inf)]
one_loop_res = tb.Fit_cov(R_q_even_q4_even, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds)
with open(f"one_loop_Ruv_fit/one_loop_Ruv_q-even_q4-even_fitting-AIC_{conf_name}_{kappa_hs[h]}_runningmu.pkl", "wb") as f:
    pickle.dump(one_loop_res, f)
#%%
# Example data (replace with your actual data)
with open(f"one_loop_Ruv_fit/one_loop_Ruv_q-even_q4-even_fitting-AIC_{conf_name}_{kappa_hs[h]}_runningmu.pkl", "rb") as f:
    fit = pickle.load(f)
i_res = 1
subset_index = list(range(np.array(fit.all_results)[:,i_res].shape[0]))
fit_result = [np.array(fit.all_results)[:,i_res]]  # your fit result data, len=400
chi_squared = [fit.all_chi_square]  # your chi^2 data, len=400

fig, ax1 = plt.subplots(figsize=(12, 6))

# First y-axis (left): fit result
ax1.scatter(subset_index, fit_result, marker='s', s=10, color='tab:blue', label='Fit Result (Time-Momentum space)')
ax1.set_ylabel('Fit Result', color='tab:blue', fontsize=18)
ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=14)
ax1.fill_between(subset_index, fit.res[i_res] - tb.Bootstrap_erro(fit.boots_res[:,i_res]), fit.res[i_res] + tb.Bootstrap_erro(fit.boots_res[:,i_res]), alpha=0.8)
plt.legend(loc=0)
# Second y-axis (right): chi^2
ax2 = ax1.twinx()
#ax2.scatter(subset_index, chi_squared, marker='x', s=10, color='tab:red', label='Chi²')
ax2.bar(subset_index, np.array(chi_squared)[0], width=1.0, color='tab:red', alpha=0.2)
ax2.set_ylabel('Chi²', color='tab:red', fontsize=18)
ax2.tick_params(axis='y', labelcolor='tab:red', labelsize=14)
ax2.set_ylim(0, 10)
# Shared x-axis
ax1.set_xlabel('Subset Index', fontsize=18)
plt.title('Fit Result and Chi² vs Subset Index', fontsize=18)
ax1.tick_params(axis='x', labelsize=14)
fig.tight_layout()

plt.show()
#%%
#fit = one_loop_res
fit_data = np.array(MR_im_eve[h])
fit_data_b = np.array(BR_im_eve[h])
fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title(rf"$R_{{even,Im}}$ for {conf_name} kappa_h={kappa_hs[h]}")
ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="data")
ax.plot(t_space, R_q_even_q4_even(t_space, *fit.res), linestyle='', marker='o', ms=4,
        label=f"one loop (NUMERICALINTEGRATION)\n$\chi^2$: {fit.chi:.2e}" + 
        "\n$f_k$: " + f"{fit.res[0]:.3e} +- {tb.Bootstrap_erro(fit.boots_res[:,0]):.3e}" + 
        "\n$m_{\Psi}$: " + f"{fit.res[1]:.3e} +- {tb.Bootstrap_erro(fit.boots_res[:,1]):.3e}"
        "\n${\phi}^2$: " + f"{fit.res[2]:.3e} +- {tb.Bootstrap_erro(fit.boots_res[:,2]):.3e}"
        )
# band
vals = np.array([R_q_even_q4_even(t_spaces, *params) for params in fit.boots_res])
mean = R_q_even_q4_even(t_spaces, *fit.res)
std = tb.Bootstrap_erro(vals, 0)
ax.plot(t_spaces, mean, color='C1')
ax.fill_between(t_spaces, mean - std, mean + std, color='C1', alpha=0.2)
fit = tree_level_res
ax.plot(t_space, TR_fourier_R_even_im(t_space, *fit.res), linestyle='', marker='o', ms=4,
        label=f"tree level \n$\chi^2$: {fit.chi:.2e}" + 
        "\n$f_k$: " + f"{fit.res[0]:.3e} +- {tb.Bootstrap_erro(fit.boots_res[:,0]):.3e}" + 
        "\n$m_{\Psi}$: " + f"{fit.res[1]:.3e} +- {tb.Bootstrap_erro(fit.boots_res[:,1]):.3e}"
        )
# band
vals = np.array([TR_fourier_R_even_im(t_spaces, *params) for params in fit.boots_res])
mean = TR_fourier_R_even_im(t_spaces, *fit.res)
std = tb.Bootstrap_erro(vals, 0)
ax.plot(t_spaces, mean, color='C2')
ax.fill_between(t_spaces, mean - std, mean + std, color='C2', alpha=0.2)
plt.legend(loc=0)
plt.show() 



