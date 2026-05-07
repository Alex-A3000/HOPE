# -*- coding: utf-8 -*-
"""
Created on Mon Sep 29 20:58:24 2025

@author: s9503
"""
input("Press Enter to continue...")
import numpy as np
import matplotlib.pyplot as plt
import warnings
import pickle
warnings.filterwarnings("ignore")
import function_kaon as tb
from math import  pi
from scipy import special
from numpy.lib.scimath import sqrt
from scipy.integrate import quad
from joblib import Parallel, delayed

List = [
    ["B451", 500, 0.136981, 0.136409, 64,  [10, 12, 14], 0.075, 32],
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
t_spaces = np.linspace(0,Ntau-1,20*Ntau)
tau_es = np.array(List[i][5])

n_jobs = 8

dir = "kaon_result/"
name = conf_name + "GEVP_OP_fitting_result.pickle"
with open(dir + name, 'rb') as f:
    fitting_result = pickle.load(f)
OPfitting_exponential = fitting_result["exponential"]

q3 = 1 *2 *np.pi /Lx  # pe=(0,0,1) pm=(1,0,-1) -> p=(1,0,0) q=1/2(-1,0,2)
pq_3d = -0.5 *2 *np.pi /Lx *2 *np.pi /Lx # will flip sign
CF = 4/3 # Nc**2 - 1 / 2*Nc
n_jobs = 8
Ek = OPfitting_exponential[1].best_fit.res[0]
p_square_3d = 1 *2 *np.pi /Lx *2 *np.pi /Lx
q_square_3d = (1 + 1/4) *2 *np.pi /Lx *2 *np.pi /Lx

q3 = 1 *2 *np.pi /Lx  # pe=(0,0,1) pm=(1,0,-1) -> p=(1,0,0) q=1/2(-1,0,2)
pq_3d = -0.5 *2 *np.pi /Lx *2 *np.pi /Lx # will flip sign

def Mmoment2Gmoment(M,n=2,inv=False):
    if n == 1 and inv==False:
        return 5/3*M
    if n == 1 and inv==True:
        return 3/5*M
    if n == 2 and inv==False:
        return 7/12*(5*M - 1)
    if n == 2 and inv==True:
        return 1/5*(12/7*M + 1)
    if n == 3 and inv==False:
        return 21/4*(-3/7*M[0] + M[1])
    if n == 3 and inv==True:
        return 9/35*M[0] + 4/21*M[1]

# 2-loop beta coefficients in MSbar scheme
def beta_coeffs(nf):
    beta0 = 11 - 2/3 * nf
    beta1 = 102 - 38/3 * nf
    beta2 = 2857/2 - 5033/18 * nf + 325/54 * nf**2
    return beta0, beta1, beta2

# NNLO alpha_s(mu) given Lambda_QCD 0.288 GeV
def running_alpha_s(mu, Lambda=0.288, nf=4):
    beta0, beta1, beta2 = beta_coeffs(nf)
    L = np.log(mu**2 / Lambda**2)
    logL = np.log(L)
    term1 = 1
    term2 = -(beta1 / beta0**2) * logL / L
    term3 = (1 / (beta0**2 * L**2)) * ((beta1 / beta0)**2 * (logL**2 - logL - 1) + beta2 / beta0)
    return (4 * np.pi / (beta0 * L)) * (term1 + term2 + term3)

def Gegenbauer(mu1,n):
    # 2 GeV to mu
    ratio = running_alpha_s(2)/running_alpha_s(mu1)
    beta = 11 - 2 *4 /3
    s = 0
    for i in range(2, n+2):
        s+=i**-1
    gamma = 4/3 * (1 - 2/(n+1)/(n+2) + 4*s)
    return ratio**(-gamma/beta)

'''One Loop Coif MomentumSpace'''
def Cw0(Q2, mu, tau, omega2, alpha_s, CF):
    term1 = 1/2
    term2 = (alpha_s * CF) / (4 * pi) * (144 * (tau - 1) - 5 * omega2) / 48 * np.log(mu**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (96 * tau**4)) * (
        48 * (8 * tau - 11) * tau**4
        - 2 * (tau - 1)**2 * (144 * tau**3 + (5 * tau * (tau + 2) - 9) * omega2) * np.log(1 - tau)
        + (tau * (2 * (13 - 6 * tau) * tau - 47) + 18) * tau * omega2
    )
    return term1 + term2 + term3

def Cw1(Q2, mu, tau, omega2, alpha_s, CF):
    term1 = 1/4
    term2 = (alpha_s * CF) / (4 * pi) * (160 * (9 * tau - 7) - 33 * omega2) / 480 * np.log(mu**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (960 * tau**5)) * (
        80 * (tau * (tau * (48 * tau - 43) - 7) - 2) * tau**3
        - 2 * (tau - 1)**2 * (80 * (tau * (18 * tau + 5) + 1) * tau**2 + 
           3 * (tau * (11 * tau * (tau + 2) - 7) - 16) * omega2) * np.log(1 - tau)
        + (96 - tau * (tau * (2 * tau * (48 * tau - 77) + 163) + 102)) * tau * omega2
    )
    return term1 + term2 + term3

def Cw2(Q2, mu, tau, alpha_s, CF):
    term1 = 1/8
    term2 = (alpha_s * CF) / (4 * pi) * (108 * tau - 83) / 48 * np.log(mu**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (96 * tau**4)) * (
        tau * (tau * (2 * tau * (6 * tau * (24 * tau - 17) - 17) - 17) - 18)
        - 2 * (tau - 1)**2 * (tau * (tau * (108 * tau + 47) + 22) + 9) * np.log(1 - tau)
    )
    return term1 + term2 + term3

def Cw3(Q2, mu, tau, alpha_s, CF):
    term1 = 1/16
    term2 = (alpha_s * CF) / (4 * pi) * (720 * tau - 563) / 480 * np.log(mu**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (960 * tau**5)) * (
        tau * (tau * (tau * (2 * tau * (32 * tau * (30 * tau - 19) - 93) - 113) - 42) - 144)
        - 2 * (tau - 1)**2 * (tau * (tau * (tau * (720 * tau + 383) + 226) + 129) + 72) * np.log(1 - tau)
    )
    return term1 + term2 + term3

def replacing_omega(order_n, pq, p_square, q_square, Q2, replacing=True):
    #C2n = special.gegenbauer(order_n, 2) # n:int, alpha:float
    #special.eval_gegenbauer
    if replacing == True:
        #return (sqrt(p_square*q_square) /Q2)**order_n *C2n(pq /sqrt(p_square*q_square)) /(order_n + 1) #/Q2
        return (sqrt(p_square*q_square) /Q2)**order_n *special.eval_gegenbauer(order_n, 2, pq /sqrt(p_square*q_square)) /(order_n + 1) #/Q2
    else:
        return (2*pq/Q2)**order_n

quad_limit = 10000

def complex_integral(f, a, b, **kwargs):
    real_part = quad(lambda x: np.real(f(x)), a, b, **kwargs)[0]
    imag_part = quad(lambda x: np.imag(f(x)), a, b, **kwargs)[0]
    return real_part + 1j * imag_part

def C_Integrand_scalar_mu(tau, Q, fun, mu, *a):
    int_limit_1 = Q
    int_limit_2 = np.inf
    
    def integrand_1(q4):
        return np.exp(1j * q4 * tau) * fun(mu, q4, *a)

    result_1 = complex_integral(integrand_1, -int_limit_1, int_limit_1, limit=quad_limit)

    def integrand_2(q4):
        return np.exp(-q4 * tau) * fun(mu, Q + 1j * q4, *a)

    def integrand_3(q4):
        return np.exp(-q4 * tau) * fun(mu, -Q + 1j * q4, *a)

    result_2 = complex_integral(integrand_2, 0, int_limit_2, limit=quad_limit)
    result_3 = complex_integral(integrand_3, 0, int_limit_2, limit=quad_limit)

    return (result_1 + 1j * np.exp(1j * Q * tau) * result_2 - 1j * np.exp(-1j * Q * tau) * result_3) / (2 * np.pi)

def C_Integrand_scalar(tau, Q, fun, *a):
    int_limit_1 = Q
    int_limit_2 = np.inf
    
    def integrand_1(q4):
        return np.exp(1j * q4 * tau) * fun(q4, *a)

    result_1 = complex_integral(integrand_1, -int_limit_1, int_limit_1, limit=quad_limit)

    def integrand_2(q4):
        return np.exp(-q4 * tau) * fun(Q + 1j * q4, *a)

    def integrand_3(q4):
        return np.exp(-q4 * tau) * fun(-Q + 1j * q4, *a)

    result_2 = complex_integral(integrand_2, 0, int_limit_2, limit=quad_limit)
    result_3 = complex_integral(integrand_3, 0, int_limit_2, limit=quad_limit)

    return (result_1 + 1j * np.exp(1j * Q * tau) * result_2 - 1j * np.exp(-1j * Q * tau) * result_3) / (2 * np.pi)

#%%
def C0(muGeV, q4, M_phi):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return Cw0(Q2, muGeV, tau, omega2, alpha_s, CF)/Q2

def C0e(muGeV, q4, M_phi):
    return (C0(muGeV, q4, M_phi) + C0(muGeV, -q4, M_phi))/2

def C0o(muGeV, q4, M_phi):
    return (C0(muGeV, q4, M_phi) - C0(muGeV, -q4, M_phi))/2

def C1(muGeV, q4, M_phi):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega1 = replacing_omega(1, pq, p_square, q_square, Q2, replacing=False)
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return Cw1(Q2, muGeV, tau, omega2, alpha_s, CF)*omega1/Q2

def C1e(muGeV, q4, M_phi):
    return (C1(muGeV, q4, M_phi) + C1(muGeV, -q4, M_phi))/2

def C1o(muGeV, q4, M_phi):
    return (C1(muGeV, q4, M_phi) - C1(muGeV, -q4, M_phi))/2

def C2(muGeV, q4, M_phi):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return Cw2(Q2, muGeV, tau, alpha_s, CF)*omega2/Q2

def C2e(muGeV, q4, M_phi):
    return (C2(muGeV, q4, M_phi) + C2(muGeV, -q4, M_phi))/2

def C2o(muGeV, q4, M_phi):
    return (C2(muGeV, q4, M_phi) - C2(muGeV, -q4, M_phi))/2

def C3(muGeV, q4, M_phi):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega3 = replacing_omega(3, pq, p_square, q_square, Q2, replacing=False)
    return Cw3(Q2, muGeV, tau, alpha_s, CF)*omega3/Q2

def C3e(muGeV, q4, M_phi):
    return (C3(muGeV, q4, M_phi) + C3(muGeV, -q4, M_phi))/2

def C3o(muGeV, q4, M_phi):
    return (C3(muGeV, q4, M_phi) - C3(muGeV, -q4, M_phi))/2

def TC0(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C0, muGeV, M_phi)

def TC1(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C1, muGeV, M_phi)

def TC2(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C2, muGeV, M_phi)

def TC3(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C3, muGeV, M_phi)

def TC0e(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C0e, muGeV, M_phi)

def TC1e(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C1e, muGeV, M_phi)

def TC2e(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C2e, muGeV, M_phi)

def TC3e(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C3e, muGeV, M_phi)

def TC0o(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C0o, muGeV, M_phi)

def TC1o(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C1o, muGeV, M_phi)

def TC2o(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C2o, muGeV, M_phi)

def TC3o(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, C3o, muGeV, M_phi)

def R0(q4, M_phi):
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    return 1/2/Q2

def R0e(q4, M_phi):
    return (R0(q4, M_phi) + R0(-q4, M_phi))/2

def R0o(q4, M_phi):
    return (R0(q4, M_phi) - R0(-q4, M_phi))/2

def R1(q4, M_phi):
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega1 = replacing_omega(1, pq, p_square, q_square, Q2, replacing=False)
    return 1/4*omega1/Q2

def R1e(q4, M_phi):
    return (R1(q4, M_phi) + R1(-q4, M_phi))/2

def R1o(q4, M_phi):
    return (R1(q4, M_phi) - R1(-q4, M_phi))/2

def R2(q4, M_phi):
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return 1/8*omega2/Q2

def R2e(q4, M_phi):
    return (R2(q4, M_phi) + R2(-q4, M_phi))/2

def R2o(q4, M_phi):
    return (R2(q4, M_phi) - R2(-q4, M_phi))/2

def R3(q4, M_phi):
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega3 = replacing_omega(3, pq, p_square, q_square, Q2, replacing=False)
    return 1/16*omega3/Q2

def R3e(q4, M_phi):
    return (R3(q4, M_phi) + R3(-q4, M_phi))/2

def R3o(q4, M_phi):
    return (R3(q4, M_phi) - R3(-q4, M_phi))/2

def T0(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R0, M_phi)

def T1(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R1, M_phi)

def T2(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R2, M_phi)

def T3(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R3, M_phi)

def T0e(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R0e, M_phi)

def T1e(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R1e, M_phi)

def T2e(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R2e, M_phi)

def T3e(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R3e, M_phi)

def T0o(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R0o, M_phi)

def T1o(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R1o, M_phi)

def T2o(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R2o, M_phi)

def T3o(tau, M_phi):
    return C_Integrand_scalar(tau, 1, R3o, M_phi)
#%%
import scipy.optimize as opt
phi = 0.8
cutoff = 0.0

rlistIe=[]
mulistIe=[]
for tau in t_space:    
    def fmin(muGeV):
        tree = T0e(tau, phi)
        delta = TC0e(muGeV, tau, phi) - tree
        res1 = abs(delta)/tree
        tree = T2e(tau, phi)
        delta = TC2e(muGeV, tau, phi) - tree
        res2 = abs(delta)/tree
        if res1 + res2 < 2*cutoff :
            return 2*cutoff + 1e-4*abs(muGeV - 2)
        else :
            return res1 + res2
    result = opt.minimize(fmin, x0=2, tol=1e-5, bounds=[(0,4)], method='Nelder-Mead')
    print(result.x)
    rlistIe.append(fmin(result.x[0]))
    mulistIe.append(result.x[0])
#%%
# fig, ax1 = plt.subplots(figsize=(9, 6))
# ax1.scatter(t_space, mulistIe, marker='s', s=20, color='tab:blue')
# ax1.set_ylabel(r'$\mu$', color='tab:blue', fontsize=18)
# ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=14)
# ax2 = ax1.twinx()
# ax2.bar(t_space, 100*np.array(rlistIe), width=1.0, color='tab:red', alpha=0.2)
# ax2.set_ylabel('oneloop-treelevel (%)', color='tab:red', fontsize=18)
# ax2.tick_params(axis='y', labelcolor='tab:red', labelsize=14)
# ax2.set_ylim(0, 100)
# ax1.set_xlabel(r'$\tau$', fontsize=18)
# plt.title(r'$R_{{even,Im}}$', fontsize=18)
# ax1.tick_params(axis='x', labelsize=14)
# fig.tight_layout()

# plt.show()
#%%
rliste=[]
muliste=[]
for tau in t_space:    
    def fmin(muGeV):
        tree = T0(tau, phi)
        delta = TC0(muGeV, tau, phi) - tree
        res1 = abs(delta/tree)
        tree = T2(tau, phi)
        delta = TC2(muGeV, tau, phi) - tree
        res2 = abs(delta/tree)
        if res1 + res2 < 2*cutoff :
            return 2*cutoff + 1e-4*abs(muGeV - 2)
        else :
            return res1 + res2
    result = opt.minimize(fmin, x0=2, tol=1e-5, bounds=[(0,4)], method='Nelder-Mead')
    print(result.x)
    rliste.append(fmin(result.x[0]))
    muliste.append(result.x[0])
#%%
# fig, ax1 = plt.subplots(figsize=(9, 6))
# ax1.scatter(t_space, muliste, marker='s', s=10, color='tab:blue')
# ax1.set_ylabel(r'$\mu$', color='tab:blue', fontsize=18)
# ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=14)
# ax2 = ax1.twinx()
# ax2.bar(t_space, 100*np.array(rliste), width=1.0, color='tab:red', alpha=0.2)
# ax2.set_ylabel('oneloop-treelevel (%)', color='tab:red', fontsize=18)
# ax2.tick_params(axis='y', labelcolor='tab:red', labelsize=14)
# ax2.set_ylim(0, 100)
# ax1.set_xlabel(r'$\tau$', fontsize=18)
# plt.title(r'$R_{{even}}$', fontsize=18)
# ax1.tick_params(axis='x', labelsize=14)
# fig.tight_layout()

# plt.show()
#%%
# rlisto=[]
# mulisto=[]
# for tau in t_space:    
#     def fmin(muGeV):
#         tree = T1(tau, phi)
#         delta = TC1(muGeV, tau, phi) - tree
#         res1 = abs(delta/tree)
#         tree = T3(tau, phi)
#         delta = TC3(muGeV, tau, phi) - tree
#         res2 = abs(delta/tree)
#         if res1 + res2 < 2*cutoff :
#             return 2*cutoff + 1e-4*abs(muGeV - 2)
#         else :
#             return res1 + res2
#     result = opt.minimize(fmin, x0=2, tol=1e-5, bounds=[(0,4)], method='Nelder-Mead')
#     print(result.x)
#     rlisto.append(fmin(result.x[0]))
#     mulisto.append(result.x[0])
# #%%
# fig, ax1 = plt.subplots(figsize=(9, 6))
# ax1.scatter(t_space, mulisto, marker='s', s=10, color='tab:blue')
# ax1.set_ylabel(r'$\mu$', color='tab:blue', fontsize=18)
# ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=14)
# ax2 = ax1.twinx()
# ax2.bar(t_space, 100*np.array(rlisto), width=1.0, color='tab:red', alpha=0.2)
# ax2.set_ylabel('oneloop-treelevel (%)', color='tab:red', fontsize=18)
# ax2.tick_params(axis='y', labelcolor='tab:red', labelsize=14)
# ax2.set_ylim(0, 100)
# ax1.set_xlabel(r'$\tau$', fontsize=18)
# plt.title(r'$R_{{odd}}$', fontsize=18)
# ax1.tick_params(axis='x', labelsize=14)
# fig.tight_layout()

# plt.show()
#%%
rlistIo=[]
mulistIo=[]
for tau in t_space:    
    def fmin(muGeV):
        tree = T1e(tau, phi)
        delta = TC1e(muGeV, tau, phi) - tree
        res1 = abs(delta/tree)
        tree = T3e(tau, phi)
        delta = TC3e(muGeV, tau, phi) - tree
        res2 = abs(delta/tree)
        if res1 + res2 < 2*cutoff :
            return 2*cutoff + 1e-4*abs(muGeV - 2)
        else :
            return res1 + res2
    result = opt.minimize(fmin, x0=2, tol=1e-5, bounds=[(0,4)], method='Nelder-Mead')
    print(result.x)
    rlistIo.append(fmin(result.x[0]))
    mulistIo.append(result.x[0])
#%%
# fig, ax1 = plt.subplots(figsize=(9, 6))
# ax1.scatter(t_space, mulistIo, marker='s', s=10, color='tab:blue')
# ax1.set_ylabel(r'$\mu$', color='tab:blue', fontsize=18)
# ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=14)
# ax2 = ax1.twinx()
# ax2.bar(t_space, 100*np.array(rlistIo), width=1.0, color='tab:red', alpha=0.2)
# ax2.set_ylabel('oneloop-treelevel (%)', color='tab:red', fontsize=18)
# ax2.tick_params(axis='y', labelcolor='tab:red', labelsize=14)
# ax2.set_ylim(0, 100)
# ax1.set_xlabel(r'$\tau$', fontsize=18)
# plt.title(r'$R_{{odd,Im}}$', fontsize=18)
# ax1.tick_params(axis='x', labelsize=14)
# fig.tight_layout()

# plt.show()
#%%
rlistRo=[]
mulistRo=[]
for tau in t_space:    
    def fmin(muGeV):
        tree = T1o(tau, phi)
        delta = TC1o(muGeV, tau, phi) - tree
        res1 = abs(delta/tree)
        tree = T3o(tau, phi)
        delta = TC3o(muGeV, tau, phi) - tree
        res2 = abs(delta/tree)
        if res1 + res2 < 2*cutoff :
            return 2*cutoff + 1e-4*abs(muGeV - 2)
        else :
            return res1 + res2
    result = opt.minimize(fmin, x0=2, tol=1e-5, bounds=[(0,4)], method='Nelder-Mead')
    print(result.x)
    rlistRo.append(fmin(result.x[0]))
    mulistRo.append(result.x[0])
#%%
# fig, ax1 = plt.subplots(figsize=(9, 6))
# ax1.scatter(t_space, mulistRo, marker='s', s=10, color='tab:blue')
# ax1.set_ylabel(r'$\mu$', color='tab:blue', fontsize=18)
# ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=14)
# ax2 = ax1.twinx()
# ax2.bar(t_space, 100*np.array(rlistRo), width=1.0, color='tab:red', alpha=0.2)
# ax2.set_ylabel('oneloop-treelevel (%)', color='tab:red', fontsize=18)
# ax2.tick_params(axis='y', labelcolor='tab:red', labelsize=14)
# ax2.set_ylim(0, 100)
# ax1.set_xlabel(r'$\tau$', fontsize=18)
# plt.title(r'$R_{{odd,Re}}$', fontsize=18)
# ax1.tick_params(axis='x', labelsize=14)
# fig.tight_layout()

# plt.show()
#%%
# muGeV = 1.6
# res = []
# for tau in t_space:    
#     tree = T1o(tau, phi)
#     delta = TC1o(muGeV, tau, phi) - tree
#     res1 = abs(delta/tree)
#     tree = T3o(tau, phi)
#     delta = TC3o(muGeV, tau, phi) - tree
#     res2 = abs(delta/tree)
#     print(res1 + res2)
#     res.append(res1 + res2)
#%%
def One_Loop_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu, tau, omega2, alpha_s, CF):    
    return 4*1j*Ek*q3*f_M /Q2 *(Gegenbauer(mu, 0)*1*Cw0(Q2, mu, tau, omega2, alpha_s, CF) + 1/5* (12/7* Gegenbauer(mu, 2)* mom2 + Gegenbauer(mu, 0)* 1)* omega2* Cw2(Q2, mu, tau, alpha_s, CF)* (1 - p_square*q_square /(6*pq**2)) )

def One_Loop_V_odd(f_M, mom1, mom3, q3, pq, p_square, q_square, Q2, mu, tau, omega1, omega2, omega3, alpha_s, CF):    
    return 4*1j*Ek*q3*f_M /Q2 *(3/5* Gegenbauer(mu, 1) *mom1* omega1* Cw1(Q2, mu, tau, omega2, alpha_s, CF) + (4/21*Gegenbauer(mu, 3)*mom3 + 9/35*Gegenbauer(mu, 1)*mom1)* omega3* Cw3(Q2, mu, tau, alpha_s, CF)* (1 - 3*p_square*q_square /(8*pq**2)) )

def Tree_Level_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu, tau, omega2, alpha_s, CF):    
    return 2*1j*Ek*q3*f_M /Q2 *(Gegenbauer(mu, 0)*1 + (1/2)**2 *1/5* (12/7* Gegenbauer(mu, 2)* mom2 + Gegenbauer(mu, 0)* 1)* omega2) 

def Tree_Level_V_odd(f_M, mom1, mom3, q3, pq, p_square, q_square, Q2, mu, tau, omega1, omega2, omega3, alpha_s, CF):    
    return 2*1j*Ek*q3*f_M /Q2 *((1/2)*3/5* Gegenbauer(mu, 1) *mom1* omega1 + (1/2)**3*(4/21*Gegenbauer(mu, 3)*mom3 + 9/35*Gegenbauer(mu, 1)*mom1)* omega3)

def OL_fitting_V_q_even(muGeV, q4, *a):
    alpha_s = running_alpha_s(muGeV)
    f_M, M_phi, mom2 = a[0], a[1], a[2]
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return One_Loop_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, muGeV, tau, omega2, alpha_s, CF)

def OL_fitting_V_q_odd(muGeV, q4, *a):
    alpha_s = running_alpha_s(muGeV)
    f_M, M_phi, mom1, mom3 = a[0], a[1], a[2], a[3]
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega1 = replacing_omega(1, pq, p_square, q_square, Q2, replacing=False)
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    omega3 = replacing_omega(3, pq, p_square, q_square, Q2, replacing=False)
    return One_Loop_V_odd(f_M, mom1, mom3, q3, pq, p_square, q_square, Q2, muGeV, tau, omega1, omega2, omega3, alpha_s, CF)

def OL_fitting_V_q_even_q4_even(muGeV, q4, *a):
    return (OL_fitting_V_q_even(muGeV, q4, *a) + OL_fitting_V_q_even(muGeV, -q4, *a)) / 2

def OL_fitting_V_q_even_q4_odd(muGeV, q4, *a):
    return (OL_fitting_V_q_even(muGeV, q4, *a) - OL_fitting_V_q_even(muGeV, -q4, *a)) / 2

def OL_fitting_V_q_odd_q4_even(muGeV, q4, *a):
    return (OL_fitting_V_q_odd(muGeV, q4, *a) + OL_fitting_V_q_odd(muGeV, -q4, *a)) / 2

def OL_fitting_V_q_odd_q4_odd(muGeV, q4, *a):
    return (OL_fitting_V_q_odd(muGeV, q4, *a) - OL_fitting_V_q_odd(muGeV, -q4, *a)) / 2

"""tree level"""

def TR_fitting_V_q_even(muGeV, q4, *a):
    alpha_s = running_alpha_s(muGeV)
    f_M, M_phi, mom2 = a[0], a[1], a[2]
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return Tree_Level_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, muGeV, tau, omega2, alpha_s, CF)

def TR_fitting_V_q_odd(muGeV, q4, *a):
    alpha_s = running_alpha_s(muGeV)
    f_M, M_phi, mom1, mom3 = a[0], a[1], a[2], a[3]
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega1 = replacing_omega(1, pq, p_square, q_square, Q2, replacing=False)
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    omega3 = replacing_omega(3, pq, p_square, q_square, Q2, replacing=False)
    return Tree_Level_V_odd(f_M, mom1, mom3, q3, pq, p_square, q_square, Q2, muGeV, tau, omega1, omega2, omega3, alpha_s, CF)

def TR_fitting_V_q_even_q4_even(muGeV, q4, *a):
    return (TR_fitting_V_q_even(muGeV, q4, *a) + TR_fitting_V_q_even(muGeV, -q4, *a)) / 2

def TR_fitting_V_q_even_q4_odd(muGeV, q4, *a):
    return (TR_fitting_V_q_even(muGeV, q4, *a) - TR_fitting_V_q_even(muGeV, -q4, *a)) / 2

def TR_fitting_V_q_odd_q4_even(muGeV, q4, *a):
    return (TR_fitting_V_q_odd(muGeV, q4, *a) + TR_fitting_V_q_odd(muGeV, -q4, *a)) / 2

def TR_fitting_V_q_odd_q4_odd(muGeV, q4, *a):
    return (TR_fitting_V_q_odd(muGeV, q4, *a) - TR_fitting_V_q_odd(muGeV, -q4, *a)) / 2

def C_Integrand_mu(taus, Q, fun, mu, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, Q, fun, mu, *a) for tau in taus
    )
    return np.array(results)

def R_q_even_q4_even_mu(taus, mu, *a):
    return C_Integrand_mu(taus, 1, OL_fitting_V_q_even_q4_even, mu, *a).imag

def TR_q_even_q4_even_mu(taus, mu, *a):
    return C_Integrand_mu(taus, 1, TR_fitting_V_q_even_q4_even, mu, *a).imag

def R_q_even_q4_odd_mu(taus, mu, *a):
    return C_Integrand_mu(taus, 1, OL_fitting_V_q_even_q4_odd, mu, *a).imag

def TR_q_even_q4_odd_mu(taus, mu, *a):
    return C_Integrand_mu(taus, 1, TR_fitting_V_q_even_q4_odd, mu, *a).imag

def R_q_odd_q4_even_mu(taus, mu, *a):
    return C_Integrand_mu(taus, 1, OL_fitting_V_q_odd_q4_even, mu, *a).imag

def TR_q_odd_q4_even_mu(taus, mu, *a):
    return C_Integrand_mu(taus, 1, TR_fitting_V_q_odd_q4_even, mu, *a).imag

def R_q_odd_q4_odd_mu(taus, mu, *a):
    return C_Integrand_mu(taus, 1, OL_fitting_V_q_odd_q4_odd, mu, *a).imag

def TR_q_odd_q4_odd_mu(taus, mu, *a):
    return C_Integrand_mu(taus, 1, TR_fitting_V_q_odd_q4_odd, mu, *a).imag
#%%
#input("Press Enter to continue...")
# fitting model
def con_fun(x, *a):
    return a[0]

def exp_fun(x,*a):
    return a[0] - a[1]*np.exp(-1*a[2]*x)

def ExcitedStateContamination(x,data,data_b,tau):
    bounds = [(0,np.inf)]
    p0 = [1e-5]
    return tb.Fit_cov(con_fun, x, data[-2:], data_b[-2:], bounds=bounds, p0=p0)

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
            Odd_im[i][tau][t_e] = 1*three_pt_data.im_odd[t_e][0][-tau]
            Even_im[i][tau][t_e] = 1*three_pt_data.im_even[t_e][0][-tau]
            Odd_im_b[i][tau][t_e] = 1*three_pt_data.im_odd_b[t_e][0][:,-tau]
            Even_im_b[i][tau][t_e] = 1*three_pt_data.im_even_b[t_e][0][:,-tau]
            Odd_re[i][tau][t_e] = -1*three_pt_data.re_odd[t_e][0][-tau]
            Even_re[i][tau][t_e] = -1*three_pt_data.re_even[t_e][0][-tau]
            Odd_re_b[i][tau][t_e] = -1*three_pt_data.re_odd_b[t_e][0][:,-tau]
            Even_re_b[i][tau][t_e] = -1*three_pt_data.re_even_b[t_e][0][:,-tau]
        R_im_eve[i][tau] = ExcitedStateContamination(tau_es, Even_im[i][tau][:], Even_im_b[i][tau][:][:], tau)
        MR_im_eve[i][tau] = R_im_eve[i][tau].res[0]
        BR_im_eve[i][tau] = np.array(R_im_eve[i][tau].boots_res)[:,0]
        
        R_im_odd[i][tau] = ExcitedStateContamination(tau_es, Odd_im[i][tau][:], Odd_im_b[i][tau][:][:], tau)
        MR_im_odd[i][tau] = R_im_odd[i][tau].res[0]
        BR_im_odd[i][tau] = np.array(R_im_odd[i][tau].boots_res)[:,0]

        R_re_eve[i][tau] = ExcitedStateContamination(tau_es, Even_re[i][tau][:], Even_re_b[i][tau][:][:], tau)
        MR_re_eve[i][tau] = R_re_eve[i][tau].res[0]
        BR_re_eve[i][tau] = np.array(R_re_eve[i][tau].boots_res)[:,0]

        R_re_odd[i][tau] = ExcitedStateContamination(tau_es, Odd_re[i][tau][:], Odd_re_b[i][tau][:][:], tau)
        MR_re_odd[i][tau] = R_re_odd[i][tau].res[0]
        BR_re_odd[i][tau] = np.array(R_re_odd[i][tau].boots_res)[:,0]
#%%
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.ticker as ticker
h = 0
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

# === Main plot ===
ax.grid(color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
ax.set_title(r"$R_{\mathrm{even,Im}}$", fontsize=22, pad=10)

for i in range(len(tau_es)):
    ax.errorbar(
        np.arange(Ntau) + 0.1*i,
        Even_im[h, :, i],
        tb.Bootstrap_erro(Even_im_b[h, :, i, :], 1),
        linestyle='', marker='s', ms=4, capsize=2, alpha=0.9
    )

for j in range(Ntau):
    y_fit = MR_im_eve[h][j]
    y_err = tb.Bootstrap_erro(BR_im_eve[h][j], 0)
    ax.fill_between(
        np.linspace(j, j+1, 20),
        y_fit - y_err,
        y_fit + y_err,
        color='red', alpha=0.3, lw=0
    )
ax = plt.gca()
ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
# Axis labels & limits
ax.set_xlim(0.9, 4.9)
ax.set_ylim(1e-5, 0.001)
ax.set_xlabel(r'$\tau$/a', fontsize=22)
ax.set_ylabel(r'$a^{2} R_{\mathrm{even,Im}}$', fontsize=22)
ax.tick_params(axis='both', labelsize=16, direction='in')
ax.minorticks_on()

# === Inset: zoom into one τ region ===
inset = inset_axes(ax, width="38%", height="38%", loc='upper right',
                   bbox_to_anchor=(-0.02, -0.06, 1, 1),
                   bbox_transform=ax.transAxes, borderpad=0.3)
for i in range(len(tau_es)):
    inset.errorbar(
        tau_es[i],
        Even_im[h, 3, i],
        tb.Bootstrap_erro(Even_im_b[h, 3, i, :], 0),
        linestyle='', marker='s', ms=4)
y_fit = MR_im_eve[h][3]
y_err = tb.Bootstrap_erro(BR_im_eve[h][3], 0)
inset.fill_between(
    np.linspace(3.8, 16.5, 20),
    y_fit - y_err,
    y_fit + y_err,
    color='red', alpha=0.3, lw=0
)

# zoom limits
inset.set_xlabel(r'$\tau_e$ / a', fontsize=14)
inset.tick_params(axis='both', labelsize=12, direction='in')
inset.set_title(r'$\tau / a = 3$', fontsize=18, pad=3)
inset.grid(alpha=0.3)

plt.tight_layout()
plt.show()

#%%
def fit_running_mu_R_q_even_q4_even(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_even_q4_even, mulistIe[int(tau)], *a) for tau in taus
    )
    return np.array(results)*-1j

def fit_running_mu_R_q_even_q4_odd(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_even_q4_odd, muliste[int(tau)], F_k, M_psi, a[0]) for tau in taus
    )
    return np.array(results)*1j

def fit_running_mu_R_q_odd_q4_even(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_odd_q4_even, mulistIo[int(tau)], F_k, M_psi, *a) for tau in taus
    )
    return np.array(results)*-1j

def fit_running_mu_R_q_odd_q4_odd(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_odd_q4_odd, mulistRo[int(tau)], F_k, M_psi, *a) for tau in taus
    )
    return np.array(results)*1j


#%%
h=0
ini, fin = 4, 15
fit_data = np.array(MR_im_eve[h])
fit_data_b = np.array(BR_im_eve[h])[:,:]
p0 = [3.3e-2, 0.8, 0.0]
bounds= [(0.01,100),(0,100),(-7/12,10)]
fit = tb.Fit_cov(fit_running_mu_R_q_even_q4_even, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
M_psi = fit.res[1]
F_k = fit.res[0]
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'EI.pickle', 'wb') as file:
    pickle.dump(fit, file)
#%%
plt.rcParams.update(plt.rcParamsDefault)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'EI.pickle', 'rb') as file:
    fit = pickle.load(file)
fit_data = np.array(MR_im_eve[h])
fit_data_b = np.array(BR_im_eve[h])
fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title(rf"$R_{{even,Im}}$")
ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='', marker='s', ms=4, label="lattice data")
ax.plot(t_space, fit_running_mu_R_q_even_q4_even(t_space, *fit.res), linestyle='', marker='o', ms=4,
        label=
        rf"$\chi^2$/dof : {fit.chi.real:.2f}" + 
        "\n$f_k$ : " + f"{fit.res[0]:.4f}({int(tb.Bootstrap_erro(fit.boots_res[:,0])*1e4):02d})" + 
        "\n$a m_{\Psi}$ : " + f"{fit.res[1]:.4f}({int(tb.Bootstrap_erro(fit.boots_res[:,1 ])*1e4):02d})")
        
# band
vals = np.array([fit_running_mu_R_q_even_q4_even(t_spaces, *params) for params in fit.boots_res])
mean = fit_running_mu_R_q_even_q4_even(t_spaces, *fit.res)
std = tb.Bootstrap_erro(vals, 0)
ax.plot(t_spaces, mean, color='C1')
ax.fill_between(t_spaces, mean - std, mean + std, color='C1', alpha=0.2)
plt.legend(loc=0,fontsize=16)
ax.set_xlim(-0.5, 15.5)
# Add "Preliminary" label to the plot in the center
# plt.text(plt.xlim()[0] + (plt.xlim()[1] - plt.xlim()[0]) / 2,
#          plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) / 2,
#          "Preliminary", fontsize=48, color='gray', alpha=0.6,
#          ha='center', va='center', fontweight='bold')

# plt.tick_params(axis='both', which='major', labelsize=16)  # 主刻度字
# plt.tick_params(axis='both', which='minor', labelsize=12)  # 次刻度字 (可省略)
plt.show()
#%%
h=0
ini, fin = 6, 15
fit_data = np.array(MR_re_eve[h])
fit_data_b = np.array(BR_re_eve[h])[:,:]
p0 = [0.0]
bounds= [(-100,100)]
fit = tb.Fit_cov(fit_running_mu_R_q_even_q4_odd, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'ER.pickle', 'wb') as file:
    pickle.dump(fit, file)
mom2=fit.res[0]
#%%
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'ER.pickle', 'rb') as file:
    fit = pickle.load(file)
fit_data = np.array(MR_re_eve[h])
fit_data_b = np.array(BR_re_eve[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title(rf"$R_{{even,Re}}$ for {conf_name} kappa_h={kappa_hs[h]}")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# ax.plot(t_space[:-1], fit_running_mu_R_q_even_q4_odd(t_space[:-1], *fit.res), linestyle='', marker='o', ms=4,
#         label="one loop (NUMERICALINTEGRATION)\n" +
#         f"fitting range {ini}:{fin}\n" + 
#         rf"$\chi^2$: {fit.chi:.2e}" + 
#         "\n${\phi}^2$: " + f"{Mmoment2Gmoment(fit.res[0],n=2,inv=True):.3e} +- {tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,0],n=2,inv=True)):.3e}"
#         )
# # band
# vals = np.array([fit_running_mu_R_q_even_q4_odd(t_space[:-1], *params) for params in fit.boots_res])
# mean = fit_running_mu_R_q_even_q4_odd(t_space[:-1], *fit.res)
# std = tb.Bootstrap_erro(vals, 0)
# ax.plot(t_space[:-1], mean, color='C1')
# ax.fill_between(t_space[:-1], mean - std, mean + std, color='C1', alpha=0.2)
# plt.legend(loc=0)
# plt.show() 

fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title(rf"$R_{{even,Re}}$")
ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='', marker='s', ms=4, label="lattice data")
ax.plot(t_space, fit_running_mu_R_q_even_q4_odd(t_space, *fit.res), linestyle='', marker='o', ms=4,
        label=
        rf"$\chi^2$/dof : {fit.chi.real:.2f}" + "\n"
        r"$\langle \xi^2 \rangle$ : " + f"{Mmoment2Gmoment(fit.res[0],n=2,inv=True):.3f}({int(tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,0],n=2,inv=True))*1e3):02d})"
        )

# band
vals = np.array([fit_running_mu_R_q_even_q4_odd(t_spaces, *params) for params in fit.boots_res])
mean = fit_running_mu_R_q_even_q4_odd(t_spaces, *fit.res)
std = tb.Bootstrap_erro(vals, 0)
ax.plot(t_spaces, mean, color='C1')
ax.fill_between(t_spaces, mean - std, mean + std, color='C1', alpha=0.2)
plt.legend(loc=0,fontsize=16)
ax.set_xlim(-0.5, 15.5)
# Add "Preliminary" label to the plot in the center
# plt.text(plt.xlim()[0] + (plt.xlim()[1] - plt.xlim()[0]) / 2,
#          plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) / 2,
#          "Preliminary", fontsize=48, color='gray', alpha=0.6,
#          ha='center', va='center', fontweight='bold')

# plt.tick_params(axis='both', which='major', labelsize=16)  # 主刻度字
# plt.tick_params(axis='both', which='minor', labelsize=12)  # 次刻度字 (可省略)
plt.show()
#%%
h=0
ini, fin = 1,20
fit_data = np.array(MR_im_odd[h])
fit_data_b = np.array(BR_im_odd[h])[:,:]
p0 = [1e-7,1e-7]
bounds= [(-100,100),(-100,100)]
fit = tb.Fit_cov_AIC(fit_running_mu_R_q_odd_q4_even, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
mom1 = fit.res[0]
mom3 = fit.res[1]
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'OI.pickle', 'wb') as file:
    pickle.dump(fit, file)
#%%
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'OI.pickle', 'rb') as file:
    fit = pickle.load(file)
fit_data = np.array(MR_im_odd[h])
fit_data_b = np.array(BR_im_odd[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title(rf"$R_{{odd,Im}}$ for {conf_name} kappa_h={kappa_hs[h]}")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# ax.plot(t_space[:-1], fit_running_mu_R_q_odd_q4_even(t_space[:-1], *fit.res), linestyle='', marker='o', ms=4,
#         label="one loop (NUMERICALINTEGRATION)\n" +
#         f"fitting range {ini}:{fin}\n" + 
#         rf"$\chi^2$: {fit.chi:.2e}" + 
#         "\n${\phi}^1$: " + f"{Mmoment2Gmoment(fit.res[0],n=1,inv=True):.3e} +- {tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,0],n=1,inv=True)):.3e}"
#         "\n${\phi}^3$: " + f"{Mmoment2Gmoment([fit.res[0],fit.res[1]],n=3,inv=True):.3e} +- {tb.Bootstrap_erro(Mmoment2Gmoment([fit.boots_res[:,0],fit.boots_res[:,1]],n=3,inv=True)):.3e}"
#         )
# # band
# vals = np.array([fit_running_mu_R_q_odd_q4_even(t_space[:-1], *params) for params in fit.boots_res])
# mean = fit_running_mu_R_q_odd_q4_even(t_space[:-1], *fit.res)
# std = tb.Bootstrap_erro(vals, 0)
# ax.plot(t_space[:-1], mean, color='C1')
# ax.fill_between(t_space[:-1], mean - std, mean + std, color='C1', alpha=0.2)
# plt.legend(loc=0)
# plt.show()

fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='', marker='s', ms=4, label="lattice data")
ax.plot(t_space, fit_running_mu_R_q_odd_q4_even(t_space, *fit.res), linestyle='', marker='o', ms=4,
        label=
        rf"$\chi^2$/dof : {fit.chi.real:.2f}" + "\n"
        r"$\langle \xi^1 \rangle$ : " + f"{Mmoment2Gmoment(fit.res[0],n=1,inv=True):.4f}({int(tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,0],n=1,inv=True))*1e4):02d})" + "\n"
        r"$\langle \xi^3 \rangle$ : " + f"{Mmoment2Gmoment([fit.res[0],fit.res[1]],n=3,inv=True):.4f}({int(tb.Bootstrap_erro(Mmoment2Gmoment([fit.boots_res[:,0],fit.boots_res[:,1]],n=3,inv=True))*1e4):02d})"
        )

# band
vals = np.array([fit_running_mu_R_q_odd_q4_even(t_spaces, *params) for params in fit.boots_res])
mean = fit_running_mu_R_q_odd_q4_even(t_spaces, *fit.res)
std = tb.Bootstrap_erro(vals, 0)
ax.plot(t_spaces, mean, color='C1')
ax.fill_between(t_spaces, mean - std, mean + std, color='C1', alpha=0.2)
plt.legend(loc=0,fontsize=16)
ax.set_xlim(-0.5, 15.5)
# Add "Preliminary" label to the plot in the center
plt.text(plt.xlim()[0] + (plt.xlim()[1] - plt.xlim()[0]) / 2,
         plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) / 2,
         "Preliminary", fontsize=48, color='gray', alpha=0.6,
         ha='center', va='center', fontweight='bold')

plt.tick_params(axis='both', which='major', labelsize=16)  # 主刻度字
plt.tick_params(axis='both', which='minor', labelsize=12)  # 次刻度字 (可省略)
plt.show() 
#%%
h=0
ini, fin = 1, 20
fit_data = np.array(MR_re_odd[h])
fit_data_b = np.array(BR_re_odd[h])[:,:]
p0 = [mom1,mom3]
bounds= [(-100,100),(-100,100)]
fit = tb.Fit_cov_AIC(fit_running_mu_R_q_odd_q4_odd, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'OR.pickle', 'wb') as file:
    pickle.dump(fit, file)
#%%
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'OR.pickle', 'rb') as file:
    fit = pickle.load(file)
fit_data = np.array(MR_re_odd[h])
fit_data_b = np.array(BR_re_odd[h])
fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='', marker='s', ms=4, label="lattice data")
ax.plot(t_space, fit_running_mu_R_q_odd_q4_odd(t_space, *fit.res), linestyle='', marker='o', ms=4,
        label=
        rf"$\chi^2$/dof : {fit.chi.real:.2f}" + "\n"
        r"$\langle \xi^1 \rangle$ : " + f"{Mmoment2Gmoment(fit.res[0],n=1,inv=True):.4f}({int(tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,0],n=1,inv=True))*1e4):02d})" + "\n"
        r"$\langle \xi^3 \rangle$ : " + f"{Mmoment2Gmoment([fit.res[0],fit.res[1]],n=3,inv=True):.4f}({int(tb.Bootstrap_erro(Mmoment2Gmoment([fit.boots_res[:,0],fit.boots_res[:,1]],n=3,inv=True))*1e4):02d})"
        )

# band
vals = np.array([fit_running_mu_R_q_odd_q4_odd(t_spaces, *params) for params in fit.boots_res])
mean = fit_running_mu_R_q_odd_q4_odd(t_spaces, *fit.res)
std = tb.Bootstrap_erro(vals, 0)
ax.plot(t_spaces, mean, color='C1')
ax.fill_between(t_spaces, mean - std, mean + std, color='C1', alpha=0.2)
plt.legend(loc=0,fontsize=16)
ax.set_xlim(-0.5, 15.5)
# Add "Preliminary" label to the plot in the center
plt.text(plt.xlim()[0] + (plt.xlim()[1] - plt.xlim()[0]) / 2,
         plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) / 2,
         "Preliminary", fontsize=48, color='gray', alpha=0.6,
         ha='center', va='center', fontweight='bold')

plt.tick_params(axis='both', which='major', labelsize=16)  # 主刻度字
plt.tick_params(axis='both', which='minor', labelsize=12)  # 次刻度字 (可省略)
plt.show()
# #%%
# ini, fin = 4, 20
# p0 = [mom1,mom3]
# bounds= [(-100,100),(-100,100)]
# fit_data = np.array(MR_re_odd[h])
# fit_data_b = np.array(BR_re_odd[h])
# fitA = tb.Fit_cov_AIC(fit_running_mu_R_q_odd_q4_odd, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
# with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'AICOR.pickle', 'wb') as file:
#     pickle.dump(fitA, file)
# fit_data = np.array(MR_im_odd[h])
# fit_data_b = np.array(BR_im_odd[h])
# fitB = tb.Fit_cov_AIC(fit_running_mu_R_q_odd_q4_even, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
# with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'AICOI.pickle', 'wb') as file:
#     pickle.dump(fitB, file)
# #%%
# fig, ax1 = plt.subplots(figsize=(9, 6))
# ax1.scatter(range(len(np.array(fitA.all_results)[:,0])), Mmoment2Gmoment(np.array(fitA.all_results)[:,:].T,3,inv=True), marker='o', s=30, color='tab:blue', label='sym', alpha=0.9)
# ax1.scatter(range(len(np.array(fitB.all_results)[:,0])), Mmoment2Gmoment(np.array(fitB.all_results)[:,:].T,3,inv=True), marker='s', s=30, color='tab:purple', label='anti-sym', alpha=0.9)
# ax1.set_ylabel('third moment', fontsize=18)
# ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=14)
# ax2 = ax1.twinx()
# ax2.bar(range(len(np.array(fitA.all_results)[:,0])), fitA.all_chi_square, width=1.0, color='tab:red', alpha=0.2, label='sym')
# ax2.bar(range(len(np.array(fitB.all_results)[:,0])), fitB.all_chi_square, width=1.0, color='tab:orange', alpha=0.2, label='anti-sym')
# ax2.set_ylabel(r'$\chi^2$', color='tab:red', fontsize=18)
# ax2.tick_params(axis='y', labelcolor='tab:red', labelsize=14)
# ax2.set_ylim(0, 2)
# ax1.set_xlabel('SubsetsIndex', fontsize=18)
# plt.title("", fontsize=18)
# ax1.tick_params(axis='x', labelsize=14)
# fig.tight_layout()
# ax1.legend(loc=1)
# ax2.legend(loc=2)
# plt.show()
#%%
def fit_running_mu_R_q_even_q4_even(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_even_q4_even, 1.4, *a) for tau in taus
    )
    return np.array(results)*-1j

def fit_running_mu_R_q_even_q4_odd(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_even_q4_odd, 1.3, F_k, M_psi, a[0]) for tau in taus
    )
    return np.array(results)*1j

def fit_running_mu_R_q_odd_q4_even(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_odd_q4_even, 1.5, F_k, M_psi, *a) for tau in taus
    )
    return np.array(results)*-1j

def fit_running_mu_R_q_odd_q4_odd(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_odd_q4_odd, 1.6, F_k, M_psi, *a) for tau in taus
    )
    return np.array(results)*1j
#%%
plt.rcParams.update({
    "font.size": 18,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 16,
    "ytick.labelsize": 14,
    "legend.fontsize": 16,
    "figure.titlesize": 20
})

fig, axes = plt.subplots(2, 2, figsize=(20, 15), dpi=300)
axes = axes.flatten()

# === Channel 名稱修改 ===
channels = [
    ("$R_{odd,sym}$",  "OI.pickle",  MR_im_odd[h], BR_im_odd[h],  fit_running_mu_R_q_odd_q4_even),
    ("$R_{even,sym}$", "EI.pickle",  MR_im_eve[h], BR_im_eve[h],  fit_running_mu_R_q_even_q4_even),
    ("$R_{odd,anti-sym}$",  "OR.pickle",  MR_re_odd[h], BR_re_odd[h],  fit_running_mu_R_q_odd_q4_odd),
    ("$R_{even,anti-sym}$", "ER.pickle",  MR_re_eve[h], BR_re_eve[h],  fit_running_mu_R_q_even_q4_odd)
]

# === 繪圖 ===
for i, (title, fname, data, data_b, fit_func) in enumerate(channels):
    ax = axes[i]

    with open(f'OneLoopfitting/{conf_name}{kappa_hs[h]}{fname}', 'rb') as file:
        fit = pickle.load(file)

    fit_data = np.array(data)
    fit_data_b = np.array(data_b)

    ax.grid(color='gray', linestyle='--', linewidth=1)
    ax.set_title(rf"{title}")
    ax.set_xlabel(r"$\tau / a$")
    ax.set_ylabel(rf"{title}  $a^{{2}}$")

    # lattice data
    ax.errorbar(
        t_space,
        fit_data,
        tb.Bootstrap_erro(fit_data_b, 1),
        linestyle='',
        marker='s',
        ms=4,
        label="lattice data"
    )

    # one loop fit
    label_str = (
        "one loop fitting (NUMERICAL INTEGRATION)\n"
        rf"$\chi^2$: {fit.chi.real:.2e}"
    )

    # channel-specific info
    if "sym" in title and "odd" in title:
        label_str += (
            "\n"
            rf"$\langle \xi \rangle $: {Mmoment2Gmoment(fit.res[0], n=1, inv=True):.3e} "
            r"$\pm$ "
            f"{tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,0], n=1, inv=True)):.3e}\n"
            rf"$\langle \xi^3 \rangle$: {Mmoment2Gmoment([fit.res[0], fit.res[1]], n=3, inv=True):.3e} "
            r"$\pm$ "
            f"{tb.Bootstrap_erro(Mmoment2Gmoment([fit.boots_res[:,0], fit.boots_res[:,1]], n=3, inv=True)):.3e}"
        )

    elif "anti-sym" in title and "odd" in title:
        label_str += (
            "\n"
            rf"$\langle \xi \rangle $: {Mmoment2Gmoment(fit.res[0], n=1, inv=True):.3e} "
            r"$\pm$ "
            f"{tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,0], n=1, inv=True)):.3e}\n"
            rf"$\langle \xi^3 \rangle $: {Mmoment2Gmoment([fit.res[0], fit.res[1]], n=3, inv=True):.3e} "
            r"$\pm$ "
            f"{tb.Bootstrap_erro(Mmoment2Gmoment([fit.boots_res[:,0], fit.boots_res[:,1]], n=3, inv=True)):.3e}"
        )

    elif "anti-sym" in title and "even" in title:
        label_str += (
            "\n"
            rf"$$\langle \xi^2 \rangle $$: {Mmoment2Gmoment(fit.res[0], n=2, inv=True):.3e} "
            r"$\pm$ "
            f"{tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,0], n=2, inv=True)):.3e}\n"
        )
        
    elif "sym" in title and "even" in title:
        label_str += (
            "\n"
            rf"$a f_k$: {fit.res[0]:.3e} "
            r"$\pm$ "
            f"{tb.Bootstrap_erro(fit.boots_res[:,0]):.3e}\n"
            rf"$a m_\Psi$: {fit.res[1]:.3e} "
            r"$\pm$ "
            f"{tb.Bootstrap_erro(fit.boots_res[:,1]):.3e}"
        )


    # Fit curve + error band
    ax.plot(
        t_space[:-1],
        fit_func(t_space[:-1], *fit.res),
        linestyle='',
        marker='o',
        ms=4,
        label=label_str
    )

    vals = np.array([fit_func(t_spaces[:-1], *params) for params in fit.boots_res])
    mean = fit_func(t_spaces[:-1], *fit.res)
    std = tb.Bootstrap_erro(vals, 0)
    ax.plot(t_spaces[:-1], mean, color='C1')
    ax.fill_between(t_spaces[:-1], mean - std, mean + std, color='C1', alpha=0.2)

    ax.legend(loc='best', frameon=True)

plt.tight_layout()
plt.show()

#%%
from scipy import linalg
import scipy.optimize as opt
#%%
ini1, fin1 = 4, 15
ini2, fin2 = 6, 12
ini3, fin3 = 6, 12
ini4, fin4 = 6, 12
dim = fin1+fin2+fin3+fin4-(ini1+ini2+ini3+ini4)
cov_list = list(BR_im_eve[h][ini1:fin1]) +  list(BR_re_eve[h][ini2:fin2]) +  list(BR_im_odd[h][ini3:fin3]) +  list(BR_re_odd[h][ini4:fin4])
inv_cov_matrix = linalg.pinv(np.cov(np.array(cov_list)))

def global_chisq_OL(params):
    f_M, M_phi, mom1, mom2, mom3 = params 
    
    args_even_im = [f_M, M_phi, mom2]
    args_even_re = [f_M, M_phi, mom2]
    args_odd_im  = [f_M, M_phi, mom1, mom3]
    args_odd_re  = [f_M, M_phi, mom1, mom3]
    
    res_even_im = np.array(MR_im_eve[h])[ini1:fin1] - fit_running_mu_R_q_even_q4_even(t_space[ini1:fin1], *args_even_im)
    res_even_re = np.array(MR_re_eve[h])[ini2:fin2] - fit_running_mu_R_q_even_q4_odd(t_space[ini2:fin2], *args_even_re)
    res_odd_im  = np.array(MR_im_odd[h])[ini3:fin3] - fit_running_mu_R_q_odd_q4_even(t_space[ini3:fin3], *args_odd_im)
    res_odd_re  = np.array(MR_re_odd[h])[ini4:fin4] - fit_running_mu_R_q_odd_q4_odd(t_space[ini4:fin4], *args_odd_re)
    residuals = np.concatenate([res_even_im, res_even_re, res_odd_im, res_odd_re])
    chi2 = np.dot(residuals, np.dot(inv_cov_matrix, residuals))
    
    return chi2 / (dim - 5)
 
p0 = [F_k,M_psi,mom1,mom2,mom3]  
bounds= [(F_k-0.005,F_k+0.005),(M_psi-0.05,M_psi+0.05),(mom1-0.02,mom1+0.02),(mom2-0.01,mom2+0.01),(mom3-1,mom3+1)] 
global_fit = opt.minimize(global_chisq_OL, p0, method='Nelder-Mead', tol=1e-5, bounds=bounds)
print(f"res: {global_fit.x}")
print(f"chi: {global_chisq_OL(global_fit.x)}")
#%%
ini1, fin1 = 4, 10
ini2, fin2 = 7, 16

dim = fin1+fin2-(ini1+ini2)
cov_list = list(BR_im_eve[h][ini1:fin1]) +  list(BR_re_eve[h][ini2:fin2]) 
inv_cov_matrix = linalg.pinv(np.cov(np.array(cov_list)))

def global_chisq_OL(params):
    f_M, M_phi, mom2 = params 
    
    args_even_im = [f_M, M_phi, mom2]
    args_even_re = [f_M, M_phi, mom2]

    
    res_even_im = np.array(MR_im_eve[h])[ini1:fin1] - fit_running_mu_R_q_even_q4_even(t_space[ini1:fin1], *args_even_im)
    res_even_re = np.array(MR_re_eve[h])[ini2:fin2] - fit_running_mu_R_q_even_q4_odd(t_space[ini2:fin2], *args_even_re)

    residuals = np.concatenate([res_even_im, res_even_re])
    chi2 = np.dot(residuals, np.dot(inv_cov_matrix, residuals))
    
    return chi2 / (dim - 3)
 
p0 = [F_k,M_psi,mom2]  
bounds= [(F_k-0.005,F_k+0.005),(M_psi-0.05,M_psi+0.05),(mom2-0.01,mom2+0.01)] 
global_fit = opt.minimize(global_chisq_OL, p0, method='Nelder-Mead', tol=1e-5, bounds=bounds)
print(f"res: {global_fit.x}")
print(f"chi: {global_chisq_OL(global_fit.x)}")
#%%
ini3, fin3 = 6, 12
ini4, fin4 = 6, 12
dim = fin3+fin4-(ini3+ini4)
cov_list = list(BR_im_odd[h][ini3:fin3]) +  list(BR_re_odd[h][ini4:fin4])
inv_cov_matrix = linalg.pinv(np.cov(np.array(cov_list)))

def global_chisq_OL(params):
    mom1, mom3 = params 
    

    args_odd_im  = [F_k, M_psi, mom1, mom3]
    args_odd_re  = [F_k, M_psi, mom1, mom3]
    
    
    res_odd_im  = np.array(MR_im_odd[h])[ini3:fin3] - fit_running_mu_R_q_odd_q4_even(t_space[ini3:fin3], *args_odd_im)
    res_odd_re  = np.array(MR_re_odd[h])[ini4:fin4] - fit_running_mu_R_q_odd_q4_odd(t_space[ini4:fin4], *args_odd_re)
    residuals = np.concatenate([res_odd_im, res_odd_re])
    chi2 = np.dot(residuals, np.dot(inv_cov_matrix, residuals))
    
    return chi2 / (dim - 2)
 
p0 = [mom1,mom3]  
bounds= [(mom1-0.02,mom1+0.02),(mom3-1,mom3+1)] 
global_fit = opt.minimize(global_chisq_OL, p0, method='Nelder-Mead', tol=1e-5, bounds=bounds)
print(f"res: {global_fit.x}")
print(f"chi: {global_chisq_OL(global_fit.x)}")
#%%
ini1, fin1 = 4, 10
ini2, fin2 = 4, 10

ini4, fin4 = 4, 10
dim = fin1+fin2+fin4-(ini1+ini2+ini4)
cov_list = list(BR_im_eve[h][ini1:fin1]) +  list(BR_re_eve[h][ini2:fin2]) +  list(BR_re_odd[h][ini4:fin4])
inv_cov_matrix = linalg.pinv(np.cov(np.array(cov_list)))

def global_chisq_OL(params):
    f_M, M_phi, mom1, mom2, mom3 = params 
    
    args_even_im = [f_M, M_phi, mom2]
    args_even_re = [f_M, M_phi, mom2]

    args_odd_re  = [f_M, M_phi, mom1, mom3]
    
    res_even_im = np.array(MR_im_eve[h])[ini1:fin1] - fit_running_mu_R_q_even_q4_even(t_space[ini1:fin1], *args_even_im)
    res_even_re = np.array(MR_re_eve[h])[ini2:fin2] - fit_running_mu_R_q_even_q4_odd(t_space[ini2:fin2], *args_even_re)

    res_odd_re  = np.array(MR_re_odd[h])[ini4:fin4] - fit_running_mu_R_q_odd_q4_odd(t_space[ini4:fin4], *args_odd_re)
    residuals = np.concatenate([res_even_im, res_even_re, res_odd_re])
    chi2 = np.dot(residuals, np.dot(inv_cov_matrix, residuals))
    
    return chi2 / (dim - 5)
 
p0 = [F_k,M_psi,mom1,mom2,mom3]  
bounds= [(F_k-0.005,F_k+0.005),(M_psi-0.05,M_psi+0.05),(mom1-0.02,mom1+0.02),(mom2-0.01,mom2+0.01),(mom3-1,mom3+1)] 
global_fit = opt.minimize(global_chisq_OL, p0, method='Nelder-Mead', tol=1e-2, bounds=bounds)
print(f"res: {global_fit.x}")
print(f"chi: {global_chisq_OL(global_fit.x)}")
#%%
ini1, fin1 = 4, 10
ini2, fin2 = 4, 10
ini3, fin3 = 4, 10

dim = fin1+fin2+fin3-(ini1+ini2+ini3)
cov_list = list(BR_im_eve[h][ini1:fin1]) +  list(BR_re_eve[h][ini2:fin2]) + list(BR_im_odd[h][ini3:fin3])
inv_cov_matrix = linalg.pinv(np.cov(np.array(cov_list)))

def global_chisq_OL(params):
    f_M, M_phi, mom1, mom2, mom3 = params 
    
    args_even_im = [f_M, M_phi, mom2]
    args_even_re = [f_M, M_phi, mom2]
    args_odd_im  = [f_M, M_phi, mom1, mom3]

    
    res_even_im = np.array(MR_im_eve[h])[ini1:fin1] - fit_running_mu_R_q_even_q4_even(t_space[ini1:fin1], *args_even_im)
    res_even_re = np.array(MR_re_eve[h])[ini2:fin2] - fit_running_mu_R_q_even_q4_odd(t_space[ini2:fin2], *args_even_re)
    res_odd_im  = np.array(MR_im_odd[h])[ini3:fin3] - fit_running_mu_R_q_odd_q4_even(t_space[ini3:fin3], *args_odd_im)
    residuals = np.concatenate([res_even_im, res_even_re, res_odd_im])
    chi2 = np.dot(residuals, np.dot(inv_cov_matrix, residuals))
    
    return chi2 / (dim - 5)
 
p0 = [F_k,M_psi,mom1,mom2,mom3]  
bounds= [(F_k-0.005,F_k+0.005),(M_psi-0.05,M_psi+0.05),(mom1-0.2,mom1+0.2),(mom2-0.01,mom2+0.01),(mom3-1,mom3+1)] 
global_fit = opt.minimize(global_chisq_OL, p0, method='Nelder-Mead', tol=1e-2, bounds=bounds)
print(f"res: {global_fit.x}")
print(f"chi: {global_chisq_OL(global_fit.x)}")
#%%
global_fit_results = global_fit.x
boots_global_fit_results = []
for b_conf in range(20):
    def global_chisq_OL_b(params):
        f_M, M_phi, mom1, mom2, mom3 = params
        
        args_even_im = [f_M, M_phi, mom2]
        args_even_re = [f_M, M_phi, mom2]
        args_odd_im  = [f_M, M_phi, mom1, mom3]
        args_odd_re  = [f_M, M_phi, mom1, mom3]
        
        res_even_im = np.array(BR_im_eve[h])[ini1:fin1,b_conf] - fit_running_mu_R_q_even_q4_even(t_space[ini1:fin1], *args_even_im)
        res_even_re = np.array(BR_re_eve[h])[ini2:fin2,b_conf] - fit_running_mu_R_q_even_q4_odd(t_space[ini2:fin2], *args_even_re)
        res_odd_im  = np.array(BR_im_odd[h])[ini3:fin3,b_conf] - fit_running_mu_R_q_odd_q4_even(t_space[ini3:fin3], *args_odd_im)
        res_odd_re  = np.array(BR_re_odd[h])[ini4:fin4,b_conf] - fit_running_mu_R_q_odd_q4_odd(t_space[ini4:fin4], *args_odd_re)
        residuals = np.concatenate([res_even_im, res_even_re, res_odd_im, res_odd_re])
        chi2 = np.dot(residuals, np.dot(inv_cov_matrix, residuals))
        
        return chi2 / (dim - 5)
    boots_global_fit = opt.minimize(global_chisq_OL_b, p0, method='Nelder-Mead', tol=1e-7, bounds=bounds)
    boots_global_fit_results.append(boots_global_fit.x)
    tb.progress_bar(b_conf, len(BR_im_eve[h][0]))
    
print(f"err: {tb.Bootstrap_erro(np.array(boots_global_fit_results))}")
    
np.savetxt('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'G.pickle', global_fit_results)
np.savetxt('OneLoopfitting/'+conf_name+str(kappa_hs[h])+'Gb.pickle', boots_global_fit_results) 
#%%
# h=0
# fk=3.182*10**-2
# mpsi=0.797
# mu=1.4
# fit_data = np.array(MR_im_eve[h])
# fit_data_b = np.array(BR_im_eve[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{even,Im}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# for mi in [0.15,0.2,0.25]:
#     ax.plot(t_space, R_q_even_q4_even_mu(t_space, mu, fk, mpsi, Mmoment2Gmoment(mi,2)), linestyle='--', marker='o', ms=4,
#             label=f"mom2 = {mi}")
# plt.legend()
# plt.yscale("log")
# plt.show()
# #%%
# fit_data = np.array(MR_im_eve[h])
# fit_data_b = np.array(BR_im_eve[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{even,Im}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# for mi in [0.15,0.2,0.25]:
#     ax.plot(t_space, fit_running_mu_R_q_even_q4_even(t_space, fk, mpsi, Mmoment2Gmoment(mi,2)), linestyle='--', marker='o', ms=4,
#             label=f"mom2 = {mi}")
# plt.legend()
# plt.yscale("log")
# plt.show()
# #%%
# fit_data = np.array(MR_re_eve[h])
# fit_data_b = np.array(BR_re_eve[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{even,Re}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# for mi in [0.15,0.2,0.25]:
#     ax.plot(t_space, -R_q_even_q4_odd_mu(t_space, 2, fk, mpsi, Mmoment2Gmoment(mi,2)), linestyle='--', marker='o', ms=4,
#             label=f"mom2 = {mi}")
# plt.legend()
# plt.show()
# #%%
# fit_data = np.array(MR_re_eve[h])
# fit_data_b = np.array(BR_re_eve[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{even,Re}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# for mi in [0.15,0.2,0.25]:
#     ax.plot(t_space, fit_running_mu_R_q_even_q4_odd(t_space, fk, mpsi, Mmoment2Gmoment(mi,2)), linestyle='--', marker='o', ms=4,
#             label=f"mom2 = {mi}")
# plt.legend()
# plt.show()
# #%%
# fit_data = np.array(MR_im_odd[h])
# fit_data_b = np.array(BR_im_odd[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{odd,Im}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# for mi in [0.01,0.02,0.03]:
#     ax.plot(t_space, R_q_odd_q4_even_mu(t_space, mu, fk, mpsi, Mmoment2Gmoment(mi,1), Mmoment2Gmoment([mi,0.0],3)), linestyle='--', marker='o', ms=4,
#             label=f"mom1 = {mi}, mom3 = 0.0")
# plt.legend()
# plt.show()
# #%%
# fit_data = np.array(MR_im_odd[h])
# fit_data_b = np.array(BR_im_odd[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{odd,Im}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# for mi in [0.01,0.03,0.05]:
#     ax.plot(t_space, R_q_odd_q4_even_mu(t_space, mu, fk, mpsi, Mmoment2Gmoment(0.02,1), Mmoment2Gmoment([0.02,mi],3)), linestyle='--', marker='o', ms=4,
#             label=f"mom1 = 0.02, mom3 = {mi}")
# plt.legend()
# plt.show()
# #%%
# fit_data = np.array(MR_im_odd[h])
# fit_data_b = np.array(BR_im_odd[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{odd,Im}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# for mi in [0.01,0.02,0.03]:
#     ax.plot(t_space, fit_running_mu_R_q_odd_q4_even(t_space, fk, mpsi, Mmoment2Gmoment(mi,1), Mmoment2Gmoment([mi,0.0],3)), linestyle='--', marker='o', ms=4,
#             label=f"mom1 = {mi}, mom3 = 0.0")
# plt.legend()
# plt.show()
# #%%
# fit_data = np.array(MR_im_odd[h])
# fit_data_b = np.array(BR_im_odd[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{odd,Im}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# # ax.plot(t_space, fit_running_mu_R_q_odd_q4_even(t_space, fk, mpsi, Mmoment2Gmoment(0.025,1), Mmoment2Gmoment([0.025,mi],3)), linestyle='--', marker='o', ms=4)
# for mi in [0.0,0.01,0.1]:
#     ax.plot(t_space, fit_running_mu_R_q_odd_q4_even(t_space, fk, mpsi, Mmoment2Gmoment(0.025,1), Mmoment2Gmoment([0.025,mi],3)), linestyle='--', marker='o', ms=4,
#             label=f"mom1 = 0.025, mom3 = {mi}")
# plt.legend()
# plt.show()
# #%%
# fit_data = np.array(MR_re_odd[h])
# fit_data_b = np.array(BR_re_odd[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{odd,Re}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# for mi in [0.01,0.02,0.03]:
#     ax.plot(t_space, -R_q_odd_q4_odd_mu(t_space, mu, fk, mpsi, Mmoment2Gmoment(mi,1), Mmoment2Gmoment([mi,0.0],3)), linestyle='--', marker='o', ms=4,
#             label=f"mom1 = {mi}, mom3 = 0.0")
# plt.legend()
# plt.show()
# #%%
# fit_data = np.array(MR_re_odd[h])
# fit_data_b = np.array(BR_re_odd[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{odd,Re}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# for mi in [0.0,0.01,0.1]:
#     ax.plot(t_space, -R_q_odd_q4_odd_mu(t_space, mu, fk, mpsi, Mmoment2Gmoment(0.02,1), Mmoment2Gmoment([0.02,mi],3)), linestyle='--', marker='o', ms=4,
#             label=f"mom1 = 0.02, mom3 = {mi}")
# plt.legend()
# plt.show()
# #%%
# fit_data = np.array(MR_re_odd[h])
# fit_data_b = np.array(BR_re_odd[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{odd,Re}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# for mi in [0.01,0.02,0.03]:
#     ax.plot(t_space, fit_running_mu_R_q_odd_q4_odd(t_space, fk, mpsi, Mmoment2Gmoment(mi,1), Mmoment2Gmoment([mi,0.0],3)), linestyle='--', marker='o', ms=4,
#             label=f"mom1 = {mi}, mom3 = 0.0")
# plt.legend()
# plt.show()
# #%%
# fit_data = np.array(MR_re_odd[h])
# fit_data_b = np.array(BR_re_odd[h])
# fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
# plt.grid(color='gray', linestyle='--', linewidth=1)
# plt.title("$R_{{odd,Re}}$")
# ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
# for mi in [0.0,0.01,0.1]:
#     ax.plot(t_space, fit_running_mu_R_q_odd_q4_odd(t_space, fk, mpsi, Mmoment2Gmoment(0.025,1), Mmoment2Gmoment([0.025,mi],3)), linestyle='--', marker='o', ms=4,
#             label=f"mom1 = 0.025, mom3 = {mi}")
# plt.legend()
# plt.show()










