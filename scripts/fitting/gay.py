# -*- coding: utf-8 -*-
"""
Created on Tue Oct 14 13:27:23 2025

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

fminv_to_GEV = 1/5.068
latt_space = 0.075 #fm
conf_name = "B452"
Lx = 32
Ntau=21
t_space = np.linspace(0,Ntau-1,Ntau)
t_spaces = np.linspace(0,Ntau-1,20*Ntau)

n_jobs = 8
quad_limit = 100000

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

# beta coefficients in MSbar scheme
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

def Gegenbauer(mu1,n,mu2=2):
    # 2 GeV to mu
    ratio = running_alpha_s(mu2)/running_alpha_s(mu1)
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
    return term1 + term2 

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
    return term1 + term2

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
    return Cw2(Q2, muGeV, tau, alpha_s, CF)*omega2/Q2 #* (1 - p_square*q_square /(6*pq**2))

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
    return Cw3(Q2, muGeV, tau, alpha_s, CF)*omega3/Q2 * (1 - 3*p_square*q_square /(8*pq**2))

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
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)# * (1 - p_square*q_square /(6*pq**2))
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
    omega3 = replacing_omega(3, pq, p_square, q_square, Q2, replacing=False) * (1 - 3*p_square*q_square /(8*pq**2))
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
def Gw0(Q2, mu, tau, omega2, alpha_s, CF):
    term1 = 1/2
    #term2 = (alpha_s * CF) / (4 * pi) * (144 * (tau - 1) - 5 * omega2) / 48 * np.log(mu**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (96 * tau**4)) * (
        48 * (8 * tau - 11) * tau**4
        - 2 * (tau - 1)**2 * (144 * tau**3 + (5 * tau * (tau + 2) - 9) * omega2) * np.log(1 - tau)
        + (tau * (2 * (13 - 6 * tau) * tau - 47) + 18) * tau * omega2
    )
    return term1 + term3

def Gw1(Q2, mu, tau, omega2, alpha_s, CF):
    term1 = 1/4
    #term2 = (alpha_s * CF) / (4 * pi) * (160 * (9 * tau - 7) - 33 * omega2) / 480 * np.log(mu**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (960 * tau**5)) * (
        80 * (tau * (tau * (48 * tau - 43) - 7) - 2) * tau**3
        - 2 * (tau - 1)**2 * (80 * (tau * (18 * tau + 5) + 1) * tau**2 + 
           3 * (tau * (11 * tau * (tau + 2) - 7) - 16) * omega2) * np.log(1 - tau)
        + (96 - tau * (tau * (2 * tau * (48 * tau - 77) + 163) + 102)) * tau * omega2
    )
    return term1 + term3

def Gw2(Q2, mu, tau, alpha_s, CF):
    term1 = 1/8
    #term2 = (alpha_s * CF) / (4 * pi) * (108 * tau - 83) / 48 * np.log(mu**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (96 * tau**4)) * (
        tau * (tau * (2 * tau * (6 * tau * (24 * tau - 17) - 17) - 17) - 18)
        - 2 * (tau - 1)**2 * (tau * (tau * (108 * tau + 47) + 22) + 9) * np.log(1 - tau)
    )
    return term1 + term3

def Gw3(Q2, mu, tau, alpha_s, CF):
    term1 = 1/16
    #term2 = (alpha_s * CF) / (4 * pi) * (720 * tau - 563) / 480 * np.log(mu**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (960 * tau**5)) * (
        tau * (tau * (tau * (2 * tau * (32 * tau * (30 * tau - 19) - 93) - 113) - 42) - 144)
        - 2 * (tau - 1)**2 * (tau * (tau * (tau * (720 * tau + 383) + 226) + 129) + 72) * np.log(1 - tau)
    )
    return term1 + term3

def G0(muGeV, q4, M_phi):
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    muGeV = Q2**0.5 / (latt_space/fminv_to_GEV)
    alpha_s = running_alpha_s(muGeV)
    return Gw0(Q2, muGeV, tau, omega2, alpha_s, CF)/Q2 * Gegenbauer(muGeV, 0)

def G0e(muGeV, q4, M_phi):
    return (G0(muGeV, q4, M_phi) + G0(muGeV, -q4, M_phi))/2

def G0o(muGeV, q4, M_phi):
    return (G0(muGeV, q4, M_phi) - G0(muGeV, -q4, M_phi))/2

def G1(muGeV, q4, M_phi):
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega1 = replacing_omega(1, pq, p_square, q_square, Q2, replacing=False)
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    muGeV = Q2**0.5 / (latt_space/fminv_to_GEV)
    alpha_s = running_alpha_s(muGeV)
    return Gw1(Q2, muGeV, tau, omega2, alpha_s, CF)*omega1/Q2 * Gegenbauer(muGeV, 1)

def G1e(muGeV, q4, M_phi):
    return (G1(muGeV, q4, M_phi) + G1(muGeV, -q4, M_phi))/2

def G1o(muGeV, q4, M_phi):
    return (G1(muGeV, q4, M_phi) - G1(muGeV, -q4, M_phi))/2

def G2(muGeV, q4, M_phi):
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    muGeV = Q2**0.5 / (latt_space/fminv_to_GEV)
    alpha_s = running_alpha_s(muGeV)
    return Gw2(Q2, muGeV, tau, alpha_s, CF)*omega2/Q2 * (1 - p_square*q_square /(6*pq**2)) * Gegenbauer(muGeV, 2)

def G2e(muGeV, q4, M_phi):
    return (G2(muGeV, q4, M_phi) + G2(muGeV, -q4, M_phi))/2

def G2o(muGeV, q4, M_phi):
    return (G2(muGeV, q4, M_phi) - G2(muGeV, -q4, M_phi))/2

def G3(muGeV, q4, M_phi):
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega3 = replacing_omega(3, pq, p_square, q_square, Q2, replacing=False)
    muGeV = Q2**0.5 / (latt_space/fminv_to_GEV)
    alpha_s = running_alpha_s(muGeV)
    return Gw3(Q2, muGeV, tau, alpha_s, CF)*omega3/Q2 * (1 - 3*p_square*q_square /(8*pq**2))  * Gegenbauer(muGeV, 3)

def G3e(muGeV, q4, M_phi):
    return (G3(muGeV, q4, M_phi) + G3(muGeV, -q4, M_phi))/2

def G3o(muGeV, q4, M_phi):
    return (G3(muGeV, q4, M_phi) - G3(muGeV, -q4, M_phi))/2

def TG0(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G0, muGeV, M_phi)

def TG1(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G1, muGeV, M_phi)

def TG2(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G2, muGeV, M_phi)

def TG3(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G3, muGeV, M_phi)

def TG0e(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G0e, muGeV, M_phi)

def TG1e(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G1e, muGeV, M_phi)

def TG2e(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G2e, muGeV, M_phi)

def TG3e(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G3e, muGeV, M_phi)

def TG0o(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G0o, muGeV, M_phi)

def TG1o(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G1o, muGeV, M_phi)

def TG2o(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G2o, muGeV, M_phi)

def TG3o(muGeV, tau, M_phi):
    return C_Integrand_scalar_mu(tau, 1, G3o, muGeV, M_phi)
#%%
from matplotlib.colors import Normalize
from matplotlib import cm
mu_spaces = np.linspace(1, 5, 20)
M_psi = 0.8
t_space=np.linspace(5, 15, 10) 

def fun_mu_0(mu, tau):
    res = []
    for i in range(len(mu)):
        C_mu = (TC0e(mu[i], tau, M_psi) + 1/5* TC2e(mu[i], tau, M_psi)) * Gegenbauer(mu[i], 0)
        res.append(C_mu)
    return np.array(res)

def fun_mu_2(mu, tau):
    res = []
    for i in range(len(mu)):
        C_mu = 12/35*TC2e(mu[i], tau, M_psi) * Gegenbauer(mu[i], 2, 0.8) 
        res.append(C_mu)
    return np.array(res)


# normalize tau and shrink color range
tau_min = np.min(t_space)
tau_max = np.max(t_space)
norm = Normalize(tau_min, tau_max)

def truncate_colormap(cmap, minval=0.2, maxval=0.8, n=256):
    new_cmap = cm.colors.LinearSegmentedColormap.from_list(
        f'trunc({cmap.name},{minval:.2f},{maxval:.2f})',
        cmap(np.linspace(minval, maxval, n))
    )
    return new_cmap

base_cmap = cm.get_cmap('Oranges')
cmap = truncate_colormap(base_cmap, 0.2, 0.8)

fig, ax = plt.subplots(figsize=(9, 6))
for tau in t_space:
    fvals = fun_mu_0(mu_spaces, tau)
    color = cmap(norm(tau))
    fvals_tree = T0e(tau, M_psi) + 1/5 * T2e(tau, M_psi)
    f_norm = (fvals - fvals_tree) / fvals_tree * 100
    ax.plot(
        mu_spaces,
        f_norm,
        linestyle='-',
        ms=4,
        color=color,
        alpha=0.5,
    )
ax.plot([], [], color=color, linestyle='-', label='C0')
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cbar = plt.colorbar(sm, ax=ax)
cbar.set_label(r'$\tau$', fontsize=14)

base_cmap = cm.get_cmap('Blues')
cmap = truncate_colormap(base_cmap, 0.2, 0.8)

for tau in t_space:
    fvals = fun_mu_2(mu_spaces, tau)
    color = cmap(norm(tau))
    fvals_tree = 12/35 * T2e(tau, M_psi)
    f_norm = (fvals - fvals_tree) / fvals_tree * 100
    ax.plot(
        mu_spaces,
        f_norm,
        linestyle='-',
        ms=4,
        color=color,
        alpha=0.5,
    )
ax.plot([], [], color=color, linestyle='-', label='C2')
# labels
ax.set_xlabel(r'$\mu$ [GeV]', fontsize=14)
# ax.set_ylabel(r'$C(\mu)\,(\alpha(\mu)/\alpha(2))^{\beta}$', fontsize=14)
ax.set_ylabel(r'one-loop correction %', fontsize=14)
# colorbar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cbar = plt.colorbar(sm, ax=ax)
cbar.set_label(r'$\tau$', fontsize=14)

plt.tight_layout()
plt.legend(loc=0)
plt.show()
#%%
from matplotlib.colors import Normalize
from matplotlib import cm
mu_spaces = np.linspace(1, 5, 20)
M_psi = 0.8
t_space=np.linspace(5, 15, 10) 

def fun_mu_0(mu, tau):
    res = []
    for i in range(len(mu)):
        C_mu = (3/5*TC1e(mu[i], tau, M_psi) + 1/5* TC3e(mu[i], tau, M_psi)) * Gegenbauer(mu[i], 1)
        res.append(C_mu)
    return np.array(res)

def fun_mu_2(mu, tau):
    res = []
    for i in range(len(mu)):
        C_mu = 12/35*TC2e(mu[i], tau, M_psi) * Gegenbauer(mu[i], 2, 0.8) 
        res.append(C_mu)
    return np.array(res)


# normalize tau and shrink color range
tau_min = np.min(t_space)
tau_max = np.max(t_space)
norm = Normalize(tau_min, tau_max)

def truncate_colormap(cmap, minval=0.2, maxval=0.8, n=256):
    new_cmap = cm.colors.LinearSegmentedColormap.from_list(
        f'trunc({cmap.name},{minval:.2f},{maxval:.2f})',
        cmap(np.linspace(minval, maxval, n))
    )
    return new_cmap

base_cmap = cm.get_cmap('Oranges')
cmap = truncate_colormap(base_cmap, 0.2, 0.8)

fig, ax = plt.subplots(figsize=(9, 6))
for tau in t_space:
    fvals = fun_mu_0(mu_spaces, tau)
    color = cmap(norm(tau))
    fvals_tree = T0e(tau, M_psi) + 1/5 * T2e(tau, M_psi)
    f_norm = (fvals - fvals_tree) / fvals_tree * 100
    ax.plot(
        mu_spaces,
        f_norm,
        linestyle='-',
        ms=4,
        color=color,
        alpha=0.5,
    )
ax.plot([], [], color=color, linestyle='-', label='C1')
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cbar = plt.colorbar(sm, ax=ax)
cbar.set_label(r'$\tau$', fontsize=14)

base_cmap = cm.get_cmap('Blues')
cmap = truncate_colormap(base_cmap, 0.2, 0.8)

for tau in t_space:
    fvals = fun_mu_2(mu_spaces, tau)
    color = cmap(norm(tau))
    fvals_tree = 12/35 * T2e(tau, M_psi)
    f_norm = (fvals - fvals_tree) / fvals_tree * 100
    ax.plot(
        mu_spaces,
        f_norm,
        linestyle='-',
        ms=4,
        color=color,
        alpha=0.5,
    )
ax.plot([], [], color=color, linestyle='-', label='C3')
# labels
ax.set_xlabel(r'$\mu$ [GeV]', fontsize=14)
# ax.set_ylabel(r'$C(\mu)\,(\alpha(\mu)/\alpha(2))^{\beta}$', fontsize=14)
ax.set_ylabel(r'one-loop correction %', fontsize=14)
# colorbar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cbar = plt.colorbar(sm, ax=ax)
cbar.set_label(r'$\tau$', fontsize=14)

plt.tight_layout()
plt.legend(loc=0)
plt.show()
#%%
from matplotlib.colors import Normalize
from matplotlib import cm
mu_spaces = np.linspace(1, 5, 20)
M_psi = 0.8


def fun_mu_0(mu, tau):
    res = []
    for i in range(len(mu)):
        C_mu = C0e(mu[i], tau, M_psi)
        res.append(C_mu)
    return np.array(res)

def fun_mu_2(mu, tau):
    res = []
    for i in range(len(mu)):
        C_mu = C2e(mu[i], tau, M_psi)
        res.append(C_mu)
    return np.array(res)

q_max = 0.4*np.pi
k_space = np.linspace(0, q_max, 2*Ntau+1)
# normalize tau and shrink color range
tau_min = np.min(k_space)
tau_max = np.max(k_space)
norm = Normalize(tau_min, tau_max)

def truncate_colormap(cmap, minval=0.2, maxval=0.8, n=256):
    new_cmap = cm.colors.LinearSegmentedColormap.from_list(
        f'trunc({cmap.name},{minval:.2f},{maxval:.2f})',
        cmap(np.linspace(minval, maxval, n))
    )
    return new_cmap

base_cmap = cm.get_cmap('Oranges')
cmap = truncate_colormap(base_cmap, 0.2, 0.8) 

fig, ax = plt.subplots(figsize=(9, 6))
for q4 in k_space:
    fvals = fun_mu_0(mu_spaces, q4)
    color = cmap(norm(q4))
    f_norm = (fvals - R0e(q4, M_psi)) / R0e(q4, M_psi) * 100
    ax.plot(
        mu_spaces,
        f_norm,
        linestyle='-',
        ms=4,
        color=color,
        alpha=0.5,
    )
ax.plot([], [], color=color, linestyle='-', label='C0')
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cbar = plt.colorbar(sm, ax=ax)

base_cmap = cm.get_cmap('Blues')
cmap = truncate_colormap(base_cmap, 0.2, 0.8)

# for q4 in k_space:
#     fvals = fun_mu_2(mu_spaces, q4)
#     color = cmap(norm(q4))
#     f_norm = (fvals - R2e(q4, M_psi)) / R2e(q4, M_psi) * 100
#     ax.plot(
#         mu_spaces,
#         f_norm,
#         linestyle='-',
#         ms=4,
#         color=color,
#         alpha=0.5,
#     )

# labels
ax.set_xlabel(r'$\mu$ [GeV]', fontsize=14)
# ax.set_ylabel(r'$C(\mu)\,(\alpha(\mu)/\alpha(2))^{\beta}$', fontsize=14)
ax.set_ylabel(r'one-loop correction %', fontsize=14)
# colorbar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cbar = plt.colorbar(sm, ax=ax)
cbar.set_label(r'$q_4$', fontsize=14)
plt.legend(loc=0)
plt.tight_layout()
plt.show()
#%%
from matplotlib.colors import Normalize
from matplotlib import cm
mu_spaces = np.linspace(1, 5, 20)
M_psi = 0.8


def fun_mu_0(mu, tau):
    res = []
    for i in range(len(mu)):
        C_mu = C0e(mu[i], tau, M_psi) * Gegenbauer(mu[i], 0)
        res.append(C_mu)
    return np.array(res)

def fun_mu_2(mu, tau):
    res = []
    for i in range(len(mu)):
        C_mu = C2e(mu[i], tau, M_psi) * Gegenbauer(mu[i], 2)
        res.append(C_mu)
    return np.array(res)

q_max = 0.4*np.pi
k_space = np.linspace(-q_max, q_max, 2*Ntau+1)
# normalize tau and shrink color range
tau_min = np.min(k_space)
tau_max = np.max(k_space)
norm = Normalize(tau_min, tau_max)

def truncate_colormap(cmap, minval=0.2, maxval=0.8, n=256):
    new_cmap = cm.colors.LinearSegmentedColormap.from_list(
        f'trunc({cmap.name},{minval:.2f},{maxval:.2f})',
        cmap(np.linspace(minval, maxval, n))
    )
    return new_cmap

base_cmap = cm.get_cmap('Oranges')
cmap = truncate_colormap(base_cmap, 0.2, 0.8)

fig, ax = plt.subplots(figsize=(9, 6))
for tau in t_space:
    fvals = fun_mu_0(mu_spaces, tau)
    color = cmap(norm(tau))
    f_norm = (fvals) / fvals[0]
    ax.plot(
        mu_spaces,
        f_norm,
        linestyle='-',
        ms=4,
        color=color,
        alpha=0.5,
    )

base_cmap = cm.get_cmap('Blues')
cmap = truncate_colormap(base_cmap, 0.2, 0.8)

for tau in t_space:
    fvals = fun_mu_2(mu_spaces, tau)
    color = cmap(norm(tau))
    f_norm = (fvals) / fvals[0]
    ax.plot(
        mu_spaces,
        f_norm,
        linestyle='-',
        ms=4,
        color=color,
        alpha=0.5,
    )

# labels
ax.set_xlabel(r'$\mu$ [GeV]', fontsize=14)
# ax.set_ylabel(r'$C(\mu)\,(\alpha(\mu)/\alpha(2))^{\beta}$', fontsize=14)
ax.set_ylabel(r'one-loop correction %', fontsize=14)
# colorbar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cbar = plt.colorbar(sm, ax=ax)
cbar.set_label(r'$q_4$', fontsize=14)

plt.tight_layout()
plt.show()
#%%
# import scipy.optimize as opt
# phi = 0.8
# cutoff = 0.0

# rlistIe=[]
# mulistIe=[]
# for tau in t_space:    
#     def fmin(muGeV):
#         tree = T0e(tau, phi)
#         delta = TC0e(muGeV, tau, phi) - tree
#         res1 = abs(delta)/tree
#         tree = T2e(tau, phi)
#         delta = TC2e(muGeV, tau, phi) - tree
#         res2 = abs(delta)/tree
#         if res1 + res2 < 2*cutoff :
#             return 2*cutoff + 1e-4*abs(muGeV - 2)
#         else :
#             return res1 + res2
#     result = opt.minimize(fmin, x0=2, tol=1e-5, bounds=[(0,4)], method='Nelder-Mead')
#     print(result.x)
#     rlistIe.append(fmin(result.x[0]))
#     mulistIe.append(result.x[0])
# #%%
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
# plt.title(r'$R_{{even,sym}}$', fontsize=18)
# ax1.tick_params(axis='x', labelsize=14)
# fig.tight_layout()

# plt.show()
# #%%
# rlistIo=[]
# mulistIo=[]
# for tau in t_space:    
#     def fmin(muGeV):
#         tree = T1e(tau, phi)
#         delta = TC1e(muGeV, tau, phi) - tree
#         res1 = abs(delta/tree)
#         tree = T3e(tau, phi)
#         delta = TC3e(muGeV, tau, phi) - tree
#         res2 = abs(delta/tree)
#         if res1 + res2 < 2*cutoff :
#             return 2*cutoff + 1e-4*abs(muGeV - 2)
#         else :
#             return res1 + res2
#     result = opt.minimize(fmin, x0=2, tol=1e-5, bounds=[(0,4)], method='Nelder-Mead')
#     print(result.x)
#     rlistIo.append(fmin(result.x[0]))
#     mulistIo.append(result.x[0])
# #%%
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
# plt.title(r'$R_{{odd,sym}}$', fontsize=18)
# ax1.tick_params(axis='x', labelsize=14)
# fig.tight_layout()

# plt.show()
# #%%
# rlistRo=[]
# mulistRo=[]
# for tau in t_space:    
#     def fmin(muGeV):
#         tree = T1o(tau, phi)
#         delta = TC1o(muGeV, tau, phi) - tree
#         res1 = abs(delta/tree)
#         tree = T3o(tau, phi)
#         delta = TC3o(muGeV, tau, phi) - tree
#         res2 = abs(delta/tree)
#         if res1 + res2 < 2*cutoff :
#             return 2*cutoff + 1e-4*abs(muGeV - 2)
#         else :
#             return res1 + res2
#     result = opt.minimize(fmin, x0=2, tol=1e-5, bounds=[(0,4)], method='Nelder-Mead')
#     print(result.x)
#     rlistRo.append(fmin(result.x[0]))
#     mulistRo.append(result.x[0])
# #%%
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
# plt.title(r'$R_{{odd,anti-sym}}$', fontsize=18)
# ax1.tick_params(axis='x', labelsize=14)
# fig.tight_layout()

# plt.show()
#%%