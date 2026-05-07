# -*- coding: utf-8 -*-
"""
author: s9503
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
from scipy.integrate import quad
from joblib import Parallel, delayed

fminv_to_GEV = 1/5.068
latt_space = 0.075 #fm
conf_name = "B452"
Ek = 0.288 #latt_unit p = 1
Lx = 32
Ntau=21
quad_limit = 100000
mu_spaces = np.linspace(1, 5, 20)
q_max = 1*np.pi
k_space = np.linspace(-q_max, q_max, 2*Ntau+1)
t_space = np.linspace(0,Ntau-1,Ntau)
t_spaces = np.linspace(0,Ntau-1,20*Ntau)

q3 = 1 *2 *np.pi /Lx  # pe=(0,0,1) pm=(1,0,-1) -> p=(1,0,0) q=1/2(-1,0,2)
pq_3d = -0.5 *2 *np.pi /Lx *2 *np.pi /Lx # will flip sign
CF = 4/3 # Nc**2 - 1 / 2*Nc
p_square_3d = 1 *2 *np.pi /Lx *2 *np.pi /Lx
q_square_3d = (1 + 1/4) *2 *np.pi /Lx *2 *np.pi /Lx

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

def Gegenbauer(mu1,n,mu2=3):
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
from matplotlib.colors import Normalize
from matplotlib import cm

M_phi = 0.8

def tree(q4):
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    return 1/2 / Q2

def log_mu(q4, muGeV):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = (2*pq/Q2)**2
    term2 = (alpha_s * CF) / (4 * pi) * (144 * (tau - 1) - 5 * omega2) / 48 * np.log(muGeV**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    return term2 / Q2

def log_mus(q4, muGeV):
    return (log_mu(q4, muGeV) + log_mu(-q4, muGeV))/2

def const(q4, muGeV):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = (2*pq/Q2)**2
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (96 * tau**4)) * (
        48 * (8 * tau - 11) * tau**4
        - 2 * (tau - 1)**2 * (144 * tau**3 + (5 * tau * (tau + 2) - 9) * omega2) * np.log(1 - tau)
        + (tau * (2 * (13 - 6 * tau) * tau - 47) + 18) * tau * omega2
    )
    return term3 / Q2

def consts(q4, muGeV):
    return (const(q4, muGeV) + const(-q4, muGeV))/2

muGeV = 3
q4 = np.linspace(-np.pi, np.pi, 1000)

y_tree = np.array([tree(x) for x in q4])
y_log  = np.array([log_mus(x, muGeV) for x in q4])
y_const= np.array([consts(x, muGeV) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_log,  label='term2')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_log + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'')
ax.set_title(rf'mu = {muGeV}')
ax.legend()
ax.grid(True)
#%%
muGeV = 3.0
tau = 10
q4 = np.linspace(-10*np.pi, 10*np.pi, 10001)

y_tree = np.array([tree(x) *np.cos(x*tau) for x in q4])
y_log  = np.array([log_mus(x, muGeV) *np.cos(x*tau) for x in q4])
y_const= np.array([consts(x, muGeV) *np.cos(x*tau) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_log,  label='term2')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_log + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'*np.cos(q4*tau)')
ax.legend()
ax.grid(True)
ax.set_title(f'mu = {muGeV}, tau = {tau}')
plt.tight_layout()
plt.show()

ff_tree = sum(y_tree)
ff_totl = sum(y_tree + y_log + y_const)
corr = abs(ff_totl - ff_tree)/ff_tree
print('one-loop correction')
print(f'mu = {muGeV}, tau = {tau}')
print('Summation',corr*100)
cf_term1 = C_Integrand_scalar(tau, 1, tree)
cf_term2 = C_Integrand_scalar(tau, 1, log_mus, muGeV)
cf_term3 = C_Integrand_scalar(tau, 1, consts, muGeV)
corr_c = abs(cf_term2 + cf_term3)/cf_term1.real
print('Contour integral',corr_c*100)
#%%
def const_g(q4):
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = (2*pq/Q2)**2
    muGeV = (Q2 / (latt_space/fminv_to_GEV)**2)**0.5
    alpha_s = running_alpha_s(muGeV)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (96 * tau**4)) * (
        48 * (8 * tau - 11) * tau**4
        - 2 * (tau - 1)**2 * (144 * tau**3 + (5 * tau * (tau + 2) - 9) * omega2) * np.log(1 - tau)
        + (tau * (2 * (13 - 6 * tau) * tau - 47) + 18) * tau * omega2
    )
    return term3 / Q2

def const_gs(q4):
    return (const_g(q4) + const_g(-q4))/2

q4 = np.linspace(-np.pi, np.pi, 1000)

y_tree = np.array([tree(x) for x in q4])
y_const= np.array([const_gs(x) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')

ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'')
ax.set_title('mu = Q')
ax.legend()
ax.grid(True)
#%%
tau = 10
q4 = np.linspace(-10*np.pi, 10*np.pi, 10001)

y_tree = np.array([tree(x) *np.cos(x*tau) for x in q4])
y_const= np.array([const_gs(x) *np.cos(x*tau) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'*np.cos(q4*tau)')
ax.legend()
ax.grid(True)
ax.set_title(f'mu = Q, tau = {tau}')
plt.tight_layout()
plt.show()

ff_tree = sum(y_tree)
ff_const = sum(y_const)
corr = abs(ff_const.real)/ff_tree
print('one-loop correction')
print(f'mu = Q, tau = {tau}')
print('Summation',corr*100)
cf_term1 = C_Integrand_scalar(tau, 1, tree)
cf_term3 = C_Integrand_scalar(tau, 1, const_gs)
corr_c = abs(cf_term3.real)/cf_term1.real
print('Contour integral',corr_c*100)

#%%
"""C2 sym"""
from matplotlib.colors import Normalize
from matplotlib import cm

M_phi = 0.8

def tree(q4):
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega2 = (2*pq/Q2)**2
    return 1/8 / Q2 * omega2

def trees(q4):
    return (tree(q4) + tree(-q4))/2

def log_mu(q4, muGeV):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = (2*pq/Q2)**2
    term2 = (alpha_s * CF) / (4 * pi) * (108 * tau - 83) / 48 * np.log(muGeV**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    return term2 / Q2 * omega2

def log_mus(q4, muGeV):
    return (log_mu(q4, muGeV) + log_mu(-q4, muGeV))/2

def const(q4, muGeV):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega2 = (2*pq/Q2)**2
    tau = -q_square /Q2
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (96 * tau**4)) * (
        tau * (tau * (2 * tau * (6 * tau * (24 * tau - 17) - 17) - 17) - 18)
        - 2 * (tau - 1)**2 * (tau * (tau * (108 * tau + 47) + 22) + 9) * np.log(1 - tau)
    )
    return term3 / Q2 * omega2

def consts(q4, muGeV):
    return (const(q4, muGeV) + const(-q4, muGeV))/2

muGeV = 1.5
q4 = np.linspace(-np.pi, np.pi, 1000)

y_tree = np.array([trees(x) for x in q4])
y_log  = np.array([log_mus(x, muGeV) for x in q4])
y_const= np.array([consts(x, muGeV) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_log,  label='term2')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_log + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'')
ax.set_title(rf'mu = {muGeV}')
ax.legend()
ax.grid(True)
#%%
muGeV = 3
tau = 10
q4 = np.linspace(-10*np.pi, 10*np.pi, 100001)

y_tree = np.array([trees(x) *np.cos(x*tau) for x in q4])
y_log  = np.array([log_mus(x, muGeV) *np.cos(x*tau) for x in q4])
y_const= np.array([consts(x, muGeV) *np.cos(x*tau) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_log,  label='term2')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_log + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'*np.cos(q4*tau)')
ax.legend()
ax.grid(True)
ax.set_title(f'mu = {muGeV}, tau = {tau}')
plt.tight_layout()
plt.show()

ff_tree = sum(y_tree)
ff_totl = sum(y_tree + y_log + y_const)
corr = abs(ff_totl - ff_tree)/ff_tree
print('one-loop correction')
print(f'mu = {muGeV}, tau = {tau}')
print('Summation',corr*100)
cf_term1 = C_Integrand_scalar(tau, 1, trees)
cf_term2 = C_Integrand_scalar(tau, 1, log_mus, muGeV)
cf_term3 = C_Integrand_scalar(tau, 1, consts, muGeV)
corr_c = abs(cf_term1 - (cf_term1 + cf_term2 + cf_term3) * Gegenbauer(muGeV, 2))/cf_term1.real
print('Contour integral',corr_c*100)
#%%
def tree_g(q4):
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega2 = (2*pq/Q2)**2
    muGeV = (Q2 / (latt_space/fminv_to_GEV)**2)**0.5
    return 1/8 / Q2 * omega2 * Gegenbauer(muGeV,2)

def tree_gs(q4):
    return (tree_g(q4) + tree_g(-q4))/2

def const_g(q4):
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = (2*pq/Q2)**2
    muGeV = (Q2 / (latt_space/fminv_to_GEV)**2)**0.5
    alpha_s = running_alpha_s(muGeV)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (96 * tau**4)) * (
        tau * (tau * (2 * tau * (6 * tau * (24 * tau - 17) - 17) - 17) - 18)
        - 2 * (tau - 1)**2 * (tau * (tau * (108 * tau + 47) + 22) + 9) * np.log(1 - tau)
    )
    return term3 / Q2 * omega2 * Gegenbauer(muGeV,2)

def const_gs(q4):
    return (const_g(q4) + const_g(-q4))/2

q4 = np.linspace(-np.pi, np.pi, 1000)

y_tree = np.array([tree_gs(x) for x in q4])
y_const= np.array([const_gs(x) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')

ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'')
ax.set_title('mu = Q')
ax.legend()
ax.grid(True)
#%%
tau = 10
q4 = np.linspace(-10*np.pi, 10*np.pi, 100001)

y_tree = np.array([tree_gs(x) *np.cos(x*tau) for x in q4])
y_const= np.array([const_gs(x) *np.cos(x*tau) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'*np.cos(q4*tau)')
ax.legend()
ax.grid(True)
ax.set_title(f'mu = Q, tau = {tau}')
plt.tight_layout()
plt.show()

ff_tree = sum(y_tree)
ff_const = sum(y_const)
corr = abs(ff_const.real)/ff_tree
print('one-loop correction')
print(f'mu = Q, tau = {tau}')
print('Summation',corr*100)
cf_term1s = C_Integrand_scalar(tau, 1, trees)
cf_term1 = C_Integrand_scalar(tau, 1, tree_gs)
cf_term3 = C_Integrand_scalar(tau, 1, const_gs)
corr_c = abs(cf_term1 + cf_term3 - cf_term1s)/cf_term1s.real
print('Contour integral',corr_c*100)
#%%
"""C1 sym"""
from matplotlib.colors import Normalize
from matplotlib import cm

M_phi = 0.8

def tree(q4):
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega = (2*pq/Q2)
    return 1/4 / Q2 * omega

def trees(q4):
    return (tree(q4) + tree(-q4))/2

def log_mu(q4, muGeV):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = (2*pq/Q2)**2
    omega = (2*pq/Q2)
    term2 = (alpha_s * CF) / (4 * pi) * (160 * (9 * tau - 7) - 33 * omega2) / 480 * np.log(muGeV**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    return term2 / Q2 * omega

def log_mus(q4, muGeV):
    return (log_mu(q4, muGeV) + log_mu(-q4, muGeV))/2

def const(q4, muGeV):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega2 = (2*pq/Q2)**2
    omega = (2*pq/Q2)
    tau = -q_square /Q2
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (960 * tau**5)) * (
        80 * (tau * (tau * (48 * tau - 43) - 7) - 2) * tau**3
        - 2 * (tau - 1)**2 * (80 * (tau * (18 * tau + 5) + 1) * tau**2 + 
           3 * (tau * (11 * tau * (tau + 2) - 7) - 16) * omega2) * np.log(1 - tau)
        + (96 - tau * (tau * (2 * tau * (48 * tau - 77) + 163) + 102)) * tau * omega2
    )
    return term3 / Q2 * omega

def consts(q4, muGeV):
    return (const(q4, muGeV) + const(-q4, muGeV))/2

muGeV = 1.5
q4 = np.linspace(-np.pi, np.pi, 1000)

y_tree = np.array([trees(x) for x in q4])
y_log  = np.array([log_mus(x, muGeV) for x in q4])
y_const= np.array([consts(x, muGeV) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_log,  label='term2')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_log + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'')
ax.set_title(rf'mu = {muGeV}')
ax.legend()
ax.grid(True)
#%%
muGeV = 3
tau = 10
q4 = np.linspace(-1*np.pi, 1*np.pi, 100001)

y_tree = np.array([trees(x) *np.cos(x*tau) for x in q4])
y_log  = np.array([log_mus(x, muGeV) *np.cos(x*tau) for x in q4])
y_const= np.array([consts(x, muGeV) *np.cos(x*tau) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_log,  label='term2')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_log + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'*np.cos(q4*tau)')
ax.legend()
ax.grid(True)
ax.set_title(f'mu = {muGeV}, tau = {tau}')
plt.tight_layout()
plt.show()

ff_tree = sum(y_tree)
ff_totl = sum(y_tree + y_log + y_const)
corr = abs(ff_totl - ff_tree)/ff_tree
print('one-loop correction')
print(f'mu = {muGeV}, tau = {tau}')
print('Summation',corr*100)
cf_term1 = C_Integrand_scalar(tau, 1, trees)
cf_term2 = C_Integrand_scalar(tau, 1, log_mus, muGeV)
cf_term3 = C_Integrand_scalar(tau, 1, consts, muGeV)
corr_c = abs(cf_term1 - (cf_term1 + cf_term2 + cf_term3) * Gegenbauer(muGeV, 1))/cf_term1.real
print('Contour integral',corr_c*100)
#%%
def tree_g(q4):
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega = (2*pq/Q2)
    muGeV = (Q2 / (latt_space/fminv_to_GEV)**2)**0.5
    return 1/4 / Q2 * omega * Gegenbauer(muGeV,1)

def tree_gs(q4):
    return (tree_g(q4) + tree_g(-q4))/2

def const_g(q4):
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = (2*pq/Q2)**2
    muGeV = (Q2 / (latt_space/fminv_to_GEV)**2)**0.5
    alpha_s = running_alpha_s(muGeV)
    omega2 = (2*pq/Q2)**2
    omega = (2*pq/Q2)
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (960 * tau**5)) * (
        80 * (tau * (tau * (48 * tau - 43) - 7) - 2) * tau**3
        - 2 * (tau - 1)**2 * (80 * (tau * (18 * tau + 5) + 1) * tau**2 + 
           3 * (tau * (11 * tau * (tau + 2) - 7) - 16) * omega2) * np.log(1 - tau)
        + (96 - tau * (tau * (2 * tau * (48 * tau - 77) + 163) + 102)) * tau * omega2
    )
    return term3 / Q2 * omega * Gegenbauer(muGeV,1)

def const_gs(q4):
    return (const_g(q4) + const_g(-q4))/2

q4 = np.linspace(-np.pi, np.pi, 1000)

y_tree = np.array([tree_gs(x) for x in q4])
y_const= np.array([const_gs(x) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')

ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'')
ax.set_title('mu = Q')
ax.legend()
ax.grid(True)
#%%
tau = 10
q4 = np.linspace(-10*np.pi, 10*np.pi, 100001)

y_tree = np.array([tree_gs(x) *np.cos(x*tau) for x in q4])
y_const= np.array([const_gs(x) *np.cos(x*tau) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'*np.cos(q4*tau)')
ax.legend()
ax.grid(True)
ax.set_title(f'mu = Q, tau = {tau}')
plt.tight_layout()
plt.show()

ff_tree = sum(y_tree)
ff_const = sum(y_const)
corr = abs(ff_const.real)/ff_tree
print('one-loop correction')
print(f'mu = Q, tau = {tau}')
print('Summation',corr*100)
cf_term1s = C_Integrand_scalar(tau, 1, trees)
cf_term1 = C_Integrand_scalar(tau, 1, tree_gs)
cf_term3 = C_Integrand_scalar(tau, 1, const_gs)
corr_c = abs(cf_term1 + cf_term3 - cf_term1s)/cf_term1s.real
print('Contour integral',corr_c*100)
#%%
"""C3 sym"""
from matplotlib.colors import Normalize
from matplotlib import cm

M_phi = 0.8

def tree(q4):
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega3 = (2*pq/Q2)**3
    return 1/16 / Q2 * omega3

def trees(q4):
    return (tree(q4) + tree(-q4))/2

def log_mu(q4, muGeV):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega3 = (2*pq/Q2)**3
    term2 = (alpha_s * CF) / (4 * pi) * (720 * tau - 563) / 480 * np.log(muGeV**2 *(latt_space/fminv_to_GEV)**2 / Q2)
    return term2 / Q2 * omega3

def log_mus(q4, muGeV):
    return (log_mu(q4, muGeV) + log_mu(-q4, muGeV))/2

def const(q4, muGeV):
    alpha_s = running_alpha_s(muGeV)
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega3 = (2*pq/Q2)**3
    tau = -q_square /Q2
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (960 * tau**5)) * (
        tau * (tau * (tau * (2 * tau * (32 * tau * (30 * tau - 19) - 93) - 113) - 42) - 144)
        - 2 * (tau - 1)**2 * (tau * (tau * (tau * (720 * tau + 383) + 226) + 129) + 72) * np.log(1 - tau)
    )
    return term3 / Q2 * omega3

def consts(q4, muGeV):
    return (const(q4, muGeV) + const(-q4, muGeV))/2

muGeV = 3.0
q4 = np.linspace(-np.pi, np.pi, 1000)

y_tree = np.array([trees(x) for x in q4])
y_log  = np.array([log_mus(x, muGeV) for x in q4])
y_const= np.array([consts(x, muGeV) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_log,  label='term2')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_log + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'')
ax.set_title(rf'mu = {muGeV}')
ax.legend()
ax.grid(True)
#%%
muGeV = 3
tau = 10
q4 = np.linspace(-1*np.pi, 1*np.pi, 100001)

y_tree = np.array([trees(x) *np.cos(x*tau) for x in q4])
y_log  = np.array([log_mus(x, muGeV) *np.cos(x*tau) for x in q4])
y_const= np.array([consts(x, muGeV) *np.cos(x*tau) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_log,  label='term2')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_log + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'*np.cos(q4*tau)')
ax.legend()
ax.grid(True)
ax.set_title(f'mu = {muGeV}, tau = {tau}')
plt.tight_layout()
plt.show()

ff_tree = sum(y_tree)
ff_totl = sum(y_tree + y_log + y_const)
corr = abs(ff_totl - ff_tree)/ff_tree
print('one-loop correction')
print(f'mu = {muGeV}, tau = {tau}')
print('Summation',corr*100)
cf_term1 = C_Integrand_scalar(tau, 1, trees)
cf_term2 = C_Integrand_scalar(tau, 1, log_mus, muGeV)
cf_term3 = C_Integrand_scalar(tau, 1, consts, muGeV)
corr_c = abs(cf_term1 - (cf_term1 + cf_term2 + cf_term3) * Gegenbauer(muGeV, 3))/cf_term1.real
print('Contour integral',corr_c*100)
#%%
def tree_g(q4):
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    omega3 = (2*pq/Q2)**3
    muGeV = (Q2 / (latt_space/fminv_to_GEV)**2)**0.5
    return 1/16 / Q2 * omega3 * Gegenbauer(muGeV,3)

def tree_gs(q4):
    return (tree_g(q4) + tree_g(-q4))/2

def const_g(q4):
    pq = 1j*q4*Ek - pq_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    muGeV = (Q2 / (latt_space/fminv_to_GEV)**2)**0.5
    alpha_s = running_alpha_s(muGeV)
    omega3 = (2*pq/Q2)**3
    term3 = (alpha_s * CF) / (4 * pi) * (1 / (960 * tau**5)) * (
        tau * (tau * (tau * (2 * tau * (32 * tau * (30 * tau - 19) - 93) - 113) - 42) - 144)
        - 2 * (tau - 1)**2 * (tau * (tau * (tau * (720 * tau + 383) + 226) + 129) + 72) * np.log(1 - tau)
    )
    return term3 / Q2 * omega3 * Gegenbauer(muGeV,3)

def const_gs(q4):
    return (const_g(q4) + const_g(-q4))/2

q4 = np.linspace(-np.pi, np.pi, 1000)

y_tree = np.array([tree_gs(x) for x in q4])
y_const= np.array([const_gs(x) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')

ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'')
ax.set_title('mu = Q')
ax.legend()
ax.grid(True)
#%%
tau = 10
q4 = np.linspace(-10*np.pi, 10*np.pi, 100001)

y_tree = np.array([tree_gs(x) *np.cos(x*tau) for x in q4])
y_const= np.array([const_gs(x) *np.cos(x*tau) for x in q4])

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(q4, y_tree, label='term1')
ax.plot(q4, y_const,label='term3')
ax.plot(q4, y_tree + y_const, label='total', lw=2)

ax.set_xlabel(r'$q_4$')
ax.set_ylabel(r'*np.cos(q4*tau)')
ax.legend()
ax.grid(True)
ax.set_title(f'mu = Q, tau = {tau}')
plt.tight_layout()
plt.show()

ff_tree = sum(y_tree)
ff_const = sum(y_const)
corr = abs(ff_const.real)/ff_tree
print('one-loop correction')
print(f'mu = Q, tau = {tau}')
print('Summation',corr*100)
cf_term1s = C_Integrand_scalar(tau, 1, trees)
cf_term1 = C_Integrand_scalar(tau, 1, tree_gs)
cf_term3 = C_Integrand_scalar(tau, 1, const_gs)
corr_c = abs(cf_term1 + cf_term3 - cf_term1s)/cf_term1s.real
print('Contour integral',corr_c*100)