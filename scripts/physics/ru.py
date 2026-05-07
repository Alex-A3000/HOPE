# -*- coding: utf-8 -*-
"""
Created on Wed Aug 13 02:46:32 2025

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
t_spaces = np.linspace(0,Ntau-1,20*Ntau)
tau_es = np.array(List[i][5])

dir = "kaon_result/"
name = conf_name + "GEVP_OP_fitting_result.pickle"

with open(dir + name, 'rb') as f:
    fitting_result = pickle.load(f)

eigenvectors = fitting_result["eigenvector"]
OPfitting_exponential = fitting_result["exponential"]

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
    
from scipy.integrate import quad
from joblib import Parallel, delayed
'''Momentum Space Fitting form'''
CF = 4/3 # Nc**2 - 1 / 2*Nc
n_jobs = 8
Ek = OPfitting_exponential[1].best_fit.res[0]
p_square_3d = 1 *2 *np.pi /Lx *2 *np.pi /Lx
q_square_3d = (1 + 1/4) *2 *np.pi /Lx *2 *np.pi /Lx

q3 = 1 *2 *np.pi /Lx  # pe=(0,0,1) pm=(1,0,-1) -> p=(1,0,0) q=1/2(-1,0,2)
pq_3d = -0.5 *2 *np.pi /Lx *2 *np.pi /Lx # will flip sign 

def Gegenbauer(mu1,n):
    # 2 GeV to mu
    ratio = running_alpha_s(2)/running_alpha_s(mu1)
    beta = 11 - 2 *4 /3
    s = 0
    for i in range(2, n+2):
        s+=i**-1
    gamma = 4/3 * (1 - 2/(n+1)/(n+2) + 4*s)
    return ratio**(-gamma/beta)

def M2G_2(m):
    return 7/12*(5*m - 1)

q3 = 1 *2 *np.pi /Lx  # pe=(0,0,1) pm=(1,0,-1) -> p=(1,0,0) q=1/2(-1,0,2)
pq_3d = -0.5 *2 *np.pi /Lx *2 *np.pi /Lx # will flip sign
    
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

def One_Loop_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu, tau, omega2, alpha_s, CF):    
    return 4*1j*Ek*q3*f_M /Q2 *(Gegenbauer(mu, 0)*1*Cw0(Q2, mu, tau, omega2, alpha_s, CF) + 1/5* (12/7* Gegenbauer(mu, 2)* mom2 + Gegenbauer(mu, 0)* 1)* omega2* Cw2(Q2, mu, tau, alpha_s, CF)* (1 - p_square*q_square /(6*pq**2)) )

def One_Loop_V_odd(f_M, mom1, mom3, q3, pq, p_square, q_square, Q2, mu, tau, omega1, omega2, omega3, alpha_s, CF):    
    return 4*1j*Ek*q3*f_M /Q2 *(3/5* Gegenbauer(mu, 1) *mom1* omega1* Cw1(Q2, mu, tau, omega2, alpha_s, CF) + (4/21*Gegenbauer(mu, 3)*mom3 + 9/35*Gegenbauer(mu, 1)*mom1)* omega3* Cw3(Q2, mu, tau, alpha_s, CF)* (1 - 3*p_square*q_square /(8*pq**2)) )

def Tree_Level_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu, tau, omega2, alpha_s, CF):    
    return 2*1j*Ek*q3*f_M /Q2 *(Gegenbauer(mu, 0)*1 + (1/2)**2 *1/5* (12/7* Gegenbauer(mu, 2)* mom2 + Gegenbauer(mu, 0)* 1)* omega2) 

def Tree_Level_V_odd(f_M, mom1, mom3, q3, pq, p_square, q_square, Q2, mu, tau, omega1, omega2, omega3, alpha_s, CF):    
    return 2*1j*Ek*q3*f_M /Q2 *((1/2)*3/5* Gegenbauer(mu, 1) *mom1* omega1* Cw1(Q2, mu, tau, omega2, alpha_s, CF) + (1/2)**3*(4/21*Gegenbauer(mu, 3)*mom3 + 9/35*Gegenbauer(mu, 1)*mom1)* omega3)

def replacing_omega(order_n, pq, p_square, q_square, Q2, replacing=True):
    #C2n = special.gegenbauer(order_n, 2) # n:int, alpha:float
    #special.eval_gegenbauer
    if replacing == True:
        #return (sqrt(p_square*q_square) /Q2)**order_n *C2n(pq /sqrt(p_square*q_square)) /(order_n + 1) #/Q2
        return (sqrt(p_square*q_square) /Q2)**order_n *special.eval_gegenbauer(order_n, 2, pq /sqrt(p_square*q_square)) /(order_n + 1) #/Q2
    else:
        return (2*pq/Q2)**order_n
    
"""Time Momentum Space Fitting form"""

"""one loop"""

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

quad_limit = 10000

def complex_integral(f, a, b, **kwargs):
    real_part = quad(lambda x: np.real(f(x)), a, b, **kwargs)[0]
    imag_part = quad(lambda x: np.imag(f(x)), a, b, **kwargs)[0]
    return real_part + 1j * imag_part

# === FULL scalar integrand ===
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
fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title(r"$R_{{even,Im}}$")
mom2 = 0
mpsi = 0.8
for mu in [1.0,1.5,2.0,2.5]:
    ax.plot(t_spaces, R_q_even_q4_even_mu(t_spaces,mu, 0.034, mpsi, mom2), linestyle='-', marker='o', ms=2, label=f"one loop (mu = {mu}GeV)", alpha=0.4)
mu=2
ax.plot(t_spaces, TR_q_even_q4_even_mu(t_spaces,mu, 0.034, mpsi, mom2), linestyle='--', marker='', color='black', label="tree level")
plt.legend()
plt.show
#%%
"""image part , q4 even"""
import scipy.optimize as opt
mpsi = 0.8
fk = 0.034
cutoff = 0.0

x0 = [2 + 1e-5]
bounds= [(0.1,10.0)]
#%%
bounds= [(0.1,10.0)]
mu_list_c0 = []
res_list_c0 = []

g_mom_2 = -7/12
for tau in range(0,20):   
    def minifun(mu):
        delta = TR_q_even_q4_even_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0] - R_q_even_q4_even_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        res = abs(delta/TR_q_even_q4_even_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0])
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res 
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_c0.append(result.x[0])
    res_list_c0.append(minifun(result.x[0]))
    print("work")
#%%
bounds= [(0.01,10)]
mu_list_c1 = []
res_list_c1 = []

g_mom_1 = 0.03
g_mom_3 = -9/35*21/4*g_mom_1
for tau in range(0,20):   
    def minifun(mu):
        delta = TR_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0] - R_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        res = abs(delta/TR_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0])
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res 
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_c1.append(result.x[0])
    res_list_c1.append(minifun(result.x[0]))
    print("work")
#%%
mu_list_c2 = []
res_list_c2 = []

g_mom_2 = -7/12
for tau in range(0,20):   
    def minifun(mu):
        delta_a = TR_q_even_q4_even_mu([tau], mu, fk, mpsi, 0)[0] - TR_q_even_q4_even_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        delta_b = R_q_even_q4_even_mu([tau], mu, fk, mpsi, 0)[0] - R_q_even_q4_even_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        delta = delta_a - delta_b
        res = abs(delta/delta_a)
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res 
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_c2.append(result.x[0])
    res_list_c2.append(minifun(result.x[0]))
    print("work")
#%%
mu_list_c3 = []
res_list_c3 = []

g_mom_1 = 0.03
g_mom_3 = -9/35*21/4*g_mom_1
for tau in range(0,20):   
    def minifun(mu):
        delta_a = TR_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), 0)[0] - TR_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        delta_b = R_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), 0)[0] - R_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        delta =  delta_a - delta_b
        res = abs(delta/delta_a)
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_c3.append(result.x[0])
    res_list_c3.append(minifun(result.x[0]))
    print("work")
#%%
mu_list_even = []
res_list_even = []

g_mom_2 = -7/12
for tau in range(0,20):   
    def minifun(mu):
        delta1 = TR_q_even_q4_even_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0] - R_q_even_q4_even_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        delta_a = TR_q_even_q4_even_mu([tau], mu, fk, mpsi, 0)[0] - TR_q_even_q4_even_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        delta_b = R_q_even_q4_even_mu([tau], mu, fk, mpsi, 0)[0] - R_q_even_q4_even_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        delta2 = delta_a - delta_b
        res = abs(delta1/TR_q_even_q4_even_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]) + abs(delta2/delta_a)
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res
        
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_even.append(result.x[0])
    res_list_even.append(minifun(result.x[0]))
    print("work")
#%%
mu_list_odd = []
res_list_odd = []

g_mom_1 = 0.03
g_mom_3 = -9/35*21/4*g_mom_1
for tau in range(0,20):   
    def minifun(mu):
        delta1 = TR_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0] - R_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        res1 = abs(delta1/TR_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0])
        delta_a = TR_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), 0)[0] - TR_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        delta_b = R_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), 0)[0] - R_q_odd_q4_even_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        delta2 =  delta_a - delta_b
        res2 = abs(delta2/delta_a)
        res = res1 + res2
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_odd.append(result.x[0])
    res_list_odd.append(minifun(result.x[0]))
    print("work")
#%%
"""real part , q4 odd"""
bounds= [(0.1,10.0)]
mu_list_c0o = []
res_list_c0o = []

g_mom_2 = -7/12
for tau in range(0,20):   
    def minifun(mu):
        delta = TR_q_even_q4_odd_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0] - R_q_even_q4_odd_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        res = abs(delta/TR_q_even_q4_odd_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0])
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_c0o.append(result.x[0])
    res_list_c0o.append(minifun(result.x[0]))
    print("work")
#%%
bounds= [(0.01,10)]
mu_list_c1o = []
res_list_c1o = []

g_mom_1 = 0.03
g_mom_3 = -9/35*21/4*g_mom_1
for tau in range(0,20):   
    def minifun(mu):
        delta = TR_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0] - R_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        res = abs(delta/TR_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0])
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_c1o.append(result.x[0])
    res_list_c1o.append(minifun(result.x[0]))
    print("work")
#%%
mu_list_c2o = []
res_list_c2o = []

g_mom_2 = -7/12
for tau in range(0,20):   
    def minifun(mu):
        delta_a = TR_q_even_q4_odd_mu([tau], mu, fk, mpsi, 0)[0] - TR_q_even_q4_odd_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        delta_b = R_q_even_q4_odd_mu([tau], mu, fk, mpsi, 0)[0] - R_q_even_q4_odd_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        delta = delta_a - delta_b
        res = abs(delta/delta_a)
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res 
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_c2o.append(result.x[0])
    res_list_c2o.append(minifun(result.x[0]))
    print("work")
#%%
mu_list_c3o = []
res_list_c3o = []

g_mom_1 = 0.03
g_mom_3 = -9/35*21/4*g_mom_1
for tau in range(0,20):   
    def minifun(mu):
        delta_a = TR_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), 0)[0] - TR_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        delta_b = R_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), 0)[0] - R_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        delta =  delta_a - delta_b
        res = abs(delta/delta_a)
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_c3o.append(result.x[0])
    res_list_c3o.append(minifun(result.x[0]))
    print("work")
#%%
mu_list_eveno = []
res_list_eveno = []

g_mom_2 = -7/12
for tau in range(0,20):   
    def minifun(mu):
        delta1 = TR_q_even_q4_odd_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0] - R_q_even_q4_odd_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        delta_a = TR_q_even_q4_odd_mu([tau], mu, fk, mpsi, 0)[0] - TR_q_even_q4_odd_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        delta_b = R_q_even_q4_odd_mu([tau], mu, fk, mpsi, 0)[0] - R_q_even_q4_odd_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]
        delta2 = delta_a - delta_b
        res = abs(delta1/TR_q_even_q4_odd_mu([tau], mu, fk, mpsi, g_mom_2/Gegenbauer(mu,2))[0]) + abs(delta2/delta_a)
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_eveno.append(result.x[0])
    res_list_eveno.append(minifun(result.x[0]))
    print("work")
#%%
mu_list_oddo = []
res_list_oddo = []

g_mom_1 = 0.03
g_mom_3 = -9/35*21/4*g_mom_1
for tau in range(0,20):   
    def minifun(mu):
        delta1 = TR_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0] - R_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        res1 = abs(delta1/TR_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0])
        delta_a = TR_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), 0)[0] - TR_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        delta_b = R_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), 0)[0] - R_q_odd_q4_odd_mu([tau], mu, fk, mpsi, g_mom_1/Gegenbauer(mu,1), g_mom_3/Gegenbauer(mu,3))[0]
        delta2 =  delta_a - delta_b
        res2 = abs(delta2/delta_a)
        res = res1 + res2
        if res < cutoff :
            return cutoff + 1e-4*abs(mu - 2)
        else :
            return res
    result = opt.minimize(minifun, x0, tol=1e-5, method='Nelder-Mead', bounds=bounds)
    mu_list_oddo.append(result.x[0])
    res_list_oddo.append(minifun(result.x[0]))
    print("work")
#%%
input("Press Enter to continue...")
# fitting model
def con_fun(x, *a):
    return a[0]

def exp_fun(x,*a):
    return a[0] - a[1]*np.exp(-1*a[2]*x)

def ExcitedStateContamination(x,data,data_b,tau):
    bounds = [(0,np.inf)]
    p0 = [1e-5]
    return tb.Fit_cov(con_fun, x, data[-3:], data_b[-3:], bounds=bounds, p0=p0)
 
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
t_spaces = np.linspace(0,Ntau-1,20*Ntau)
tau_es = np.array(List[i][5])

q_max = 0.4*np.pi
k_space = np.linspace(-q_max, q_max, 2*Ntau+1)
k_spaces = np.linspace(k_space[0], k_space[-1], 20*Ntau + 1)

dir = "kaon_result/"
name = conf_name + "GEVP_OP_fitting_result.pickle"

with open(dir + name, 'rb') as f:
    fitting_result = pickle.load(f)

eigenvectors = fitting_result["eigenvector"]
OPfitting_exponential = fitting_result["exponential"]
three_pt_dir = conf_name + "-M/"

R_im_odd, R_re_odd, R_im_eve, R_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
MR_im_odd, MR_re_odd, MR_im_eve, MR_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
BR_im_odd, BR_re_odd, BR_im_eve, BR_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
Odd_im, Even_im, Odd_re, Even_re = [np.zeros((len(kappa_hs), Ntau, len(tau_es))) for _ in range(4)]
Odd_im_b, Even_im_b, Odd_re_b, Even_re_b = [np.zeros((len(kappa_hs), Ntau, len(tau_es), 4*Nconf)) for _ in range(4)]
R = np.zeros((len(kappa_hs), Ntau, len(tau_es), 4))
R_b = np.zeros((len(kappa_hs), Ntau, len(tau_es), 4, 4*Nconf))
for i, kappa_h in enumerate(kappa_hs):
    three_pt_data = tb.hadronic_tensor1(three_pt_dir, kappa_l, kappa_s, kappa_h, Nconf, Lt, tau_es, fitting_result)
    for tau in range(Ntau):
        for t_e in range(len(tau_es)):
            Odd_im[i][tau][t_e] = -1*three_pt_data.im_odd[t_e][0][-tau]
            Even_im[i][tau][t_e] = -1*three_pt_data.im_even[t_e][0][-tau]
            Odd_im_b[i][tau][t_e] = -1*three_pt_data.im_odd_b[t_e][0][:,-tau]
            Even_im_b[i][tau][t_e] = -1*three_pt_data.im_even_b[t_e][0][:,-tau]
            Odd_re[i][tau][t_e] = 1*three_pt_data.re_odd[t_e][0][-tau]
            Even_re[i][tau][t_e] = 1*three_pt_data.re_even[t_e][0][-tau]
            Odd_re_b[i][tau][t_e] = 1*three_pt_data.re_odd_b[t_e][0][:,-tau]
            Even_re_b[i][tau][t_e] = 1*three_pt_data.re_even_b[t_e][0][:,-tau]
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
#mu_list = np.array(mu_list_even)
mu_list = 1.4*np.ones(len(mu_list_c0))
def fit_running_mu_R_q_even_q4_even(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_even_q4_even, mu_list[int(tau)], *a) for tau in taus
    )
    return np.array(results)*-1j

def fit_running_mu_TR_q_even_q4_even(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, TR_fitting_V_q_even_q4_even, mu_list[int(tau)], *a) for tau in taus
    )
    return np.array(results)*-1j

def TR_fourier_R_even_im(t, *a):
    f_M, M_phi = a[0], a[1]
    A = 2*Ek*q3*f_M
    phi = (q_square_3d + M_phi**2)**0.5
    C0 = (A/2/phi)*np.exp(-phi*t)
    return C0
#%%
fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title(r"$R_{{even,Im}}$")
mom2 = 0
mpsi = 0.8
mu=1.4
h=0
fit_data = np.array(MR_im_eve[h])
fit_data_b = np.array(BR_im_eve[h])
ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
ax.plot(t_spaces, TR_q_even_q4_even_mu(t_spaces, 2, 0.034, mpsi, mom2), linestyle='--', marker='', color='black', label="tree level")
ax.plot(t_spaces, R_q_even_q4_even_mu(t_spaces, mu, 0.034, mpsi, mom2), linestyle='-', marker='o', ms=2, label=f"one loop (mu = {mu}GeV)", alpha=0.4)
ax.plot(t_spaces, TR_fourier_R_even_im(t_spaces, 0.034, mpsi), linestyle='--', marker='', color='black', label="tree level (mom2=0)")
ax.plot(t_space[:-1], fit_running_mu_R_q_even_q4_even(t_space[:-1], 0.034, mpsi, mom2), linestyle='-', marker='o', ms=2, label="one loop (mu = f(tau))", alpha=0.4)
plt.legend()
plt.yscale("log")
plt.show 
#%%
h=0
ini, fin = 4, 9
fit_data = np.array(MR_im_eve[h])
fit_data_b = np.array(BR_im_eve[h])[:,:]
p0 = [fk, mpsi, 0.0]
bounds= [(0.01,100),(0,100),(-7/12,100)]
fit = tb.Fit_cov(fit_running_mu_R_q_even_q4_even, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds)
M_psi = fit.res[1]
F_k = fit.res[0]
#%%
fit_data = np.array(MR_im_eve[h])
fit_data_b = np.array(BR_im_eve[h])
fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title(rf"$R_{{even,Im}}$ for {conf_name} kappa_h={kappa_hs[h]}")
ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
ax.plot(t_space[:-1], fit_running_mu_R_q_even_q4_even(t_space[:-1], *fit.res), linestyle='', marker='o', ms=4,
        label="one loop (NUMERICALINTEGRATION)\n" +
        f"fitting range {ini}:{fin}\n" + 
        rf"$\chi^2$: {fit.chi:.2e}" + 
        "\n$f_k$: " + f"{fit.res[0]:.3e} +- {tb.Bootstrap_erro(fit.boots_res[:,0]):.3e}" + 
        "\n$m_{\Psi}$: " + f"{fit.res[1]:.3e} +- {tb.Bootstrap_erro(fit.boots_res[:,1]):.3e}"
        "\n${\phi}^2$: " + f"{Mmoment2Gmoment(fit.res[2],inv=True):.3e} +- {tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,2],inv=True)):.3e}"
        )
# band
vals = np.array([fit_running_mu_R_q_even_q4_even(t_space[:-1], *params) for params in fit.boots_res])
mean = fit_running_mu_R_q_even_q4_even(t_space[:-1], *fit.res)
std = tb.Bootstrap_erro(vals, 0)
ax.plot(t_space[:-1], mean, color='C1')
ax.fill_between(t_space[:-1], mean - std, mean + std, color='C1', alpha=0.2)
plt.legend(loc=0)
plt.show() 
#%%
# mu_list = np.array(mu_list_eveno)

def fit_running_mu_R_q_even_q4_odd(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_even_q4_odd, 1.46, F_k, M_psi, a[0]) for tau in taus
    )
    return np.array(results)*1j

h=0
ini, fin = 4,9
fit_data = np.array(MR_re_eve[h])
fit_data_b = np.array(BR_re_eve[h])[:,:]
p0 = [0.0]
bounds= [(-100,100)]
fit = tb.Fit_cov(fit_running_mu_R_q_even_q4_odd, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds)
#%%
fit_data = np.array(MR_re_eve[h])
fit_data_b = np.array(BR_re_eve[h])
fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title(rf"$R_{{even,Re}}$ for {conf_name} kappa_h={kappa_hs[h]}")
ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
ax.plot(t_space[:-1], fit_running_mu_R_q_even_q4_odd(t_space[:-1], *fit.res), linestyle='', marker='o', ms=4,
        label="one loop (NUMERICALINTEGRATION)\n" +
        f"fitting range {ini}:{fin}\n" + 
        rf"$\chi^2$: {fit.chi:.2e}" + 
        "\n${\phi}^2$: " + f"{Mmoment2Gmoment(fit.res[0],inv=True):.3e} +- {tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,0],inv=True)):.3e}" + 
        "\n$\mu$: 1.46" 
        )
# band
vals = np.array([fit_running_mu_R_q_even_q4_odd(t_space[:-1], *params) for params in fit.boots_res])
mean = fit_running_mu_R_q_even_q4_odd(t_space[:-1], *fit.res)
std = tb.Bootstrap_erro(vals, 0)
ax.plot(t_space[:-1], mean, color='C1')
ax.fill_between(t_space[:-1], mean - std, mean + std, color='C1', alpha=0.2)
plt.legend(loc=0)
plt.show()
#%%
def fit_running_mu_R_q_odd_q4_even(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_odd_q4_even, 2.007, F_k, M_psi, a[0], a[1]) for tau in taus
    )
    return np.array(results)*-1j

h=0
ini, fin = 3,15
fit_data = np.array(MR_im_odd[h])
fit_data_b = np.array(BR_im_odd[h])[:,:]
p0 = [1e-7,1e-7]
bounds= [(-100,100),(-100,100)]
fit = tb.Fit_cov(fit_running_mu_R_q_odd_q4_even, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds)
mom1 = fit.res[0]
mom3 = fit.res[1]
#%%
fit_data = np.array(MR_im_odd[h])
fit_data_b = np.array(BR_im_odd[h])
fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title(rf"$R_{{odd,Im}}$ for {conf_name} kappa_h={kappa_hs[h]}")
ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
ax.plot(t_space[:-1], fit_running_mu_R_q_odd_q4_even(t_space[:-1], *fit.res), linestyle='', marker='o', ms=4,
        label="one loop (NUMERICALINTEGRATION)\n" +
        f"fitting range {ini}:{fin}\n" + 
        rf"$\chi^2$: {fit.chi:.2e}" + 
        "\n${\phi}^1$: " + f"{Mmoment2Gmoment(fit.res[0],n=1,inv=True):.3e} +- {tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,0],n=1,inv=True)):.3e}"
        "\n${\phi}^3$: " + f"{Mmoment2Gmoment([fit.res[0],fit.res[1]],n=3,inv=True):.3e} +- {tb.Bootstrap_erro(Mmoment2Gmoment([fit.boots_res[:,0],fit.boots_res[:,1]],n=3,inv=True)):.3e}"
        )
# band
vals = np.array([fit_running_mu_R_q_odd_q4_even(t_space[:-1], *params) for params in fit.boots_res])
mean = fit_running_mu_R_q_odd_q4_even(t_space[:-1], *fit.res)
std = tb.Bootstrap_erro(vals, 0)
ax.plot(t_space[:-1], mean, color='C1')
ax.fill_between(t_space[:-1], mean - std, mean + std, color='C1', alpha=0.2)
plt.legend(loc=0)
plt.show() 
#%%
def fit_running_mu_R_q_odd_q4_odd(taus, *a):
    results = Parallel(n_jobs=n_jobs)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_odd_q4_odd, 1.1, F_k, M_psi, a[0], a[1]) for tau in taus
    )
    return np.array(results)*1j

h=0
ini, fin = 3, 15
fit_data = np.array(MR_re_odd[h])
fit_data_b = np.array(BR_re_odd[h])[:,:]
p0 = [mom1,mom3]
bounds= [(-100,100),(-100,100)]
fit = tb.Fit_cov(fit_running_mu_R_q_odd_q4_odd, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds)
#%%
fit_data = np.array(MR_re_odd[h])
fit_data_b = np.array(BR_re_odd[h])
fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title(rf"$R_{{odd,Re}}$ for {conf_name} kappa_h={kappa_hs[h]}")
ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data")
ax.plot(t_space[:-1], fit_running_mu_R_q_odd_q4_odd(t_space[:-1], *fit.res), linestyle='', marker='o', ms=4,
        label="one loop (NUMERICALINTEGRATION)\n" +
        f"fitting range {ini}:{fin}\n" + 
        rf"$\chi^2$: {fit.chi:.2e}" + 
        "\n${\phi}^1$: " + f"{Mmoment2Gmoment(fit.res[0],n=1,inv=True):.3e} +- {tb.Bootstrap_erro(Mmoment2Gmoment(fit.boots_res[:,0],n=1,inv=True)):.3e}"
        "\n${\phi}^3$: " + f"{Mmoment2Gmoment([fit.res[0],fit.res[1]],n=3,inv=True):.3e} +- {tb.Bootstrap_erro(Mmoment2Gmoment([fit.boots_res[:,0],fit.boots_res[:,1]],n=3,inv=True)):.3e}"
        )
# band
vals = np.array([fit_running_mu_R_q_odd_q4_odd(t_space[:-1], *params) for params in fit.boots_res])
mean = fit_running_mu_R_q_odd_q4_odd(t_space[:-1], *fit.res)
std = tb.Bootstrap_erro(vals, 0)
ax.plot(t_space[:-1], mean, color='C1')
ax.fill_between(t_space[:-1], mean - std, mean + std, color='C1', alpha=0.2)
plt.legend(loc=0)
plt.show()
#%%
fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=150)
plt.grid(color='gray', linestyle='--', linewidth=1)
plt.title(r"$R_{{even,Re}}$")
mpsi = 8.07020669e-01
mu=1.4
h=0
fk=3.39677730e-02
fit_data = np.array(MR_re_eve[h])
fit_data_b = np.array(BR_re_eve[h])
ax.errorbar(t_space, fit_data, tb.Bootstrap_erro(fit_data_b,1), linestyle='-', marker='s', ms=4, label="lattice data", alpha=0.4)
for mom2 in [0,0.1,0.2]:
    #ax.plot(t_spaces, TR_q_even_q4_even_mu(t_spaces, 2, 0.034, mpsi, Mmoment2Gmoment(mom2)), linestyle='-', marker='', label= f"treelevel mom2={mom2:.2f}")
    ax.plot(t_spaces, R_q_even_q4_odd_mu(t_spaces, 1.46, -fk, mpsi, Mmoment2Gmoment(mom2)), linestyle='-', marker='', label= f"oneloop(mu=1.46) mom2={mom2:.2f}")
    #ax.plot(t_space[:-1], fit_running_mu_R_q_even_q4_odd(t_space[:-1], fk, mpsi, Mmoment2Gmoment(mom2)), linestyle='-', marker='', label= f"oneloop(mu=f(tau)) mom2={mom2:.2f}")
plt.legend()
plt.yscale("log")
plt.show  