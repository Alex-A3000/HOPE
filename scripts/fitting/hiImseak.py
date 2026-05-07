# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-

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
import os

# sys.modules["numpy._core"] = np.core
# sys.modules["numpy._core.numeric"] = np.core.numeric
# fitting model
def con_fun(x, *a):
    return a[0]

def exp_fun(x,*a):
    return a[0] + a[1]*np.exp(-1*a[2]*x)

List = [
    ["B451", 500, 0.136981, 0.136409, 64,  [10, 12, 14], 0.075, 32],
    ["B452", 400, 0.137045, 0.136378, 64,  [10, 12, 14, 16], 0.075, 32],
    ["N450", 280, 0.137099, 0.136353, 128, [10, 12, 14, 16], 0.075, 48],
    ["N304", 420, 0.137079, 0.136665, 128, [15, 18, 21, 24], 0.049, 48],
    ["N305", 250, 0.137025, 0.136676, 128, [15, 18, 21, 24], 0.049, 48],
]
fminv_to_GEV = 1/5.068
i = 1
latt_space = List[i][6]
Lx = List[i][7]
Ntau = 20
cutdata = 0
bounds = [(0,np.inf), (0,np.inf), (0,np.inf)]
p0 = [1e-5,1e-5,1e-5]
bounds = [(0,np.inf)]
p0 = [1e-5]
conf_name = List[i][0]
Lt = List[i][4]
Nconf = List[i][1]
kappa_l = str(List[i][2])
kappa_s = str(List[i][3])

r = Ntau 
q_max = 3/fminv_to_GEV * latt_space
t_space = np.linspace(0, Ntau-1, r)
k_space = np.linspace(-q_max, q_max, 2*r+1)

kappa_hs = ["0.115000","0.124500"]
dirp = "Vuv_fittingresults_12/"
fname = os.path.join(dirp, f"{conf_name}_Rconstfit_KappaHs{kappa_hs}.pickle")

with open(fname, "rb") as f:
    out = pickle.load(f)

# ---- central values (MR_*) ----
MR_re_odd = out["MR"]["re_odd"]
MR_re_eve = out["MR"]["re_eve"]
MR_im_odd = out["MR"]["im_odd"]
MR_im_eve = out["MR"]["im_eve"]

# ---- bootstrap samples (BR_*) ----
BR_re_odd = out["BR"]["re_odd"]
BR_re_eve = out["BR"]["re_eve"]
BR_im_odd = out["BR"]["im_odd"]
BR_im_eve = out["BR"]["im_eve"]

dir = "kaon_result/"
name = conf_name + "GEVP_OP_fitting_result.pickle"

with open(dir + name, 'rb') as f:
    fitting_result = pickle.load(f)

eigenvectors = fitting_result["eigenvector"]
OPfitting_exponential = fitting_result["exponential"]

CF = 4/3
Ek = OPfitting_exponential[1].best_fit.res[0]
p_square_3d = 1 *2 *np.pi /Lx *2 *np.pi /Lx
q_square_3d = (1 + 1/4) *2 *np.pi /Lx *2 *np.pi /Lx

q3 = 1 *2 *np.pi /Lx  # pe=(0,0,1) pm=(1,0,-1) -> p=(1,0,0) q=1/2(-1,0,2)
pq_3d = -0.5 *2 *np.pi /Lx *2 *np.pi /Lx # will flip sign 
#%%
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
    # 2 to  mu GeV
    ratio = running_alpha_s(mu1)/running_alpha_s(mu2)
    beta = 11 - 2 *4 /3
    s = 0
    for i in range(2, n+2):
        s+=i**-1
    gamma = 4/3 * (1 - 2/(n+1)/(n+2) + 4*s)
    return ratio**(gamma/beta)

def replacing_omega(order_n, pq, p_square, q_square, Q2, replacing=True):
    #C2n = special.gegenbauer(order_n, 2) # n:int, alpha:float
    #special.eval_gegenbauer
    if replacing == True:
        #return (sqrt(p_square*q_square) /Q2)**order_n *C2n(pq /sqrt(p_square*q_square)) /(order_n + 1) #/Q2
        return (sqrt(p_square*q_square) /Q2)**order_n *special.eval_gegenbauer(order_n, 2, pq /sqrt(p_square*q_square)) /(order_n + 1) #/Q2
    else:
        return (2*pq/Q2)**order_n
    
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

def complex_integral(f, a, b, **kwargs):
    real_part = quad(lambda x: np.real(f(x)), a, b, **kwargs)[0]
    imag_part = quad(lambda x: np.imag(f(x)), a, b, **kwargs)[0]
    return real_part + 1j * imag_part

quad_limit = 100000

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
    return Cw2(Q2, muGeV, tau, alpha_s, CF)*omega2/Q2 * (1 - p_square*q_square /(6*pq**2))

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
#%%
"""not: all MOMENT IS Gegenbauer"""
def One_Loop_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu, tau, omega2, alpha_s, CF):    
    return 4*1j*Ek*q3*f_M /Q2 *(Gegenbauer(mu, 0)*1*Cw0(Q2, mu, tau, omega2, alpha_s, CF) + 1/5* (12/7* Gegenbauer(mu, 2)* mom2 + Gegenbauer(mu, 0)* 1)* omega2* Cw2(Q2, mu, tau, alpha_s, CF)* (1 - p_square*q_square /(6*pq**2)) )

def One_Loop_V_odd(f_M, mom1, mom3, q3, pq, p_square, q_square, Q2, mu, tau, omega1, omega2, omega3, alpha_s, CF):    
    return 4*1j*Ek*q3*f_M /Q2 *(3/5* Gegenbauer(mu, 1) *mom1* omega1* Cw1(Q2, mu, tau, omega2, alpha_s, CF) + (4/21*Gegenbauer(mu, 3)*mom3 + 9/35*Gegenbauer(mu, 1)*mom1)* omega3* Cw3(Q2, mu, tau, alpha_s, CF)* (1 - 3*p_square*q_square /(8*pq**2)) )

def Tree_Level_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, mu, tau, omega2, alpha_s, CF):    
    return 2*1j*Ek*q3*f_M /Q2 *(Gegenbauer(mu, 0)*1 + (1/2)**2 *1/5* (12/7* Gegenbauer(mu, 2)* mom2 + Gegenbauer(mu, 0)* 1)* omega2) 

def Tree_Level_V_odd(f_M, mom1, mom3, q3, pq, p_square, q_square, Q2, mu, tau, omega1, omega2, omega3, alpha_s, CF):    
    return 2*1j*Ek*q3*f_M /Q2 *((1/2)*3/5* Gegenbauer(mu, 1) *mom1* omega1* Cw1(Q2, mu, tau, omega2, alpha_s, CF) + (1/2)**3*(4/21*Gegenbauer(mu, 3)*mom3 + 9/35*Gegenbauer(mu, 1)*mom1)* omega3)

"""Time Momentum Space Fitting form"""

"""one loop"""

def OL_fitting_V_q_even(muGeV, q4, *a):
    alpha_s = running_alpha_s(muGeV)
    f_M, M_phi = a[0], a[1]
    mom2 = a[2] if len(a) > 2 else -7/12 / Gegenbauer(muGeV, 2)
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return One_Loop_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, muGeV, tau, omega2, alpha_s, CF)

def OL_fitting_V_q_odd(muGeV, q4, *a):
    alpha_s = running_alpha_s(muGeV)
    f_M, M_phi, mom1 = a[0], a[1], a[2]
    mom3 = a[3] if len(a) > 3 else -27/20 * mom1 / Gegenbauer(muGeV, 3) * Gegenbauer(muGeV, 1)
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
    muGeV = 2 # to cancel the running 
    alpha_s = running_alpha_s(muGeV)
    f_M, M_phi = a[0], a[1]
    mom2 = a[2] if len(a) > 2 else -7/12
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square /Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    return Tree_Level_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2, muGeV, tau, omega2, alpha_s, CF)

def TR_fitting_V_q_odd(muGeV, q4, *a):
    muGeV = 2 # to cancel the running 
    alpha_s = running_alpha_s(muGeV)
    f_M, M_phi, mom1 = a[0], a[1], a[2]
    mom3 = a[3] if len(a) > 3 else -27/20 * mom1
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
#%% muGeV is set dynamically: muGeV = sqrt( Q2 / (latt_space/fminv_to_GEV)**2 )
# i.e. muGeV = sqrt(Q2) / (latt_space/fminv_to_GEV)

def mu_from_Q2(Q2):
    aGeVinv = (latt_space / fminv_to_GEV)
    return np.sqrt(Q2) / aGeVinv


# -------- One-loop, mu = mu(Q2) --------

def OL_fitting_V_q_even_muQ2(q4, *a):
    f_M, M_phi = a[0], a[1]
    mom2 = a[2] if len(a) > 2 else -7/12
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square / Q2
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)

    muGeV = mu_from_Q2(Q2)
    alpha_s = running_alpha_s(muGeV)

    return One_Loop_V_even(f_M, mom2, q3, pq, p_square, q_square, Q2,
                          muGeV, tau, omega2, alpha_s, CF)

def OL_fitting_V_q_odd_muQ2(q4, *a):
    f_M, M_phi, mom1 = a[0], a[1], a[2]
    mom3 = a[3] if len(a) > 3 else -27/20 * mom1
    pq = 1j*q4*Ek - pq_3d
    p_square =  Ek**2 - p_square_3d
    q_square = -q4**2 - q_square_3d
    Q2 = -q_square + M_phi**2
    tau = -q_square / Q2
    omega1 = replacing_omega(1, pq, p_square, q_square, Q2, replacing=False)
    omega2 = replacing_omega(2, pq, p_square, q_square, Q2, replacing=False)
    omega3 = replacing_omega(3, pq, p_square, q_square, Q2, replacing=False)

    muGeV = mu_from_Q2(Q2)
    alpha_s = running_alpha_s(muGeV)

    return One_Loop_V_odd(f_M, mom1, mom3, q3, pq, p_square, q_square, Q2,
                         muGeV, tau, omega1, omega2, omega3, alpha_s, CF)


def OL_fitting_V_q_even_q4_even_muQ2(q4, *a):
    return (OL_fitting_V_q_even_muQ2(q4, *a) + OL_fitting_V_q_even_muQ2(-q4, *a)) / 2

def OL_fitting_V_q_even_q4_odd_muQ2(q4, *a):
    return (OL_fitting_V_q_even_muQ2(q4, *a) - OL_fitting_V_q_even_muQ2(-q4, *a)) / 2

def OL_fitting_V_q_odd_q4_even_muQ2(q4, *a):
    return (OL_fitting_V_q_odd_muQ2(q4, *a) + OL_fitting_V_q_odd_muQ2(-q4, *a)) / 2

def OL_fitting_V_q_odd_q4_odd_muQ2(q4, *a):
    return (OL_fitting_V_q_odd_muQ2(q4, *a) - OL_fitting_V_q_odd_muQ2(-q4, *a)) / 2
#%%
def plot_fit_AIC_result(
    fit,
    res_idx=0,
    color_by="chi2",          # "chi2" or "AIC"
    best_by="AIC",            # "AIC" or "chi2"
    chi_max=3.0,
    figsize=(9, 5),
    import_matplotlib=True,
    show_subset_label=True,
    subset_fontsize=8,
    rotate_subset_label=90,
):
    if import_matplotlib:
        import numpy as np
        import matplotlib.pyplot as plt

    subset_idx = np.arange(len(fit.all_results))

    try:
        res_values = np.array([r[res_idx] for r in fit.all_results], dtype=float)
    except Exception:
        res_values = np.array([r.x[res_idx] for r in fit.all_results], dtype=float)

    chi = np.array(fit.all_chi_square, dtype=float)
    aic = np.array(fit.all_AIC, dtype=float)

    # -----------------------------
    # Choose color source
    # -----------------------------
    if color_by.lower() == "chi2":
        color_values = np.minimum(chi, chi_max)
        cbar_label = "chi-square"
    elif color_by.lower() == "aic":
        color_values = aic
        cbar_label = "AIC"
    else:
        raise ValueError("color_by must be 'chi2' or 'AIC'")

    # -----------------------------
    # Choose best point
    # -----------------------------
    if best_by.lower() == "aic":
        best_idx = np.argmax(aic)
        best_label = "Best AIC"
    elif best_by.lower() == "chi2":
        best_idx = np.argmin(chi)
        best_label = "Best chi-square"
    else:
        raise ValueError("best_by must be 'AIC' or 'chi2'")

    plt.figure(figsize=figsize)
    sc = plt.scatter(subset_idx, res_values, c=color_values, s=40, cmap='viridis')

    plt.scatter(
        best_idx,
        res_values[best_idx],
        marker='*',
        s=250,
        color='red',
        label=best_label,
        zorder=5
    )

    # -----------------------------
    # Show subset text
    # -----------------------------
    if show_subset_label:
        for i in subset_idx:
            subset_text = str(fit.all_subsets[i][0]) + "-" + str(fit.all_subsets[i][-1])
            plt.annotate(
                subset_text,
                (subset_idx[i], res_values[i]),
                textcoords="offset points",
                xytext=(3, 3),
                fontsize=subset_fontsize,
                rotation=rotate_subset_label,
                alpha=0.8
            )

    cbar = plt.colorbar(sc)
    cbar.set_label(cbar_label)

    # -----------------------------
    # Special ticks for chi2 clipping
    # -----------------------------
    if color_by.lower() == "chi2":
        ticks = list(cbar.get_ticks())
        ticks_in_range = [t for t in ticks if 0 <= t < chi_max]

        if chi_max not in ticks_in_range:
            ticks_in_range.append(chi_max)

        ticks_in_range = sorted(set(ticks_in_range))
        cbar.set_ticks(ticks_in_range)

        ticklabels = []
        for t in ticks_in_range:
            if np.isclose(t, chi_max):
                ticklabels.append(f'>{chi_max:g}')
            else:
                ticklabels.append(f'{t:g}')
        cbar.set_ticklabels(ticklabels)

    plt.xlabel('Subset index')
    plt.ylabel(f'res[{res_idx}]')
    plt.title(f'res[{res_idx}] for all subsets')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
#%%
name_space = {
    ("tree", "even_im") : "EITx12.pickle",
    ("tree", "even_re") : "ERTx12.pickle",
    ("tree", "odd_im")  : "OIT12.pickle",
    ("tree", "odd_re")  : "ORT12.pickle",
    
    ("one-loop", "even_im") : "EIO15x12.pickle",
    ("one-loop", "even_re") : "ERO15x12.pickle",
    ("one-loop", "odd_im")  : "OIO1512.pickle",
    ("one-loop", "odd_re")  : "ORO1512.pickle",
    
    ("mu=Q", "even_im") : "EIQx12.pickle",
    ("mu=Q", "even_re") : "ERQx12.pickle",
    ("mu=Q", "odd_im")  : "OIQ12.pickle",
    ("mu=Q", "odd_re")  : "ORQ12.pickle",
    }    
#%%
import pickle

h=1
ini, fin = 1, 15
fit_data = np.array(MR_im_eve[h])
fit_data_b = np.array(BR_im_eve[h])[:,:]
p0 = [3.3e-2, 0.8]
bounds= [(0.01,100),(0,100)]

def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, TR_fitting_V_q_even_q4_even, 2, *a) for tau in taus
    )
    return np.array(results)*-1j
fit = tb.Fit_cov_AIC(fit_running_mu_R, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100,  maxfev=1e7)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h]) + name_space[("tree", "even_im")], 'wb') as file:
    pickle.dump(fit, file)
AICres_tree_even_im = fit
    
def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_even_q4_even, 1.5, *a) for tau in taus
    )
    return np.array(results)*-1j
fit = tb.Fit_cov_AIC(fit_running_mu_R, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h]) + name_space[("one-loop", "even_im")], 'wb') as file:
    pickle.dump(fit, file)
AICres_ol15_even_im = fit

def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar)(tau, 1, OL_fitting_V_q_even_q4_even_muQ2, *a) for tau in taus
    )
    return np.array(results)*-1j
fit = tb.Fit_cov_AIC(fit_running_mu_R, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h]) + name_space[("mu=Q", "even_im")], 'wb') as file:
    pickle.dump(fit, file)
AICres_q4_even_im = fit
#%%
h=1
def T_running_mu_R_q_even_q4_even(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, TR_fitting_V_q_even_q4_even, 2, *a) for tau in taus
    )
    return np.array(results)*-1j
def O15_fit_running_mu_R_q_even_q4_even(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_even_q4_even, 1.5, *a) for tau in taus
    )
    return np.array(results) * -1j
def Q_fit_running_mu_R_q_even_q4_even(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar)(tau, 1, OL_fitting_V_q_even_q4_even_muQ2, *a) for tau in taus
    )
    return np.array(results)*-1j

# -----------------------------
# Load saved fit results
# -----------------------------
base = "OneLoopfitting"
tag = conf_name + str(kappa_hs[h])

with open(os.path.join(base, tag + name_space[("tree", "even_im")]), "rb") as f:
    AICres_tree_even_im = pickle.load(f)

with open(os.path.join(base, tag + name_space[("one-loop", "even_im")]), "rb") as f:
    AICres_ol15_even_im = pickle.load(f)

with open(os.path.join(base, tag + name_space[("mu=Q", "even_im")]), "rb") as f:
    AICres_q4_even_im = pickle.load(f)

# -----------------------------
# Input data
# -----------------------------
fit_data = np.array(MR_im_eve[h])
fit_data_b = np.array(BR_im_eve[h])[:, :]
x_data = np.array(t_space)
x_dense = np.linspace(x_data[0], x_data[-1], 40)

# -----------------------------
# Models to compare
# -----------------------------
model_info = [
    ("Tree, $\\mu=x$", T_running_mu_R_q_even_q4_even, AICres_tree_even_im),
    ("1-loop, $\\mu=1.5$", O15_fit_running_mu_R_q_even_q4_even, AICres_ol15_even_im),
    ("1-loop, $\\mu=Q$", Q_fit_running_mu_R_q_even_q4_even, AICres_q4_even_im),
]

# -----------------------------
# Plot
# -----------------------------
fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
ax.grid(color="gray", linestyle="--", linewidth=1, alpha=0.5)
plt.title(rf"$R_{{even,Im}}(\tau)$ for {conf_name}")
ax.set_xlabel(r"$\tau$")
ax.set_ylabel(r"$R(\tau)$")

# Data
ax.errorbar(
    x_data,
    fit_data,
    yerr=tb.Bootstrap_erro(fit_data_b, 1),
    linestyle="",
    marker="s",
    ms=4,
    capsize=3,
    label="data"
)

# Fits
for name, model_fun, fit_obj in model_info:
    mean_dense = model_fun(x_dense, *fit_obj.res)
    mean_data = model_fun(x_data, *fit_obj.res)

    band_vals = np.array([model_fun(x_dense, *pars) for pars in fit_obj.boots_res])
    band_err = tb.Bootstrap_erro(band_vals, 0)

    fk_err = tb.Bootstrap_erro(fit_obj.boots_res[:, 0])
    mpsi_err = tb.Bootstrap_erro(fit_obj.boots_res[:, 1])

    label = (
        f"{name}\n"
        + rf"$\chi^2$: {fit_obj.chi.real:.3f}" + "\n"
        + rf"$f_k$: {fit_obj.res[0]:.3e} $\pm$ {fk_err:.3e}" + "\n"
        + rf"$m_{{\Psi}}$: {fit_obj.res[1]:.3e} $\pm$ {mpsi_err:.3e}" + "\n"
        + f"AIC range: {fit_obj.best_range[0]:.3f} to {fit_obj.best_range[1]:.3f}"
    )

    line = ax.plot(x_dense, mean_dense, linewidth=2, label=label)[0]

    ax.fill_between(
        x_dense,
        mean_dense - band_err,
        mean_dense + band_err,
        alpha=0.20,
        color=line.get_color()
    )

    ax.plot(
        x_data,
        mean_data,
        linestyle="",
        marker="x",
        ms=5,
        color=line.get_color()
    )
ax.legend(loc="best", fontsize=8)
plt.tight_layout()
ax.legend()
for t, h in zip(ax.get_legend().get_texts(), ax.get_legend().legend_handles):
    t.set_color(h.get_color())
plt.show()
#%%
h=1
ini, fin = 0, 15
fit_data = np.array(MR_re_eve[h])
fit_data_b = np.array(BR_re_eve[h])[:,:]
p0 = [3.3e-2]
bounds= [(-7/12,10)]

def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, TR_fitting_V_q_even_q4_odd, 2, AICres_tree_even_im.res[0], AICres_tree_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results)*1j
fit = tb.Fit_cov_AIC(fit_running_mu_R, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+ name_space[("tree", "even_re")], 'wb') as file:
    pickle.dump(fit, file)
AICres_tree_even_re = fit

def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_even_q4_odd, 1.5, AICres_ol15_even_im.res[0], AICres_ol15_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results)*1j
fit = tb.Fit_cov_AIC(fit_running_mu_R, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+ name_space[("one-loop", "even_re")], 'wb') as file:
    pickle.dump(fit, file)
AICres_ol15_even_re = fit

def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar)(tau, 1, OL_fitting_V_q_even_q4_odd_muQ2,  AICres_q4_even_im.res[0], AICres_q4_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results)*1j
fit = tb.Fit_cov_AIC(fit_running_mu_R, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+ name_space[("mu=Q", "even_re")], 'wb') as file:
    pickle.dump(fit, file)
AICres_q4_even_re = fit
#%%
# -----------------------------
# Load saved fit results
# -----------------------------
base = "OneLoopfitting"
tag = conf_name + str(kappa_hs[h])

with open(os.path.join(base, tag + name_space[("tree", "even_re")]), "rb") as f:
    AICres_tree_even_re = pickle.load(f)

with open(os.path.join(base, tag + name_space[("one-loop", "even_re")]), "rb") as f:
    AICres_ol15_even_re = pickle.load(f)

with open(os.path.join(base, tag + name_space[("mu=Q", "even_re")]), "rb") as f:
    AICres_q4_even_re = pickle.load(f)

# -----------------------------
# Data
# -----------------------------
fit_data = np.array(MR_re_eve[h])
fit_data_b = np.array(BR_re_eve[h])[:, :]
x_data = np.array(t_space)
x_dense = np.linspace(x_data[0], x_data[-1], 40)

# -----------------------------
# Model wrappers for plotting
# -----------------------------
def T_fit_running_mu_R_re_even(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, TR_fitting_V_q_even_q4_odd, 2, AICres_tree_even_im.res[0], AICres_tree_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results) * 1j

def O15_fit_running_mu_R_re_even(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_even_q4_odd, 1.5, AICres_ol15_even_im.res[0], AICres_ol15_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results) * 1j

def Q_fit_running_mu_R_re_even(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar)(tau, 1, OL_fitting_V_q_even_q4_odd_muQ2, AICres_q4_even_im.res[0], AICres_q4_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results) * 1j

model_info = [
    ("Tree, $\\mu=2$", T_fit_running_mu_R_re_even, AICres_tree_even_re),
    ("1-loop, $\\mu=1.5$", O15_fit_running_mu_R_re_even, AICres_ol15_even_re),
    ("1-loop, $\\mu=Q$", Q_fit_running_mu_R_re_even, AICres_q4_even_re),
]

# -----------------------------
# Plot
# -----------------------------
fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
ax.grid(color="gray", linestyle="--", linewidth=1, alpha=0.5)
ax.set_title(rf"$R_{{even,Re}}(\tau)$ for {conf_name}")
ax.set_xlabel(r"$\tau$")
ax.set_ylabel(r"$R(\tau)$")

ax.errorbar(
    x_data,
    fit_data,
    yerr=tb.Bootstrap_erro(fit_data_b, 1),
    linestyle="",
    marker="s",
    ms=4,
    capsize=3,
    label="data"
)

for name, model_fun, fit_obj in model_info:
    mean_dense = model_fun(x_dense, *fit_obj.res)
    mean_data = model_fun(x_data, *fit_obj.res)

    band_vals = np.array([model_fun(x_dense, *pars) for pars in fit_obj.boots_res])
    band_err = tb.Bootstrap_erro(band_vals, 0)

    a0_err = tb.Bootstrap_erro(Mmoment2Gmoment(fit_obj.boots_res[:, 0], 2, inv=True))

    label = (
        f"{name}\n"
        + rf"$\chi^2$: {fit_obj.chi.real:.3f}" + "\n"
        + rf"$a_2$: {Mmoment2Gmoment(fit_obj.res[0], 2, inv=True):.3e} $\pm$ {a0_err:.3e}" + "\n"
        + f"AIC range: {fit_obj.best_range[0]:.3f} to {fit_obj.best_range[1]:.3f}"
    )

    line = ax.plot(x_dense, mean_dense, linewidth=2, label=label)[0]

    ax.fill_between(
        x_dense,
        mean_dense - band_err,
        mean_dense + band_err,
        alpha=0.20,
        color=line.get_color()
    )

    ax.plot(
        x_data,
        mean_data,
        linestyle="",
        marker="x",
        ms=5,
        color=line.get_color()
    )

leg = ax.legend(loc="best", fontsize=8)
for text, handle in zip(leg.get_texts(), leg.legend_handles):
    text.set_color(handle.get_color())

plt.tight_layout()
plt.show()
#%%
h=1
ini, fin = 1, 15
fit_data = np.array(MR_re_odd[h])
fit_data_b = np.array(BR_re_odd[h])[:,:]
p0 = [3.3e-2]
bounds= [(-100,100)]

def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, TR_fitting_V_q_odd_q4_odd, 2, AICres_tree_even_im.res[0], AICres_tree_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results)*1j
fit = tb.Fit_cov_AIC(fit_running_mu_R, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100 ,min_subset_size=3)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+ name_space[("tree", "odd_re")], 'wb') as file:
    pickle.dump(fit, file)
AICres_tree_odd_re = fit

def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_odd_q4_odd, 1.5, AICres_ol15_even_im.res[0], AICres_ol15_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results)*1j
fit = tb.Fit_cov_AIC(fit_running_mu_R, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100 ,min_subset_size=3)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+ name_space[("one-loop", "odd_re")], 'wb') as file:
    pickle.dump(fit, file)
AICres_ol15_odd_re = fit

def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar)(tau, 1, OL_fitting_V_q_odd_q4_odd_muQ2, AICres_q4_even_im.res[0], AICres_q4_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results)*1j
fit = tb.Fit_cov_AIC(fit_running_mu_R, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100 ,min_subset_size=3)
with open('OneLoopfitting/'+conf_name+str(kappa_hs[h])+ name_space[("mu=Q", "odd_re")], 'wb') as file:
    pickle.dump(fit, file)
AICres_q4_odd_re = fit
#%%

# -----------------------------
# Load saved fit results
# -----------------------------
base = "OneLoopfitting"
tag = conf_name + str(kappa_hs[h])

with open(os.path.join(base, tag + name_space[("tree", "odd_re")]), "rb") as f:
    AICres_tree_odd_re = pickle.load(f)

with open(os.path.join(base, tag + name_space[("one-loop", "odd_re")]), "rb") as f:
    AICres_ol15_odd_re = pickle.load(f)

with open(os.path.join(base, tag + name_space[("mu=Q", "odd_re")]), "rb") as f:
    AICres_q4_odd_re = pickle.load(f)

# -----------------------------
# Data
# -----------------------------
fit_data = np.array(MR_re_odd[h])
fit_data_b = np.array(BR_re_odd[h])[:, :]
x_data = np.array(t_space)
x_dense = np.linspace(x_data[0], x_data[-1], 40)

# -----------------------------
# Model wrappers for plotting
# -----------------------------
def T_fit_running_mu_R_re_even(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, TR_fitting_V_q_odd_q4_odd, 2, AICres_tree_even_im.res[0], AICres_tree_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results) * 1j

def O15_fit_running_mu_R_re_even(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(tau, 1, OL_fitting_V_q_odd_q4_odd, 1.5, AICres_ol15_even_im.res[0], AICres_ol15_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results) * 1j

def Q_fit_running_mu_R_re_even(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar)(tau, 1, OL_fitting_V_q_odd_q4_odd_muQ2, AICres_q4_even_im.res[0], AICres_q4_even_im.res[1], a[0]) for tau in taus
    )
    return np.array(results) * 1j

model_info = [
    ("Tree, $\\mu=2$", T_fit_running_mu_R_re_even, AICres_tree_odd_re),
    ("1-loop, $\\mu=1.5$", O15_fit_running_mu_R_re_even, AICres_ol15_odd_re),
    ("1-loop, $\\mu=Q$", Q_fit_running_mu_R_re_even, AICres_q4_odd_re),
]

# -----------------------------
# Plot
# -----------------------------
fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
ax.grid(color="gray", linestyle="--", linewidth=1, alpha=0.5)
ax.set_title(rf"$R_{{odd,Re}}(\tau)$ for {conf_name}")
ax.set_xlabel(r"$\tau$")
ax.set_ylabel(r"$R(\tau)$")

ax.errorbar(
    x_data,
    fit_data,
    yerr=tb.Bootstrap_erro(fit_data_b, 1),
    linestyle="",
    marker="s",
    ms=4,
    capsize=3,
    label="data"
)

for name, model_fun, fit_obj in model_info:
    mean_dense = model_fun(x_dense, *fit_obj.res)
    mean_data = model_fun(x_data, *fit_obj.res)

    band_vals = np.array([model_fun(x_dense, *pars) for pars in fit_obj.boots_res])
    band_err = tb.Bootstrap_erro(band_vals, 0)

    a0_err = tb.Bootstrap_erro(Mmoment2Gmoment(fit_obj.boots_res[:, 0], 1 , inv=True))

    label = (
        f"{name}\n"
        + rf"$\chi^2$: {fit_obj.chi.real:.3f}" + "\n"
        + rf"$a_1$: {Mmoment2Gmoment(fit_obj.res[0], 1, inv=True):.3e} $\pm$ {a0_err:.3e}" + "\n"
        + f"AIC range: {fit_obj.best_range[0]:.3f} to {fit_obj.best_range[1]:.3f}"
    )

    line = ax.plot(x_dense, mean_dense, linewidth=2, label=label)[0]

    ax.fill_between(
        x_dense,
        mean_dense - band_err,
        mean_dense + band_err,
        alpha=0.20,
        color=line.get_color()
    )

    ax.plot(
        x_data,
        mean_data,
        linestyle="",
        marker="x",
        ms=5,
        color=line.get_color()
    )

leg = ax.legend(loc="best", fontsize=8)
for text, handle in zip(leg.get_texts(), leg.legend_handles):
    text.set_color(handle.get_color())

plt.tight_layout()
plt.show()
#%%
h = 1
ini, fin = 1, 15
fit_data = np.array(MR_im_odd[h])
fit_data_b = np.array(BR_im_odd[h])[:, :]
p0 = [3.3e-2]
bounds = [(-100, 100)]

def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(
            tau, 1, TR_fitting_V_q_odd_q4_even, 2,
            AICres_tree_even_im.res[0], AICres_tree_even_im.res[1], a[0]
        ) for tau in taus
    )
    return np.array(results) * (-1j)

fit = tb.Fit_cov_AIC(
    fit_running_mu_R,
    t_space[ini:fin],
    fit_data[ini:fin],
    fit_data_b[ini:fin],
    p0=p0,
    bounds=bounds,
    bsteps=100,
    min_subset_size=3
)
with open('OneLoopfitting/' + conf_name + str(kappa_hs[h]) + name_space[("tree", "odd_im")], 'wb') as file:
    pickle.dump(fit, file)
AICres_tree_odd_im = fit

def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(
            tau, 1, OL_fitting_V_q_odd_q4_even, 1.5,
            AICres_ol15_even_im.res[0], AICres_ol15_even_im.res[1], a[0]
        ) for tau in taus
    )
    return np.array(results) * (-1j)

fit = tb.Fit_cov_AIC(
    fit_running_mu_R,
    t_space[ini:fin],
    fit_data[ini:fin],
    fit_data_b[ini:fin],
    p0=p0,
    bounds=bounds,
    bsteps=100,
    min_subset_size=3
)
with open('OneLoopfitting/' + conf_name + str(kappa_hs[h]) + name_space[("one-loop", "odd_im")], 'wb') as file:
    pickle.dump(fit, file)
AICres_ol15_odd_im = fit

def fit_running_mu_R(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar)(
            tau, 1, OL_fitting_V_q_odd_q4_even_muQ2,
            AICres_q4_even_im.res[0], AICres_q4_even_im.res[1], a[0]
        ) for tau in taus
    )
    return np.array(results) * (-1j)

fit = tb.Fit_cov_AIC(
    fit_running_mu_R,
    t_space[ini:fin],
    fit_data[ini:fin],
    fit_data_b[ini:fin],
    p0=p0,
    bounds=bounds,
    bsteps=100,
    min_subset_size=3
)
with open('OneLoopfitting/' + conf_name + str(kappa_hs[h]) + name_space[("mu=Q", "odd_im")], 'wb') as file:
    pickle.dump(fit, file)
AICres_q4_odd_im = fit
#%%
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Load saved fit results
# -----------------------------
base = "OneLoopfitting"
tag = conf_name + str(kappa_hs[h])

with open(os.path.join(base, tag + name_space[("tree", "odd_im")]), "rb") as f:
    AICres_tree_odd_im = pickle.load(f)

with open(os.path.join(base, tag + name_space[("one-loop", "odd_im")]), "rb") as f:
    AICres_ol15_odd_im = pickle.load(f)

with open(os.path.join(base, tag + name_space[("mu=Q", "odd_im")]), "rb") as f:
    AICres_q4_odd_im = pickle.load(f)

# -----------------------------
# Data
# -----------------------------
fit_data = np.array(MR_im_odd[h])
fit_data_b = np.array(BR_im_odd[h])[:, :]
x_data = np.array(t_space)
x_dense = np.linspace(x_data[0], x_data[-1], 40)

# -----------------------------
# Model wrappers for plotting
# -----------------------------
def T_fit_running_mu_R_im_odd(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(
            tau, 1, TR_fitting_V_q_odd_q4_even, 2,
            AICres_tree_even_im.res[0], AICres_tree_even_im.res[1], a[0]
        ) for tau in taus
    )
    return np.array(results) * (-1j)

def O15_fit_running_mu_R_im_odd(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(
            tau, 1, OL_fitting_V_q_odd_q4_even, 1.5,
            AICres_ol15_even_im.res[0], AICres_ol15_even_im.res[1], a[0]
        ) for tau in taus
    )
    return np.array(results) * (-1j)

def Q_fit_running_mu_R_im_odd(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar)(
            tau, 1, OL_fitting_V_q_odd_q4_even_muQ2,
            AICres_q4_even_im.res[0], AICres_q4_even_im.res[1], a[0]
        ) for tau in taus
    )
    return np.array(results) * (-1j)

model_info = [
    ("Tree, $\\mu=2$", T_fit_running_mu_R_im_odd, AICres_tree_odd_im),
    ("1-loop, $\\mu=1.5$", O15_fit_running_mu_R_im_odd, AICres_ol15_odd_im),
    ("1-loop, $\\mu=Q$", Q_fit_running_mu_R_im_odd, AICres_q4_odd_im),
]

# -----------------------------
# Plot
# -----------------------------
fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
ax.grid(color="gray", linestyle="--", linewidth=1, alpha=0.5)
ax.set_title(rf"$R_{{odd,Im}}(\tau)$ for {conf_name}")
ax.set_xlabel(r"$\tau$")
ax.set_ylabel(r"$R(\tau)$")

ax.errorbar(
    x_data,
    fit_data,
    yerr=tb.Bootstrap_erro(fit_data_b, 1),
    linestyle="",
    marker="s",
    ms=4,
    capsize=3,
    label="data"
)

for name, model_fun, fit_obj in model_info:
    mean_dense = model_fun(x_dense, *fit_obj.res)
    mean_data = model_fun(x_data, *fit_obj.res)

    band_vals = np.array([model_fun(x_dense, *pars) for pars in fit_obj.boots_res])
    band_err = tb.Bootstrap_erro(band_vals, 0)

    a0_err = tb.Bootstrap_erro(Mmoment2Gmoment(fit_obj.boots_res[:, 0], 1, inv=True))

    label = (
        f"{name}\n"
        + rf"$\chi^2$: {fit_obj.chi.real:.3f}" + "\n"
        + rf"$a_1$: {Mmoment2Gmoment(fit_obj.res[0], 1, inv=True):.3e} $\pm$ {a0_err:.3e}" + "\n"
        + f"AIC range: {fit_obj.best_range[0]:.3f} to {fit_obj.best_range[1]:.3f}"
    )

    line = ax.plot(x_dense, mean_dense, linewidth=2, label=label)[0]

    ax.fill_between(
        x_dense,
        mean_dense - band_err,
        mean_dense + band_err,
        alpha=0.20,
        color=line.get_color()
    )

    ax.plot(
        x_data,
        mean_data,
        linestyle="",
        marker="x",
        ms=5,
        color=line.get_color()
    )

leg = ax.legend(loc="best", fontsize=8)
for text, handle in zip(leg.get_texts(), leg.legend_handles):
    text.set_color(handle.get_color())

plt.tight_layout()
plt.show()
#%%
"""
import time
import numpy as np
from itertools import product

# --------------------------------------------------
# Build all contiguous subsets
# --------------------------------------------------
def build_subsets(num_points, min_subset_size):
    subsets = []
    for start in range(0, num_points - min_subset_size + 1):
        for end in range(start + min_subset_size - 1, num_points):
            subsets.append(list(range(start, end + 1)))
    return subsets

# --------------------------------------------------
# Collect data from a subset
# --------------------------------------------------
def take_subset(mean_data, boot_data, subset):
    return mean_data[subset], boot_data[subset, :]

# --------------------------------------------------
# Global AIC fit with independent fit range for each channel
# Parameters: fk, mpsi, a1, a2
# --------------------------------------------------
def Fit_cov_AIC_global_4ch(
    model_even_im,
    model_even_re,
    model_odd_im,
    model_odd_re,
    taus,
    mean_even_im,
    boot_even_im,
    mean_even_re,
    boot_even_re,
    mean_odd_im,
    boot_odd_im,
    mean_odd_re,
    boot_odd_re,
    p0,
    bounds,
    min_subset_size=3,
    bsteps=100,
    maxfev=100000,
    shrinkage=0,
    tol=1e-5,
    Method='Nelder-Mead',
):
    n_tau = len(taus)

    subsets_eim = build_subsets(n_tau, min_subset_size)
    subsets_ere = build_subsets(n_tau, min_subset_size)
    subsets_oim = build_subsets(n_tau, min_subset_size)
    subsets_ore = build_subsets(n_tau, min_subset_size)

    all_AIC = []
    all_chi = []
    all_res = []
    all_subsets = []

    print("Start global AIC fitting")
    start_time = time.time()

    total_jobs = (
        len(subsets_eim)
        * len(subsets_ere)
        * len(subsets_oim)
        * len(subsets_ore)
    )
    count = 0

    for sub_eim, sub_ere, sub_oim, sub_ore in product(
        subsets_eim, subsets_ere, subsets_oim, subsets_ore
    ):
        count += 1
        if count % 50 == 0 or count == 1:
            tb.progress_bar(count, total_jobs)

        tau_eim = taus[sub_eim]
        tau_ere = taus[sub_ere]
        tau_oim = taus[sub_oim]
        tau_ore = taus[sub_ore]

        mean_eim, boot_eim = take_subset(mean_even_im, boot_even_im, sub_eim)
        mean_ere, boot_ere = take_subset(mean_even_re, boot_even_re, sub_ere)
        mean_oim, boot_oim = take_subset(mean_odd_im, boot_odd_im, sub_oim)
        mean_ore, boot_ore = take_subset(mean_odd_re, boot_odd_re, sub_ore)

        global_mean = np.concatenate([mean_eim, mean_ere, mean_oim, mean_ore])
        global_boot = np.concatenate([boot_eim, boot_ere, boot_oim, boot_ore], axis=0)
        x_dummy = np.arange(len(global_mean))

        def global_model(x_dummy, fk, mpsi, a1, a2):
            y_eim = model_even_im(tau_eim, fk, mpsi, a1, a2)
            y_ere = model_even_re(tau_ere, fk, mpsi, a1, a2)
            y_oim = model_odd_im(tau_oim, fk, mpsi, a1, a2)
            y_ore = model_odd_re(tau_ore, fk, mpsi, a1, a2)
            return np.concatenate([y_eim, y_ere, y_oim, y_ore])

        fit = tb.Fit_cov(
            global_model,
            x_dummy,
            global_mean,
            global_boot,
            boots=False,
            mini=True,
            shrinkage=shrinkage,
            tol=tol,
            p0=p0,
            maxfev=maxfev,
            bounds=bounds,
            x0=None,
            Method=Method,
            shows=False,
        )

        n_data = len(global_mean)
        n_par = len(fit.res)
        aic_val = tb.Akaike_Information_Criterion(fit, n_data - n_par)

        all_AIC.append(aic_val)
        all_chi.append(fit.chi)
        all_res.append(fit.res)
        all_subsets.append((sub_eim, sub_ere, sub_oim, sub_ore))

    end_time = time.time()
    print(f"execution time: {end_time - start_time} seconds")

    best_idx = np.argmax(all_AIC)   # keep consistent with your original code
    best_subsets = all_subsets[best_idx]

    sub_eim, sub_ere, sub_oim, sub_ore = best_subsets

    tau_eim = taus[sub_eim]
    tau_ere = taus[sub_ere]
    tau_oim = taus[sub_oim]
    tau_ore = taus[sub_ore]

    mean_eim, boot_eim = take_subset(mean_even_im, boot_even_im, sub_eim)
    mean_ere, boot_ere = take_subset(mean_even_re, boot_even_re, sub_ere)
    mean_oim, boot_oim = take_subset(mean_odd_im, boot_odd_im, sub_oim)
    mean_ore, boot_ore = take_subset(mean_odd_re, boot_odd_re, sub_ore)

    global_mean = np.concatenate([mean_eim, mean_ere, mean_oim, mean_ore])
    global_boot = np.concatenate([boot_eim, boot_ere, boot_oim, boot_ore], axis=0)
    x_dummy = np.arange(len(global_mean))

    def best_global_model(x_dummy, fk, mpsi, a1, a2):
        y_eim = model_even_im(tau_eim, fk, mpsi, a1, a2)
        y_ere = model_even_re(tau_ere, fk, mpsi, a1, a2)
        y_oim = model_odd_im(tau_oim, fk, mpsi, a1, a2)
        y_ore = model_odd_re(tau_ore, fk, mpsi, a1, a2)
        return np.concatenate([y_eim, y_ere, y_oim, y_ore])

    best_fit = tb.Fit_cov(
        best_global_model,
        x_dummy,
        global_mean,
        global_boot,
        boots=True,
        mini=True,
        shrinkage=shrinkage,
        tol=tol,
        p0=p0,
        maxfev=maxfev,
        bounds=bounds,
        x0=None,
        Method=Method,
        shows=True,
        bsteps=bsteps,
    )

    return tb.Pair(
        AIC=all_AIC[best_idx],
        chi=best_fit.chi,
        res=best_fit.res,
        boots_res=best_fit.boots_res,
        best_fit=best_fit,
        best_subsets=best_subsets,
        best_ranges=(
            (tau_eim[0], tau_eim[-1]),
            (tau_ere[0], tau_ere[-1]),
            (tau_oim[0], tau_oim[-1]),
            (tau_ore[0], tau_ore[-1]),
        ),
        all_AIC=all_AIC,
        all_chi_square=all_chi,
        all_results=all_res,
        all_subsets=all_subsets,
    )
#%%
def model_even_im(taus, fk, mpsi, a1, a2):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(
            tau, 1, OL_fitting_V_q_even_q4_even, 2, fk, mpsi, a2
        ) for tau in taus
    )
    return np.array(results) * (-1j)

def model_even_re(taus, fk, mpsi, a1, a2):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(
            tau, 1, OL_fitting_V_q_even_q4_odd, 2, fk, mpsi, a2
        ) for tau in taus
    )
    return np.array(results) * (1j)

def model_odd_im(taus, fk, mpsi, a1, a2):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(
            tau, 1, OL_fitting_V_q_odd_q4_even, 2, fk, mpsi, a1
        ) for tau in taus
    )
    return np.array(results) * (-1j)

def model_odd_re(taus, fk, mpsi, a1, a2):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar_mu)(
            tau, 1, OL_fitting_V_q_odd_q4_odd, 2, fk, mpsi, a1
        ) for tau in taus
    )
    return np.array(results) * (1j)
#%%
h = 1
taus = np.array(t_space)

mean_even_im = np.array(MR_im_eve[h])
boot_even_im = np.array(BR_im_eve[h])[:, :]

mean_even_re = np.array(MR_re_eve[h])
boot_even_re = np.array(BR_re_eve[h])[:, :]

mean_odd_im = np.array(MR_im_odd[h])
boot_odd_im = np.array(BR_im_odd[h])[:, :]

mean_odd_re = np.array(MR_re_odd[h])
boot_odd_re = np.array(BR_re_odd[h])[:, :]

p0 = [3.3e-2, 0.8, 0.05, 0.10]
bounds = [
    (0.01, 0.10),   # fk
    (0.0, 10.0),    # mpsi
    (-1.0, 1.0),    # a1
    (-1.0, 1.0),    # a2
]

global_fit = Fit_cov_AIC_global_4ch(
    model_even_im,
    model_even_re,
    model_odd_im,
    model_odd_re,
    taus,
    mean_even_im,
    boot_even_im,
    mean_even_re,
    boot_even_re,
    mean_odd_im,
    boot_odd_im,
    mean_odd_re,
    boot_odd_re,
    p0=p0,
    bounds=bounds,
    min_subset_size=3,
    bsteps=100,
    maxfev=1000000,
)

print("fk   =", global_fit.res[0], "+-", tb.Bootstrap_erro(global_fit.boots_res[:, 0]))
print("mpsi =", global_fit.res[1], "+-", tb.Bootstrap_erro(global_fit.boots_res[:, 1]))
print("a1   =", global_fit.res[2], "+-", tb.Bootstrap_erro(global_fit.boots_res[:, 2]))
print("a2   =", global_fit.res[3], "+-", tb.Bootstrap_erro(global_fit.boots_res[:, 3]))
print("chi2 =", global_fit.chi)
print("AIC  =", global_fit.AIC)
print("best ranges =", global_fit.best_ranges)
"""