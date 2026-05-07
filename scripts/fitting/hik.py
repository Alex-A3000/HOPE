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
i = 4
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

dirp = "Vuv_fittingresults/"
kappa_hs = ["0.115000","0.124500"]
dirp = "Vuv_fittingresults/"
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
    mom2 = a[2] if len(a) > 2 else -7/12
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
def fit_running_mu_R_q_even_q4_even(taus, *a):
    results = Parallel(n_jobs=4)(
        delayed(C_Integrand_scalar)(tau, 1, OL_fitting_V_q_even_q4_even_muQ2, *a) for tau in taus
    )
    return np.array(results)*-1j

h=0
ini, fin = 7,10
fit_data = np.array(MR_im_eve[h])
fit_data_b = np.array(BR_im_eve[h])[:,:]
p0 = [3.3e-2, 0.9]#, 0.2]
bounds= [(0.01,100),(0,100)]#,(-7/12,100)]
fit = tb.Fit_cov(fit_running_mu_R_q_even_q4_even, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
M_psi = fit.res[1]
F_k = fit.res[0]
with open('OneLoopfitting2/'+conf_name+str(kappa_hs[h])+'EI.pickle', 'wb') as file:
    pickle.dump(fit, file)

#%%
def fit_running_mu_R_q_even_q4_odd(taus, *a):
    results = Parallel(n_jobs=8)(
        delayed(C_Integrand_scalar)(tau, 1, OL_fitting_V_q_even_q4_odd_muQ2, F_k, M_psi, a[0]) for tau in taus
    )
    return np.array(results)*1j


ini, fin = 8, 14
fit_data = np.array(MR_re_eve[h])
fit_data_b = np.array(BR_re_eve[h])[:,:]
p0 = [0.0]
bounds= [(-100,100)]
fit = tb.Fit_cov(fit_running_mu_R_q_even_q4_odd, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
with open('OneLoopfitting2/'+conf_name+str(kappa_hs[h])+'ER.pickle', 'wb') as file:
    pickle.dump(fit, file)
mom2=fit.res[0]
#%%
def fit_running_mu_R_q_odd_q4_even(taus, *a):
    results = Parallel(n_jobs=8)(
        delayed(C_Integrand_scalar)(tau, 1, OL_fitting_V_q_odd_q4_even_muQ2, F_k, M_psi, *a) for tau in taus
    )
    return np.array(results)*-1j


ini, fin = 7,14
fit_data = np.array(MR_im_odd[h])
fit_data_b = np.array(BR_im_odd[h])[:,:]
p0 = [1e-7]#,1e-7]
bounds= [(-100,100)]#, (-100,100)]
fit = tb.Fit_cov(fit_running_mu_R_q_odd_q4_even, t_space[ini:fin], fit_data[ini:fin], fit_data_b[ini:fin], p0=p0, bounds=bounds, bsteps=100)
mom1 = fit.res[0]

with open('OneLoopfitting2/'+conf_name+str(kappa_hs[h])+'OI.pickle', 'wb') as file:
    pickle.dump(fit, file)
