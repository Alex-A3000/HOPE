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

# fitting model
def con_fun(x, *a):
    return a[0]

def exp_fun(x,*a):
    return a[0] - a[1]*np.exp(-1*a[2]*x)

List = [
    ["B451", 500, 0.136981, 0.136409, 64,  [10, 12, 14], 0.075, 32],
    ["B452", 400, 0.137045, 0.136378, 64,  [6, 8, 10, 12, 14, 16], 0.075, 32],
    ["N450", 280, 0.137099, 0.136353, 128, [10, 12, 14, 16], 0.075, 48],
    ["N304", 420, 0.137079, 0.136665, 128, [15, 18, 21, 24], 0.049, 48],
    ["N305", 250, 0.137025, 0.136676, 128, [15, 18, 21, 24], 0.049, 48],
]
fminv_to_GEV = 1/5.068
i = 1
latt_space = List[i][6]
Lx = List[i][7]
Ntau = 10
cutdata = 0
bounds1 = [(0,np.inf), (0,np.inf), (0,np.inf)]
p1 = [1e-5,1e-5,1e-5]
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

# load the fitting result
dir = "kaon_result/"
name = conf_name + "GEVP_OP_fitting_result.pickle"

with open(dir + name, 'rb') as f:
    fitting_result = pickle.load(f)

eigenvectors = fitting_result["eigenvector"]
OPfitting_exponential = fitting_result["exponential"]
#define the directory of input data
three_pt_dir = conf_name + "/"
kappa_hs = ["0.124500"]
# kappa_hs = ["0.115000","0.124500"]

tau_es = List[i][5]
nk = len(kappa_hs)
nb = 4 * Nconf

R_fit  = {k: np.empty((nk, Ntau), dtype=object) for k in ["re_odd", "re_eve", "im_odd", "im_eve"]}
MR     = {k: np.zeros((nk, Ntau)) for k in R_fit}
BR     = {k: np.zeros((nk, Ntau, nb)) for k in R_fit}

R_fitx  = {k: np.empty((nk, Ntau), dtype=object) for k in range(4)}
MRx    = {k: np.zeros((nk, Ntau)) for k in R_fitx}
BRx     = {k: np.zeros((nk, Ntau, nb)) for k in R_fitx}
R_fitG  = np.empty((nk, Ntau), dtype=object)

shape = (len(kappa_hs), Ntau, len(tau_es))
shape_b = (len(kappa_hs), Ntau, len(tau_es), 4 * Nconf)

data = {k: np.zeros(shape) for k in ["re_odd", "re_eve", "im_odd", "im_eve"]}
data_b = {k: np.zeros(shape_b) for k in ["re_odd", "re_eve", "im_odd", "im_eve"]}

R   = np.zeros((nk, Ntau, len(tau_es), 4))
R_b = np.zeros((nk, Ntau, len(tau_es), 4, nb))

def Fit_cov_AIC_global_4ch(R,R_b,tau_es):
    global_mean = np.concatenate([R[0], R[1], R[2], R[3]])
    global_boot = np.concatenate([R_b[0], R_b[1], R_b[2], R_b[3]])
    x_dummy = np.arange(len(global_mean))
    # this 4ch have same exp(-d*tau_e) !?
    def global_model(x_dummy, a0, a1, a2, a3, b0, b1, b2, b3, k):
        ch_0 = exp_fun(tau_es,a0,b0,k)
        ch_1 = -1*exp_fun(tau_es,a1,b1,k)
        ch_2 = exp_fun(tau_es,a2,b2,k)
        ch_3 = -1*exp_fun(tau_es,a3,b3,k)
        return np.concatenate([ch_0, ch_1, ch_2, ch_3])
    fit = tb.Fit_cov(
        global_model,
        x_dummy,
        global_mean,
        global_boot,
        p0=[1e-5 for k in range(9)],
        bounds=[(0, np.inf) for k in range(9)])
    return fit
    
    

channel_map = {
    "im_odd":  ("im_odd",   1),
    "im_eve":  ("im_even",  1),
    "re_odd":  ("re_odd",  -1),
    "re_eve":  ("re_even", -1),
}

for i, kappa_h in enumerate(kappa_hs):
    three_pt_data = tb.hadronic_tensor(
        three_pt_dir, kappa_l, kappa_s, kappa_h, Nconf, Lt, tau_es, fitting_result
    )

    for tau in range(Ntau):
        for t_e in range(len(tau_es)):
            R[i, tau, t_e] = three_pt_data.R[t_e, :, -tau]
            R_b[i, tau, t_e] = three_pt_data.R_b[t_e, :, :, -tau]

            for key, (attr, sign) in channel_map.items():
                data[key][i, tau, t_e] = sign * getattr(three_pt_data, attr)[t_e][0][-tau]
                data_b[key][i, tau, t_e] = sign * getattr(three_pt_data, attr + "_b")[t_e][0][:, -tau]

        x = np.array(tau_es)
        for key in channel_map:
            fit = tb.Fit_cov(
                exp_fun,
                x,
                data[key][i, tau, :],
                data_b[key][i, tau, :],
                bounds=[(0,1.3*abs(data[key][i, tau, -1])), (0,np.inf), (0,np.inf)],
                p0=[data[key][i, tau, -1], 1e-8, 1e2],
                Method="L-BFGS-B"
            )
            R_fit[key][i, tau] = fit
            MR[key][i, tau] = fit.res[0]
            BR[key][i, tau] = fit.boots_res[:, 0]
            # MR[key][i, tau] = data[key][i, tau, -3]
            # BR[key][i, tau] = data_b[key][i, tau, -3]

            #diff way
        for ch in range(4):
            fit = tb.Fit_cov(
                exp_fun,
                x,
                (-1)**(ch)*R[i, tau, :, ch],
                (-1)**(ch)*R_b[i, tau, :, ch, :],
                bounds=[(0, 1.3*abs(R[i, tau, -1, ch])), (0,np.inf), (0,np.inf)],
                p0=[(-1)**(ch)*R[i, tau, -1, ch], 1e-8, 1e2],
                Method="L-BFGS-B"
            )
            R_fitx[ch][i, tau] = fit
            MRx[ch][i, tau] = fit.res[0]
            BRx[ch][i, tau] = fit.boots_res[:, 0]
        R_fitG[i, tau] = Fit_cov_AIC_global_4ch(R[i, tau, :, :].T, [R_b[i, tau, :, ch, :] for ch in range(4)],x)
            

R_re_odd, R_re_eve, R_im_odd, R_im_eve = [R_fit[k] for k in ["re_odd", "re_eve", "im_odd", "im_eve"]]
MR_re_odd, MR_re_eve, MR_im_odd, MR_im_eve = [MR[k] for k in ["re_odd", "re_eve", "im_odd", "im_eve"]]
BR_re_odd, BR_re_eve, BR_im_odd, BR_im_eve = [BR[k] for k in ["re_odd", "re_eve", "im_odd", "im_eve"]]
Odd_im, Even_im, Odd_re, Even_re = [data[k] for k in ["im_odd", "im_eve", "re_odd", "re_eve"]]
Odd_im_b, Even_im_b, Odd_re_b, Even_re_b = [data_b[k] for k in ["im_odd", "im_eve", "re_odd", "re_eve"]]
#%% save results
"""
import os, pickle
os.makedirs(dirp, exist_ok=True)

out = {
    "meta": {
        "conf_name": conf_name,
        "kappa_l": kappa_l,
        "kappa_s": kappa_s,
        "kappa_hs": kappa_hs,
        "Ntau": Ntau,
        "tau_es": tau_es,
    },

    # (A) recommended: store numbers only
    "MR": {
        "re_odd": MR_re_odd,
        "re_eve": MR_re_eve,
        "im_odd": MR_im_odd,
        "im_eve": MR_im_eve,
    },
    "BR": {
        "re_odd": BR_re_odd,
        "re_eve": BR_re_eve,
        "im_odd": BR_im_odd,
        "im_eve": BR_im_eve,
    },

    # (B) optional: store full FitResult objects (can be large / sometimes fragile)
    "R_fitobj": {
        "re_odd": R_re_odd,
        "re_eve": R_re_eve,
        "im_odd": R_im_odd,
        "im_eve": R_im_eve,
    },
}

fname = os.path.join(dirp, f"{conf_name}_Rconstfit_KappaHs{kappa_hs}.pickle")
with open(fname, "wb") as f:
    pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)

print("Saved:", fname)
"""

#%%
plt.rcParams.update({"text.usetex": False})  # Enable LaTeX rendering
for h, kappa_h in enumerate(kappa_hs):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    plt.title(f"$R_{{even,Im}}$ for kappa_h={kappa_h}")
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Even_im[h, :, i], tb.Bootstrap_erro(Even_im_b[h, :, i, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = MR_im_eve[h][j]
        y_err = tb.Bootstrap_erro(BR_im_eve[h][j], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
        
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    plt.title(f"$R_{{even,Re}}$ for kappa_h={kappa_h}")
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Even_re[h, :, i], tb.Bootstrap_erro(Even_re_b[h, :, i, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = MR_re_eve[h][j]
        y_err = tb.Bootstrap_erro(BR_re_eve[h][j], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
        
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    plt.title(f"$R_{{odd,Im}}$ for kappa_h={kappa_h}")
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Odd_im[h, :, i], tb.Bootstrap_erro(Odd_im_b[h, :, i, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = MR_im_odd[h][j]
        y_err = tb.Bootstrap_erro(BR_im_odd[h][j], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
       
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    plt.title(f"$R_{{odd,Re}}$ for kappa_h={kappa_h}")
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Odd_re[h, :, i], tb.Bootstrap_erro(Odd_re_b[h, :, i, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = MR_re_odd[h][j]
        y_err = tb.Bootstrap_erro(BR_re_odd[h][j], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
#%%
plt.rcParams.update({"text.usetex": False})  # Enable LaTeX rendering
for h, kappa_h in enumerate(kappa_hs):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, R[h, :, i, 0], tb.Bootstrap_erro(R_b[h, :, i, 0, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = R_fitG[h,j].res[0]
        y_err = tb.Bootstrap_erro(R_fitG[h,j].boots_res[:,0], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
        plt.annotate(
            f"{R_fitG[h, j].res[8]:.3f} +- {tb.Bootstrap_erro(R_fitG[h, j].boots_res[:,8]):.3f}",
            (j, y_fit),
            fontsize=10,
            alpha=0.8)
        
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)

    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, R[h, :, i, 1], tb.Bootstrap_erro(R_b[h, :, i, 1, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = -R_fitG[h,j].res[1]
        y_err = tb.Bootstrap_erro(R_fitG[h,j].boots_res[:,1], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
        plt.annotate(
            f"{R_fitG[h, j].res[8]:.3f} +- {tb.Bootstrap_erro(R_fitG[h, j].boots_res[:,8]):.3f}",
            (j, y_fit),
            fontsize=10,
            alpha=0.8)
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, R[h, :, i, 2], tb.Bootstrap_erro(R_b[h, :, i, 2, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = R_fitG[h,j].res[2]
        y_err = tb.Bootstrap_erro(R_fitG[h,j].boots_res[:,2], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
        plt.annotate(
            f"{R_fitG[h, j].res[8]:.3f} +- {tb.Bootstrap_erro(R_fitG[h, j].boots_res[:,8]):.3f}",
            (j, y_fit),
            fontsize=10,
            alpha=0.8)
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, R[h, :, i, 3], tb.Bootstrap_erro(R_b[h, :, i, 3, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = -R_fitG[h,j].res[3]
        y_err = tb.Bootstrap_erro(R_fitG[h,j].boots_res[:,3], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
        plt.annotate(
           f"{R_fitG[h, j].res[8]:.3f} +- {tb.Bootstrap_erro(R_fitG[h, j].boots_res[:,8]):.3f}",
            (j, y_fit),
            fontsize=10,
            alpha=0.8)
#%%
plt.rcParams.update({"text.usetex": False})  # Enable LaTeX rendering
for h, kappa_h in enumerate(kappa_hs):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, R[h, :, i, 0], tb.Bootstrap_erro(R_b[h, :, i, 0, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = MRx[0][h,j]
        y_err = tb.Bootstrap_erro(BRx[0][h,j], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
        plt.annotate(
            f"{R_fitx[0][h, j].res[2]:.3f} +- {tb.Bootstrap_erro(R_fitx[0][h, j].boots_res[:,2]):.3f}",
            (j, y_fit),
            fontsize=10,
            alpha=0.8)
        
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)

    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, R[h, :, i, 1], tb.Bootstrap_erro(R_b[h, :, i, 1, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = -MRx[1][h,j]
        y_err = tb.Bootstrap_erro(-BRx[1][h,j], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
        plt.annotate(
            f"{R_fitx[1][h, j].res[2]:.3f} +- {tb.Bootstrap_erro(R_fitx[1][h, j].boots_res[:,2]):.3f}",
            (j, y_fit),
            fontsize=10,
            alpha=0.8)
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, R[h, :, i, 2], tb.Bootstrap_erro(R_b[h, :, i, 2, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = MRx[2][h,j]
        y_err = tb.Bootstrap_erro(BRx[2][h,j], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
        plt.annotate(
            f"{R_fitx[2][h, j].res[2]:.3f} +- {tb.Bootstrap_erro(R_fitx[2][h, j].boots_res[:,2]):.3f}",
            (j, y_fit),
            fontsize=10,
            alpha=0.8)
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, R[h, :, i, 3], tb.Bootstrap_erro(R_b[h, :, i, 3, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = -MRx[3][h,j]
        y_err = tb.Bootstrap_erro(-BRx[3][h,j], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
        plt.annotate(
            f"{R_fitx[3][h, j].res[2]:.3f} +- {tb.Bootstrap_erro(R_fitx[3][h, j].boots_res[:,2]):.3f}",
            (j, y_fit),
            fontsize=10,
            alpha=0.8)
#%%
plt.rcParams.update({"text.usetex": False})  # Enable LaTeX rendering
for h, kappa_h in enumerate(kappa_hs):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    plt.title(f"$R_{{even,Im}}$ for kappa_h={kappa_h}")
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Even_im[h, :, i], tb.Bootstrap_erro(Even_im_b[h, :, i, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = MR_im_eve[h][j]
        y_err = tb.Bootstrap_erro(BR_im_eve[h][j], 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='red', alpha=0.3)
    for j in range(cutdata, Ntau):
        y_fit = 1/4*(MRx[0][h,j] + MRx[1][h,j] + MRx[2][h,j] + MRx[3][h,j])
        y_err = tb.Bootstrap_erro(1/4*(BRx[0][h,j] + BRx[1][h,j] + BRx[2][h,j] + BRx[3][h,j]), 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='blue', alpha=0.3)
        
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    plt.title(f"$R_{{even,Re}}$ for kappa_h={kappa_h}")
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Even_re[h, :, i], tb.Bootstrap_erro(Even_re_b[h, :, i, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = -1/4*(MRx[0][h,j] - MRx[1][h,j] + MRx[2][h,j] - MRx[3][h,j])
        y_err = tb.Bootstrap_erro(1/4*(BRx[0][h,j] - BRx[1][h,j] + BRx[2][h,j] - BRx[3][h,j]), 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='blue', alpha=0.3)
        
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    plt.title(f"$R_{{odd,Im}}$ for kappa_h={kappa_h}")
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Odd_im[h, :, i], tb.Bootstrap_erro(Odd_im_b[h, :, i, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = 1/4*(MRx[0][h,j] - MRx[1][h,j] - MRx[2][h,j] + MRx[3][h,j])
        y_err = tb.Bootstrap_erro(1/4*(BRx[0][h,j] - BRx[1][h,j] - BRx[2][h,j] + BRx[3][h,j]), 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='blue', alpha=0.3)
       
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
    plt.grid(color='gray', linestyle='--', linewidth=1)
    plt.title(f"$R_{{odd,Re}}$ for kappa_h={kappa_h}")
    for i in range(len(tau_es)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Odd_re[h, :, i], tb.Bootstrap_erro(Odd_re_b[h, :, i, :], 1), linestyle='',
                  marker='s', ms=4)
    for j in range(cutdata, Ntau):
        y_fit = -1/4*(MRx[0][h,j] + MRx[1][h,j] - MRx[2][h,j] - MRx[3][h,j])
        y_err = tb.Bootstrap_erro(1/4*(BRx[0][h,j] + BRx[1][h,j] - BRx[2][h,j] - BRx[3][h,j]), 0)
        ax.fill_between(np.linspace(j, j+1, 10), y_fit - y_err, y_fit + y_err, color='blue', alpha=0.3)