# -*- coding: utf-8 -*-
"""
Created on Wed Mar 11 14:01:37 2026

@author: s9503
"""
import numpy as np
import warnings
import pickle
warnings.filterwarnings("ignore")
import function_kaon as tb

class Pair:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, str(k), v)
            
            
# fitting model
def con_fun(x, *a):
    return a[0]

def exp_fun(x,*a):
    return a[0] + a[1]*np.exp(-1*a[2]*x)

def create_3pt_name(kappa_l,kappa_s,s_l,k_h,g_k,tau_e,g_h,p_e,p_m):
    return ("correlator-kl-"
                + kappa_l + "-ks-"
                + kappa_s + "-"
                + s_l + "-kh-"
                + k_h + "-"
                + g_k + "-"
                + "tau_e-" + str(tau_e) + "-"
                + g_h
                + "-pe-"
                + str(p_e[0])
                + str(p_e[1])
                + str(p_e[2])
                + "-pm-"
                + str(p_m[0])
                + str(p_m[1])
                + str(p_m[2])+".dat")

List = [
    ["B451", 500, 0.136981, 0.136409, 64,  [10, 12, 14], 0.075, 32],
    ["B452", 400, 0.137045, 0.136378, 64,  [10, 12, 14, 16], 0.075, 32],
    ["N450", 280, 0.137099, 0.136353, 128, [10, 12, 14, 16], 0.075, 48],
    ["N304", 420, 0.137079, 0.136665, 128, [15, 18, 21, 24], 0.049, 48],
    ["N305", 250, 0.137025, 0.136676, 128, [15, 18, 21, 24], 0.049, 48],
]
fminv_to_GEV = 1/5.068
i = 0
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
# load the fitting result
dir = "kaon_result/"
name = conf_name + "GEVP_OP_fitting_result.pickle"

with open(dir + name, 'rb') as f:
    fitting_result = pickle.load(f)

eigenvectors = fitting_result["eigenvector"]
OPfitting_exponential = fitting_result["exponential"]
#define the directory of input data
three_pt_dir = conf_name + "/"
kappa_hs = ["0.115000","0.124500"]
#kappa_hs = ["0.104000"]
tau_es = List[i][5]
R_im_odd, R_re_odd, R_im_eve, R_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
MR_im_odd, MR_re_odd, MR_im_eve, MR_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
BR_im_odd, BR_re_odd, BR_im_eve, BR_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
Odd_im, Even_im, Odd_re, Even_re = [np.zeros((len(kappa_hs), Ntau, len(tau_es))) for _ in range(4)]
Odd_im_b, Even_im_b, Odd_re_b, Even_re_b = [np.zeros((len(kappa_hs), Ntau, len(tau_es), 4*Nconf)) for _ in range(4)]
aR = np.zeros((len(kappa_hs), Ntau, len(tau_es), 4))
aR_b = np.zeros((len(kappa_hs), Ntau, len(tau_es), 4, 4*Nconf))
two_pt_fitting_result = fitting_result
for i, kappa_h in enumerate(kappa_hs):
    R = np.zeros((len(tau_es), 4, Lt))
    R_b = np.zeros((len(tau_es), 4, 4*Nconf, Lt))
    (R_im_odd, R_re_odd, R_im_even, R_re_even) = ([[] for i in range(len(tau_es))] for j in range(4))
    (R_im_odd_b, R_re_odd_b, R_im_even_b, R_re_even_b) = ([[] for i in range(len(tau_es))] for j in range(4))
    eigenvectors = two_pt_fitting_result["eigenvector"]
    OPfitting_exponential = two_pt_fitting_result["exponential"]
    (A, B) = eigenvectors[1]
    Ek = OPfitting_exponential[1].best_fit.res[0]
    Zk = (OPfitting_exponential[1].best_fit.res[1] *2 *Ek)**0.5
    dir_3pt = three_pt_dir
    conf_name = dir_3pt.rstrip("/")
    for n_t, tau_e in enumerate(tau_es):
        g_k = "15"
        filename15 = [
            "3pt_" + create_3pt_name(kappa_l, kappa_s,"l-s", kappa_h, g_k, tau_e, "ge-14-gm-13", (0,0,1), (1,0,-1)),
            "3pt_" + create_3pt_name(kappa_l, kappa_s,"l-s", kappa_h, g_k, tau_e, "ge-14-gm-13", (1,0,-1), (0,0,1)),
            "3pt_" + create_3pt_name(kappa_l, kappa_s,"s-l", kappa_h, g_k, tau_e, "ge-14-gm-13", (0,0,1), (1,0,-1)),
            "3pt_" + create_3pt_name(kappa_l, kappa_s,"s-l", kappa_h, g_k, tau_e, "ge-14-gm-13", (1,0,-1), (0,0,1)),
            ]
        g_k = "7"
        filename7 = [
            "3pt_" + create_3pt_name(kappa_l, kappa_s,"l-s", kappa_h, g_k, tau_e, "ge-14-gm-13", (0,0,1), (1,0,-1)),
            "3pt_" + create_3pt_name(kappa_l, kappa_s,"l-s", kappa_h, g_k, tau_e, "ge-14-gm-13", (1,0,-1), (0,0,1)),
            "3pt_" + create_3pt_name(kappa_l, kappa_s,"s-l", kappa_h, g_k, tau_e, "ge-14-gm-13", (0,0,1), (1,0,-1)),
            "3pt_" + create_3pt_name(kappa_l, kappa_s,"s-l", kappa_h, g_k, tau_e, "ge-14-gm-13", (1,0,-1), (0,0,1)),
            ]
        for n_f in range(4):
            data_15 = tb.Cut_conf(np.loadtxt(dir_3pt + filename15[n_f]), Lt)[:,:,1]
            data_7  = tb. Cut_conf(np.loadtxt(dir_3pt + filename7[n_f]), Lt)[:,:,1]
            data_f = abs(A)*data_7 + abs(B)*data_15 
            R[n_t,n_f,:] = tb.R_uv(np.mean(data_f,0), Ek, Zk, tau_e, Lt)
            R_b[n_t,n_f,:,:] = tb.R_uv(tb.Bootstrap(data_f, 4, 0).T, Ek, Zk, tau_e, Lt).T
        
        R_tau_p_odd = 1/2*(R[n_t,0] - R[n_t,2])
        R_tau_n_odd =  1/2*(- R[n_t,3] + R[n_t,1])
        R_tau_p_b_odd = 1/2*(R_b[n_t,0] - R_b[n_t,2])
        R_tau_n_b_odd = 1/2*( - R_b[n_t,3] + R_b[n_t,1])
        R_tau_sym_odd =  1/2*(R_tau_p_odd + R_tau_n_odd) 
        R_tau_ant_odd =  1/2*(R_tau_p_odd - R_tau_n_odd)
        R_tau_sym_b_odd = 1/2*(R_tau_p_b_odd + R_tau_n_b_odd)
        R_tau_ant_b_odd = 1/2*(R_tau_p_b_odd - R_tau_n_b_odd)
        
        R_tau_p_eve =  1/2*(R[n_t,0] + R[n_t,2])
        R_tau_n_eve =  1/2*(- R[n_t,3] - R[n_t,1])
        R_tau_p_b_eve = 1/2*(R_b[n_t,0] + R_b[n_t,2])
        R_tau_n_b_eve = 1/2*(- R_b[n_t,3] - R_b[n_t,1])
        R_tau_sym_eve =  1/2*(R_tau_p_eve + R_tau_n_eve) 
        R_tau_ant_eve =  1/2*(R_tau_p_eve - R_tau_n_eve)
        R_tau_sym_b_eve = 1/2*(R_tau_p_b_eve + R_tau_n_b_eve)
        R_tau_ant_b_eve = 1/2*(R_tau_p_b_eve - R_tau_n_b_eve)
               
        R_re_odd [n_t].append(R_tau_ant_odd)
        R_re_even[n_t].append(R_tau_ant_eve)
        R_re_odd_b [n_t].append(R_tau_ant_b_odd)
        R_re_even_b[n_t].append(R_tau_ant_b_eve)

        R_im_odd [n_t].append(R_tau_sym_odd)
        R_im_even[n_t].append(R_tau_sym_eve)
        R_im_odd_b [n_t].append(R_tau_sym_b_odd)
        R_im_even_b[n_t].append(R_tau_sym_b_eve)
        three_pt_data = Pair(im_odd=R_im_odd, im_even=R_im_even, re_odd=R_re_odd, re_even=R_re_even,
                    im_odd_b=R_im_odd_b, im_even_b=R_im_even_b, re_odd_b=R_re_odd_b, re_even_b=R_re_even_b
                    ,R=R,R_b=R_b)
        
        for tau in range(Ntau):
            for t_e in range(len(tau_es)):
                aR[i][tau][t_e] = 1*three_pt_data.R[t_e,:,-tau]
                aR_b[i][tau][t_e] = 1*three_pt_data.R_b[t_e,:,:,-tau]
                #flip the sign (according to the results of Excited state analysis)
                Odd_im[i][tau][t_e] = 1*three_pt_data.im_odd[t_e][0][-tau]
                Even_im[i][tau][t_e] = 1*three_pt_data.im_even[t_e][0][-tau]
                Odd_im_b[i][tau][t_e] = 1*three_pt_data.im_odd_b[t_e][0][:,-tau]
                Even_im_b[i][tau][t_e] = 1*three_pt_data.im_even_b[t_e][0][:,-tau]
                Odd_re[i][tau][t_e] = -1*three_pt_data.re_odd[t_e][0][-tau]
                Even_re[i][tau][t_e] = -1*three_pt_data.re_even[t_e][0][-tau]
                Odd_re_b[i][tau][t_e] = -1*three_pt_data.re_odd_b[t_e][0][:,-tau]
                Even_re_b[i][tau][t_e] = -1*three_pt_data.re_even_b[t_e][0][:,-tau]
            if tau >= 0:
                R_re_odd[i][tau] = tb.Fit_cov_AIC(con_fun, np.array(tau_es)[:], Odd_re[i][tau][:], Odd_re_b[i][tau][:][:], bounds=bounds, p0=p0)
                R_re_eve[i][tau] = tb.Fit_cov_AIC(con_fun, np.array(tau_es)[:], Even_re[i][tau][:], Even_re_b[i][tau][:][:], bounds=bounds, p0=p0)
                R_im_odd[i][tau] = tb.Fit_cov_AIC(con_fun, np.array(tau_es)[:], Odd_im[i][tau][:], Odd_im_b[i][tau][:][:], bounds=bounds, p0=p0)
                R_im_eve[i][tau] = tb.Fit_cov_AIC(con_fun, np.array(tau_es)[:], Even_im[i][tau][:], Even_im_b[i][tau][:][:], bounds=bounds, p0=p0)

                MR_re_odd[i][tau] = R_re_odd[i][tau].res[0]
                MR_re_eve[i][tau] = R_re_eve[i][tau].res[0]
                MR_im_odd[i][tau] = R_im_odd[i][tau].res[0]
                MR_im_eve[i][tau] = R_im_eve[i][tau].res[0]
                
                BR_re_odd[i][tau] = np.array(R_re_odd[i][tau].boots_res)[:,0]
                BR_re_eve[i][tau] = np.array(R_re_eve[i][tau].boots_res)[:,0]
                BR_im_odd[i][tau] = np.array(R_im_odd[i][tau].boots_res)[:,0]
                BR_im_eve[i][tau] = np.array(R_im_eve[i][tau].boots_res)[:,0]
#%%
"""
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
"""