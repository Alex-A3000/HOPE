# -*- coding: utf-8 -*-
"""
Created on Mon Nov 25 01:52:35 2024

@author: s9503
"""

import numpy as np
import Toolbox as tb
import matplotlib.pyplot as plt
import scipy.optimize as opt
import time
from multiprocessing import Pool, freeze_support
import itertools
import pickle
import warnings
warnings.filterwarnings("ignore")

class Pair:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, str(k), v)
            
def exp_fun(x,*a):
    return a[0]*np.exp(-a[1]*x) + a[2]

def con_fun(x, *a):
    return a[0]

def Fit_cov(fun, x, meandata, bootsdata, p0=[-1e-5,0.5,1e-5], maxfev=10000, bounds=[[-1,0,-1],[0,1,1]], x0=None, Method='Nelder-Mead'):
    ### bootsdata -> conf 
    # Calculate covariance matrix and its inverse
    cov_matrix = np.cov(bootsdata)
    inv_cov_matrix = np.linalg.inv(cov_matrix)
    
    # Define the chi-square function
    def chisqfun(a):
        residuals = meandata - fun(x,*a)
        return np.dot(residuals, np.dot(inv_cov_matrix, residuals.T))
    
    # Estimate initial parameters if x0 is not provided
    if x0 is None:
        #x0, _ = opt.curve_fit(fun, x, meandata, p0=np.ones(p0))
        try:
            x0, _ = opt.curve_fit(fun, x, meandata, p0=p0, sigma=cov_matrix, maxfev=maxfev, bounds=bounds)
        except RuntimeError as e:
            print(f"curve_fit: parameters not found. Error: {e}")
            x0 = np.zeros_like(p0)
    
    # Perform fitting for mean chi-square
    result = opt.minimize(chisqfun, x0, method=Method, tol=1e-14)
    red_chi_square = chisqfun(result.x) / (len(meandata) - len(x0))
    main_result = result.x
    main_chi_square = red_chi_square
    
    # Perform fitting for each bootstrapped sample
    results = []
    chi_squares = []
    for i in range(len(bootsdata[0])):
        def chisqfun(a):
            residuals = bootsdata[:, i] - fun(x,*a)
            return np.dot(residuals, np.dot(inv_cov_matrix, residuals.T))
        
        result = opt.minimize(chisqfun, x0, method=Method, tol=1e-14)
        red_chi_square = chisqfun(result.x) / (len(meandata) - len(x0))
        results.append(result.x)
        chi_squares.append(red_chi_square)                  
    return Pair(res=main_result, chi=main_chi_square, chi_aic=main_chi_square*(len(meandata) - len(x0)), boots_res=results, boots_chi=chi_squares, x0=x0 , x=x)

def Akaike_Information_Criterion(fit_result, Ncut):      
    return np.exp(-0.5 * fit_result.chi_aic - len(fit_result.x0) - Ncut)

def Find_best_fitting_AIC_subset(fun, x, meandata, bootsdata, p0=[-1e-5, 0.5, 1e-5], maxfev=10000, bounds=[[-1, 0, -1], [0, 1, 1]], num_processes=4, x0=None, Method='Nelder-Mead', max_subset_size=None):
    """
    Find the best fitting using the Akaike Information Criterion (AIC) with arbitrary data point choices.
    :param fun: The function to fit.
    :param x: The x data.
    :param meandata: Mean of the data points.
    :param bootsdata: Bootstrapped data points.
    :param p0: Initial guess for the parameters.
    :param maxfev: Maximum number of function evaluations.
    :param bounds: Bounds for the parameters.
    :param num_processes: Number of processes for parallel computation.
    :param x0: Initial parameters for fitting.
    :param Method: Optimization method.
    :param max_subset_size: Maximum size of subsets to consider for fitting.
    :return: Pair object containing best fitting results.
    """
    # Determine the number of data points
    num_points = len(x)

    # Default max subset size to the total number of points if not specified
    if max_subset_size is None:
        max_subset_size = num_points

    # Generate all combinations of data points for subsets of size len(p0)+1 to max_subset_size
    subsets_to_fit = []
    for subset_size in range(len(p0) + 1, max_subset_size + 1):
        subsets_to_fit.extend(itertools.combinations(range(num_points), subset_size))

    # Prepare ranges to fit for multiprocessing
    ranges_to_fit = [(fun, x[list(subset)], meandata[list(subset)], bootsdata[list(subset), :], p0, maxfev, bounds, x0, Method) for subset in subsets_to_fit]

    start_time = time.time()
    print("Start fitting with arbitrary subsets of data points")

    # Parallel processing using Pool
    with Pool(processes=num_processes) as pool:
        all_fit = pool.starmap(Fit_cov, ranges_to_fit)

    end_time = time.time()
    print(f"Multiprocessing execution time: {end_time - start_time} seconds")

    # Extract results and compute AIC
    all_results = [fit.res for fit in all_fit]
    all_chi_square = [fit.chi for fit in all_fit]
    all_AIC = [Akaike_Information_Criterion(fit, len(x) - len(fit.x)) for fit in all_fit]

    # Find the best fit based on AIC
    max_AIC_index = np.argmax(all_AIC)
    best_fit = all_fit[max_AIC_index]
    best_result = best_fit.res
    best_chi_square = best_fit.chi
    best_subset = subsets_to_fit[max_AIC_index]
    best_range = x[list(best_subset)]
    return Pair(max_AIC=all_AIC[max_AIC_index], best_chi=best_chi_square, best_subset=best_subset, best_range=(best_range[0], best_range[-1]),
                best_result=best_result, best_fit=best_fit, all_fit=all_fit, all_results=all_results, 
                all_chi_square=all_chi_square, all_AIC=all_AIC, all_subsets=subsets_to_fit)

def file_name(kappa_l,kappa_s,s_l,kappa_h,gamma_k,tau_e,flip_q):
    if flip_q == 0:
        q = "-pe-001-pm-10-1"
    else:
        q = "-pe-10-1-pm-001"
    return (
        "3pt_correlator-kl-"
        + kappa_l + "-ks-" 
        + kappa_s + "-" 
        + s_l 
        + "-kh-"
        + kappa_h + "-"
        + gamma_k + "-"
        + "tau_e-" + str(tau_e) + "-"
        + "ge-14-gm-13"
        + q
        + ".dat"
        )

def plot_exp(xdata,xline,data,data_b,fitting,title=''):
    fig, ax = plt.subplots(1, 1, figsize=(14, 6), dpi = 150)
    plt.title(title,fontsize = 14)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    ax.errorbar(xdata,data.real,tb.Bootstrap_erro(data_b.real,1),linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    ax.plot(xline, exp_fun(xline, fitting.res[0], fitting.res[1], fitting.res[2])
        , linestyle = '-', color = 'red', linewidth = 2
        , label='fit:\nA= %.4e +- %.4e\nB= %.4e +- %.4e\nC= %.4e +- %.4e\n$\chi^2$: %.4e' %(fitting.res[0],tb.Bootstrap_erro(np.array(fitting.boots_res)[:,0])
                                                                                      ,fitting.res[1],tb.Bootstrap_erro(np.array(fitting.boots_res)[:,1])
                                                                                      ,fitting.res[2],tb.Bootstrap_erro(np.array(fitting.boots_res)[:,2])
                                                                                      ,fitting.chi)) 
    
    plt.legend(loc = 0)
    plt.savefig("flash/" + str(time.thread_time()) + ".png")
    plt.show()
    
    
def plot_ln(xdata,xline,data,data_b,fitting,title=''):
    fig, ax = plt.subplots(1, 1, figsize=(14, 6), dpi = 150)
    plt.title(title,fontsize = 14)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    ax.errorbar(xdata,data.real,tb.Bootstrap_erro(data_b.real,1),linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    ax.plot(xline, tb.Const_fun(xline, fitting.res[0])
        , linestyle = '-', color = 'red', linewidth = 2
        , label='fit:\nA= %.4e +- %.4e\n$\chi^2$: %.4e' %(fitting.res[0],tb.Bootstrap_erro(np.array(fitting.boots_res)[:,0])
                                                                                      ,fitting.chi)) 
    
    plt.legend(loc = 0)
    plt.savefig("flash/" + str(time.thread_time()) + ".png")

def R_uv(corre,E_p,Z_p,tau_e,T):
    corre = np.array(corre)
    R = np.zeros(corre.shape)
    for tau_m in range(T):
        R[tau_e - tau_m] = 2*E_p*corre[tau_m]/(Z_p*np.exp(-E_p*(tau_e + tau_m)/2))
    return R

def HadronTensor_time_momentum(Nconf, Nb, tau_e_min, tau_e_max, tau_e_sep, GEVP_v0, Ek, Zk, kappa_l, kappa_s, kappa_h):
    Data = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Lt))
    Data_b = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Nb*Nconf,Lt))
    R = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Lt))
    R_b = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Nb*Nconf,Lt))
    V_im_odd = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
    V_im_eve = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
    V_im_b_odd = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
    V_im_b_eve = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
    V_re_odd = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
    V_re_eve = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
    V_re_b_odd = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
    V_re_b_eve = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
    for n_t, tau_e in enumerate(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)):
        gamma_k = "15"
        filenameA = [
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "l-s" + "-kh-"
            + kappa_h + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-001-pm-10-1.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "l-s" + "-kh-"
            + kappa_h + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-10-1-pm-001.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "s-l" + "-kh-"
            + kappa_h + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-001-pm-10-1.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "s-l" + "-kh-"
            + kappa_h + "-"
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
            + kappa_h + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-001-pm-10-1.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "l-s" + "-kh-"
            + kappa_h + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-10-1-pm-001.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "s-l" + "-kh-"
            + kappa_h + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-001-pm-10-1.dat"
            ,
            "3pt_correlator-kl-"
            + kappa_l + "-ks-" 
            + kappa_s + "-" + "s-l" + "-kh-"
            + kappa_h + "-"
            + gamma_k + "-"
            + "tau_e-" + str(tau_e) + "-"
            + "ge-14-gm-13"
            + "-pe-10-1-pm-001.dat"
            ]

        for n_f in range(4):
            data_15 = tb.Cut_conf(np.loadtxt(filenameA[n_f]),Lt)[:,:,1]
            data_7 = tb.Cut_conf(np.loadtxt(filenameB[n_f]),Lt)[:,:,1]
            data_f = GEVP_v0[0]*data_15 + GEVP_v0[1]*data_7
            Data[n_t,n_f,:] = np.mean(data_f,0)
            Data_b[n_t,n_f,:,:] = tb.Bootstrap(data_f,Nb,0)
            R[n_t,n_f,:] = R_uv(np.mean(data_f,0), Ek, Zk, tau_e, Lt)
            R_b[n_t,n_f,:,:] = R_uv(tb.Bootstrap(data_f,Nb,0).T, Ek, Zk, tau_e, Lt).T
            
        R_tau_p_odd =  R[n_t,0] + R[n_t,2]
        R_tau_n_odd =  - R[n_t,3] - R[n_t,1]
        R_tau_p_b_odd = R_b[n_t,0] + R_b[n_t,2]
        R_tau_n_b_odd = - R_b[n_t,3] - R_b[n_t,1]
        R_tau_sym_odd =  R_tau_p_odd + R_tau_n_odd 
        R_tau_ant_odd =  R_tau_p_odd - R_tau_n_odd
        R_tau_sym_b_odd = R_tau_p_b_odd + R_tau_n_b_odd
        R_tau_ant_b_odd = R_tau_p_b_odd - R_tau_n_b_odd
        
        R_tau_p_eve =  R[n_t,0] - R[n_t,2]
        R_tau_n_eve =  - R[n_t,3] + R[n_t,1]
        R_tau_p_b_eve = R_b[n_t,0] - R_b[n_t,2]
        R_tau_n_b_eve = - R_b[n_t,3] + R_b[n_t,1]
        R_tau_sym_eve =  R_tau_p_eve + R_tau_n_eve 
        R_tau_ant_eve =  R_tau_p_eve - R_tau_n_eve
        R_tau_sym_b_eve = R_tau_p_b_eve + R_tau_n_b_eve
        R_tau_ant_b_eve = R_tau_p_b_eve - R_tau_n_b_eve
               
        V_re_odd[n_t].append(R_tau_ant_odd)
        V_re_eve[n_t].append(R_tau_ant_eve)
        V_re_b_odd[n_t].append(R_tau_ant_b_odd)
        V_re_b_eve[n_t].append(R_tau_ant_b_eve)

        V_im_odd[n_t].append(R_tau_sym_odd)
        V_im_eve[n_t].append(R_tau_sym_eve)
        V_im_b_odd[n_t].append(R_tau_sym_b_odd)
        V_im_b_eve[n_t].append(R_tau_sym_b_eve)
        
    return [V_im_odd,V_im_eve,V_im_b_odd,V_im_b_eve,V_re_odd,V_re_eve,V_re_b_odd,V_re_b_eve,R,R_b]

if __name__=="__main__":
    freeze_support()
    Lt = 64
    Lx = 32
    af = 0.075
    beta = 5.068
    Nconf_A = 500
    Nconf_B = 300
    Ek = 0.294732
    # 0.296463 flip
    # 0.294732
    # 0.295998 g15
    # 0.293341 g7
    Zk = (1.169426e-4*2*Ek)**0.5
    # 5.946945e-5 flip
    # 1.347059e-4
    # 1.169426e-4 g15
    # 2.670378e-5 g7
    A,B = [1 ,0]
    # 0.7710, -0.6367
    ###
    kappa_l = "0.136981"
    kappa_s = "0.136409"
    #kappa_h = "0.104000"
    kappa_h = "0.115000"
    tau_e_max_A = 16
    tau_e_min_A = 8
    tau_e_max_B = 6
    tau_e_min_B = 4
    tau_e_sep = 2

    def Tensor(Nconf,Nb,tau_e_min,tau_e_max,tau_e_sep):
        Data = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Lt))
        Data_b = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Nb*Nconf,Lt))
        R = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Lt))
        R_b = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Nb*Nconf,Lt))
        V_im_odd = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
        V_im_eve = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
        V_im_b_odd = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
        V_im_b_eve = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
        V_re_odd = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
        V_re_eve = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
        V_re_b_odd = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
        V_re_b_eve = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
        n_t = -1
        for tau_e in range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep):
            n_t += 1
            gamma_k = "15"
            filenameA = [
                "3pt_correlator-kl-"
                + kappa_l + "-ks-" 
                + kappa_s + "-" + "l-s" + "-kh-"
                + kappa_h + "-"
                + gamma_k + "-"
                + "tau_e-" + str(tau_e) + "-"
                + "ge-14-gm-13"
                + "-pe-001-pm-10-1.dat"
                ,
                "3pt_correlator-kl-"
                + kappa_l + "-ks-" 
                + kappa_s + "-" + "l-s" + "-kh-"
                + kappa_h + "-"
                + gamma_k + "-"
                + "tau_e-" + str(tau_e) + "-"
                + "ge-14-gm-13"
                + "-pe-10-1-pm-001.dat"
                ,
                "3pt_correlator-kl-"
                + kappa_l + "-ks-" 
                + kappa_s + "-" + "s-l" + "-kh-"
                + kappa_h + "-"
                + gamma_k + "-"
                + "tau_e-" + str(tau_e) + "-"
                + "ge-14-gm-13"
                + "-pe-001-pm-10-1.dat"
                ,
                "3pt_correlator-kl-"
                + kappa_l + "-ks-" 
                + kappa_s + "-" + "s-l" + "-kh-"
                + kappa_h + "-"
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
                + kappa_h + "-"
                + gamma_k + "-"
                + "tau_e-" + str(tau_e) + "-"
                + "ge-14-gm-13"
                + "-pe-001-pm-10-1.dat"
                ,
                "3pt_correlator-kl-"
                + kappa_l + "-ks-" 
                + kappa_s + "-" + "l-s" + "-kh-"
                + kappa_h + "-"
                + gamma_k + "-"
                + "tau_e-" + str(tau_e) + "-"
                + "ge-14-gm-13"
                + "-pe-10-1-pm-001.dat"
                ,
                "3pt_correlator-kl-"
                + kappa_l + "-ks-" 
                + kappa_s + "-" + "s-l" + "-kh-"
                + kappa_h + "-"
                + gamma_k + "-"
                + "tau_e-" + str(tau_e) + "-"
                + "ge-14-gm-13"
                + "-pe-001-pm-10-1.dat"
                ,
                "3pt_correlator-kl-"
                + kappa_l + "-ks-" 
                + kappa_s + "-" + "s-l" + "-kh-"
                + kappa_h + "-"
                + gamma_k + "-"
                + "tau_e-" + str(tau_e) + "-"
                + "ge-14-gm-13"
                + "-pe-10-1-pm-001.dat"
                ]
    
            for n_f in range(4):
                data_15 = tb.Cut_conf(np.loadtxt(filenameA[n_f]),Lt)[:,:,1]
                data_7 = tb.Cut_conf(np.loadtxt(filenameB[n_f]),Lt)[:,:,1]
                data_f = A*data_15 + B*data_7
                Data[n_t,n_f,:] = np.mean(data_f,0)
                Data_b[n_t,n_f,:,:] = tb.Bootstrap(data_f,Nb,0)
                R[n_t,n_f,:] = R_uv(np.mean(data_f,0), Ek, Zk, tau_e, Lt)
                R_b[n_t,n_f,:,:] = R_uv(tb.Bootstrap(data_f,Nb,0).T, Ek, Zk, tau_e, Lt).T
                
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
                   
            V_re_odd[n_t].append(R_tau_ant_odd)
            V_re_eve[n_t].append(R_tau_ant_eve)
            V_re_b_odd[n_t].append(R_tau_ant_b_odd)
            V_re_b_eve[n_t].append(R_tau_ant_b_eve)
    
            V_im_odd[n_t].append(R_tau_sym_odd)
            V_im_eve[n_t].append(R_tau_sym_eve)
            V_im_b_odd[n_t].append(R_tau_sym_b_odd)
            V_im_b_eve[n_t].append(R_tau_sym_b_eve)
            
        return [V_im_odd,V_im_eve,V_im_b_odd,V_im_b_eve,V_re_odd,V_re_eve,V_re_b_odd,V_re_b_eve,R,R_b]    
    
    ###
    Data_A = Tensor(Nconf_A, 3, tau_e_min_A, tau_e_max_A, tau_e_sep)
    Data_B = Tensor(Nconf_B, 5, tau_e_min_B, tau_e_max_B, tau_e_sep)
    ###
    R = list(Data_B[8]) + list(Data_A[8])
    R_b = list(Data_B[9]) + list(Data_A[9])
    F_V_im_odd = Data_B[0] + Data_A[0]
    F_V_im_even = Data_B[1] + Data_A[1]  
    F_V_im_odd_b = Data_B[2] + Data_A[2]
    F_V_im_even_b = Data_B[3] + Data_A[3]
    F_V_re_odd = Data_B[4] + Data_A[4]
    F_V_re_even = Data_B[5] + Data_A[5]  
    F_V_re_odd_b = Data_B[6] + Data_A[6]
    F_V_re_even_b = Data_B[7] + Data_A[7]
    ###
    "fitting"
    tau = 1
    tau_e = [4,6,8,10,12,14,16]
    x = np.array(tau_e)
    Odd_im = np.zeros(len(tau_e))
    Even_im = np.zeros(len(tau_e))
    Odd_im_b = np.zeros((len(tau_e),1500))
    Even_im_b = np.zeros((len(tau_e),1500))
    Odd_re = np.zeros(len(tau_e))
    Even_re = np.zeros(len(tau_e))
    Odd_re_b = np.zeros((len(tau_e),1500))
    Even_re_b = np.zeros((len(tau_e),1500))
    for t_e in range(len(tau_e)):
        Odd_im[t_e] = F_V_im_odd[t_e][0][-tau]
        Even_im[t_e] = F_V_im_even[t_e][0][-tau]
        Odd_im_b[t_e] = F_V_im_odd_b[t_e][0][:,-tau]
        Even_im_b[t_e] = F_V_im_even_b[t_e][0][:,-tau]
        Odd_re[t_e] = -F_V_re_odd[t_e][0][-tau]
        Even_re[t_e] = -F_V_re_even[t_e][0][-tau]
        Odd_re_b[t_e] = -F_V_re_odd_b[t_e][0][:,-tau]
        Even_re_b[t_e] = -F_V_re_even_b[t_e][0][:,-tau]
    # AICfit = Find_best_fitting_AIC_subset(exp_fun, x, Even_re, Even_re_b)
    # #Odd_all_fit_exp=Find_best_fitting_AIC_subset(exp_fun, x, Odd_im, Odd_im_b)
    # #Odd_all_fit_ln =Find_best_fitting_AIC_subset(con_fun, x, Odd_im, Odd_im_b, p0=[1], bounds=[[0], [1]])
    # #Even_all_fit_exp =Find_best_fitting_AIC_subset(exp_fun, x, Even_im, Even_im_b)
    # #Even_all_fit_ln =Find_best_fitting_AIC_subset(con_fun, x, Even_im, Even_im_b, p0=[1], bounds=[[0], [1]])
    # st, ed = AICfit.best_range
    # xline = np.linspace(st, ed, 100)
    # plot_exp(x, xline, Even_re, Even_re_b, AICfit.best_fit, title='$\mathscr{F}^{-1} [ \mathrm{Re} (V^{\mu v}_{even}) ] \; \; tau =$'+str(tau))
    
    # AICfit = Find_best_fitting_AIC_subset(exp_fun, x, Odd_re, Odd_re_b)
    # st, ed = AICfit.best_range
    # xline = np.linspace(st, ed, 100)
    # plot_exp(x, xline, Odd_re, Odd_re_b, AICfit.best_fit, title='$\mathscr{F}^{-1} [ \mathrm{Re} (V^{\mu v}_{odd}) ] \; \; tau =$'+str(tau))
    
    # AICfit = Find_best_fitting_AIC_subset(exp_fun, x, Even_im, Even_im_b)
    # st, ed = AICfit.best_range
    # xline = np.linspace(st, ed, 100)
    # plot_exp(x, xline, Even_im, Even_im_b, AICfit.best_fit, title='$\mathscr{F}^{-1} [ \mathrm{Im} (V^{\mu v}_{even}) ] \; \; tau =$'+str(tau))
    
    # AICfit = Find_best_fitting_AIC_subset(exp_fun, x, Odd_im, Odd_im_b)
    # st, ed = AICfit.best_range
    # xline = np.linspace(st, ed, 100)
    # plot_exp(x, xline, Odd_im, Odd_im_b, AICfit.best_fit, title='$\mathscr{F}^{-1} [ \mathrm{Im} (V^{\mu v}_{odd}) ] \; \; tau =$'+str(tau))
    # all_list = AICfit.all_subsets
    # tau_e = [4,6,8,10,12,14,16]
    # subsets = [f'{np.array(tau_e)[list(subset)]}' for subset in all_list]  # Generate subset labels
    # aic_values = AICfit.all_AIC  # Extract AIC values from the fitting results
    # all_fit = AICfit.all_fit
    # all_results = []
    # all_chis = []
    # all_results_err = []
    # for i in range(len(subsets)):
    #     all_chis.append(all_fit[i].chi)
    #     all_results.append(all_fit[i].res[0])
    #     all_results_err.append(tb.Bootstrap_erro(np.array(all_fit[i].boots_res)[:,0]))
    
    # ###
    # plt.figure(figsize=(14, 6))

    # # Plot AIC values against subset labels
    # plt.plot(subsets, aic_values, marker='o', linestyle='-', color='blue')

    # plt.xlabel('Subsets')
    # plt.ylabel('AIC Values')
    # plt.title('AIC Values for Different Subsets')
    # plt.xticks(rotation=90)  # Rotate x-axis labels for readability
    # plt.grid(True)

    # # Add labels for better readability
    # for i, (subset, aic) in enumerate(zip(subsets, aic_values)):
    #     plt.text(subset, aic, f'{aic:.3e}', ha='center', va='bottom')

    # plt.tight_layout()
    # plt.savefig("flash/" + str(time.thread_time()) + ".png")
    # plt.show()

    # ###
    # plt.figure(figsize=(14, 6))

    # # Plot chi2 values against subset labels
    # plt.plot(subsets, all_chis, marker='o', linestyle='-', color='blue')

    # plt.xlabel('Subsets')
    # plt.ylabel('$\chi^2$ Values')
    # plt.title('$\chi^2$ Values for Different Subsets')
    # plt.xticks(rotation=90)  # Rotate x-axis labels for readability
    # plt.grid(True)

    # # Add labels for better readability
    # for i, (subset, chis) in enumerate(zip(subsets, all_chis)):
    #     plt.text(subset, chis, f'{chis:.3e}', ha='center', va='bottom')

    # plt.tight_layout()
    # plt.savefig("flash/" + str(time.thread_time()) + ".png")
    # plt.show()

    # ###
    # plt.figure(figsize=(14, 6))

    # # Plot fitting values against subset labels
    # plt.errorbar(subsets, all_results, all_results_err, marker='o', linestyle='-', color='blue')

    # plt.xlabel('Subsets')
    # plt.ylabel('Fitting result')
    # plt.title('Fitting result for Different Subsets')
    # plt.xticks(rotation=90)  # Rotate x-axis labels for readability
    # plt.grid(True)

    # # Add labels for better readability
    # for i, (subset, res) in enumerate(zip(subsets, all_results)):
    #     plt.text(subset, res, f'{res:.3e}', ha='center', va='bottom')

    # plt.tight_layout()
    # plt.savefig("flash/" + str(time.thread_time()) + ".png")
    # plt.show()
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    