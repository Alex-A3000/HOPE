# -*- coding: utf-8 -*-
"""
Created on Mon Dec  9 19:02:37 2024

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
    return a[0] + a[1]*np.exp(-a[2]*x)

def con_fun(x, *a):
    return a[0]

def R_even_im_fun(t, *a):
    Ek = 0.294732
    A = a[0]
    Ephi = a[1] # mphi**2 - q**2
    chi2 = a[2]
    chi4 = a[3]
    C0 = (A/2/Ephi)*np.exp(-Ephi*t)
    C1 = 0.5**2 /(8*Ephi**4) * (3*Ephi*abs(t) + (Ephi*t)**2 +3) - Ek**2 /(8*Ephi**2) * (Ephi*abs(t) - (Ephi*t)**2 + 1)
    C2 = 0.5**4 /384 /Ephi**8 *((Ephi*t)**4 + 5*Ephi*abs(t)*(2*(Ephi)**2 + 21) + 45*(Ephi*t)**2 + 105)
    C3 = -6 *Ek**2 *0.5**2 /384 /Ephi**6 *(-2*(Ephi*abs(t))**3 + 15*Ephi*abs(t) - (Ephi*t)**4 + 3*(Ephi*t)**2 + 15)
    C4 = Ek**4 /384 /Ephi**4 *(-6*(Ephi*abs(t))**3 + 9*Ephi*abs(t) + (Ephi*t)**4 - 3*(Ephi*t)**2 + 9)
    return C0*(1 + C1*chi2 + (C2 + C3 + C4)*chi4)

def R_even_im_fun_B(t, *a):
    Ek = 0.294732
    A = a[0]
    Ephi = a[1] # mphi**2 - q**2
    chi2 = a[2]
    
    C0 = (A/2/Ephi)*np.exp(-Ephi*t)
    C1 = 0.5**2 /(8*Ephi**4) * (3*Ephi*abs(t) + (Ephi*t)**2 +3) - Ek**2 /(8*Ephi**2) * (Ephi*abs(t) - (Ephi*t)**2 + 1)
    
    return C0*(1 + C1*chi2 )

def R_even_re_fun(t, *a):
    Ek = 0.294732
    A = a[0]
    Ephi = a[1] # mphi**2 - q**2
    chi2 = a[2]
    chi4 = a[3]
    C0 = (A/2/Ephi)*np.exp(-Ephi*t)
    C2 = 2*t *Ek *0.5 /8 /Ephi**2 *(abs(t)*Ephi + 1)
    C3 = 4*t *Ek *0.5**2 /384 /Ephi**6 *(6*(Ephi*t)**2 + 15 + np.sign(t)*(Ephi*t)**3 + 15*np.sign(t)*Ephi*t)
    C4 = 4*t *Ek**3 *0.5 /384 /Ephi**4 *((Ephi*abs(t))**3 - 9*Ephi*abs(t) - 2*(Ephi*t)**2 - 9)
    return C0*(C2*chi2 + (C3 + C4)*chi4)

def Fit_cov(fun, x, meandata, bootsdata, p0=[1e-5], maxfev=10000, bounds=[[-1],[1]], x0=None, Method='Nelder-Mead'):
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

def Find_best_fitting_AIC_subset(fun, x, meandata, bootsdata, p0=[1e-5], maxfev=10000, bounds=[[-1], [1]], num_processes=8, x0=None, Method='Nelder-Mead', max_subset_size=None):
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

def Find_best_fitting_AIC_range(fun, x, meandata, bootsdata, p0=[1e-5], maxfev=100000, bounds=[[-1], [1]], num_processes=8, x0=None, Method='Nelder-Mead', min_subset_size=None):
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
    if min_subset_size is None:
        min_subset_size = len(p0) + 1

    # Generate all combinations of data points for subsets of size len(p0)+1 to max_subset_size
    subsets_to_fit = []

    # for start in range(0, num_points - min_subset_size + 1):
    #     for end in range(start + min_subset_size - 1, num_points):
    #         subsets_to_fit.append(range(start, end + 1))

    for start in range(0, num_points - min_subset_size + 1):
        subsets_to_fit.append(range(start, num_points))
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

def R_uv(corre,E_p,Z_p,tau_e,T):
    corre = np.array(corre)
    R = np.zeros(corre.shape)
    for tau_m in range(T):
        R[tau_e - tau_m] = 2*E_p*corre[tau_m]/(Z_p*np.exp(-E_p*(tau_e + tau_m)/2))
    return R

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
    Zk = (1.347059e-4*2*Ek)**0.5
    # 5.946945e-5 flip
    # 1.347059e-4
    # 1.169426e-4 g15
    # 2.670378e-5 g7
    A,B = [0.7710, 0.6367]
    # 0.7710, -0.6367
    ###
    kappa_l = "0.136981"
    kappa_s = "0.136409"
    #kappa_h = "0.104000"
    kappa_h = "0.115000"
    #kappa_h = "0.124500"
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
    Ntau = 10
    
    R_im_odd = np.zeros(Ntau).tolist()
    R_re_odd = np.zeros(Ntau).tolist()
    R_im_eve = np.zeros(Ntau).tolist()
    R_re_eve = np.zeros(Ntau).tolist()
    
    MR_im_odd = np.zeros(Ntau).tolist()
    MR_re_odd = np.zeros(Ntau).tolist()
    MR_im_eve = np.zeros(Ntau).tolist()
    MR_re_eve = np.zeros(Ntau).tolist()
    
    BR_im_odd = np.zeros(Ntau).tolist()
    BR_re_odd = np.zeros(Ntau).tolist()
    BR_im_eve = np.zeros(Ntau).tolist()
    BR_re_eve = np.zeros(Ntau).tolist()
    
    AR_im_odd = np.zeros(Ntau).tolist()
    AR_re_odd = np.zeros(Ntau).tolist()
    AR_im_eve = np.zeros(Ntau).tolist()
    AR_re_eve = np.zeros(Ntau).tolist()
    
    AMR_im_odd = np.zeros(Ntau).tolist()
    AMR_re_odd = np.zeros(Ntau).tolist()
    AMR_im_eve = np.zeros(Ntau).tolist()
    AMR_re_eve = np.zeros(Ntau).tolist()
    
    ABR_im_odd = np.zeros(Ntau).tolist()
    ABR_re_odd = np.zeros(Ntau).tolist()
    ABR_im_eve = np.zeros(Ntau).tolist()
    ABR_re_eve = np.zeros(Ntau).tolist()
    
    ER_im_odd = np.zeros(Ntau).tolist()
    ER_re_odd = np.zeros(Ntau).tolist()
    ER_im_eve = np.zeros(Ntau).tolist()
    ER_re_eve = np.zeros(Ntau).tolist()
    
    EMR_im_odd = np.zeros(Ntau).tolist()
    EMR_re_odd = np.zeros(Ntau).tolist()
    EMR_im_eve = np.zeros(Ntau).tolist()
    EMR_re_eve = np.zeros(Ntau).tolist()
    
    EBR_im_odd = np.zeros(Ntau).tolist()
    EBR_re_odd = np.zeros(Ntau).tolist()
    EBR_im_eve = np.zeros(Ntau).tolist()
    EBR_re_eve = np.zeros(Ntau).tolist()
    
    tau_e = [4,6,8,10,12,14,16]
    alist = [3, 4, 5, 6]
    x = np.array(tau_e)
    
    Odd_im = np.zeros((Ntau,len(tau_e)))
    Even_im = np.zeros((Ntau,len(tau_e)))
    Odd_im_b = np.zeros((Ntau, len(tau_e),1500))
    Even_im_b = np.zeros((Ntau, len(tau_e),1500))
    Odd_re = np.zeros((Ntau,len(tau_e)))
    Even_re = np.zeros((Ntau,len(tau_e)))
    Odd_re_b = np.zeros((Ntau, len(tau_e),1500))
    Even_re_b = np.zeros((Ntau, len(tau_e),1500))
    for tau in range(Ntau):
        for t_e in range(len(tau_e)):
            Odd_im[tau,t_e] = F_V_im_odd[t_e][0][-tau]
            Even_im[tau,t_e] = F_V_im_even[t_e][0][-tau]
            Odd_im_b[tau,t_e] = F_V_im_odd_b[t_e][0][:,-tau]
            Even_im_b[tau,t_e] = F_V_im_even_b[t_e][0][:,-tau]
            Odd_re[tau,t_e] = -F_V_re_odd[t_e][0][-tau]
            Even_re[tau,t_e] = -F_V_re_even[t_e][0][-tau]
            Odd_re_b[tau,t_e] = -F_V_re_odd_b[t_e][0][:,-tau]
            Even_re_b[tau,t_e] = -F_V_re_even_b[t_e][0][:,-tau]
        R_re_odd[tau] = Fit_cov(con_fun, x[alist], Odd_re[tau,alist], Odd_re_b[tau,alist,:])
        R_re_eve[tau] = Fit_cov(con_fun, x[alist], Even_re[tau,alist], Even_re_b[tau,alist,:])
        R_im_odd[tau] = Fit_cov(con_fun, x[alist], Odd_im[tau,alist], Odd_im_b[tau,alist,:])
        R_im_eve[tau] = Fit_cov(con_fun, x[alist], Even_im[tau,alist], Even_im_b[tau,alist,:])
        
        AR_re_odd[tau] = Find_best_fitting_AIC_range(con_fun, x, Odd_re[tau,:], Odd_re_b[tau,:,:])
        AR_re_eve[tau] = Find_best_fitting_AIC_range(con_fun, x, Even_re[tau,:], Even_re_b[tau,:,:])
        AR_im_odd[tau] = Find_best_fitting_AIC_range(con_fun, x, Odd_im[tau,:], Odd_im_b[tau,:,:])
        AR_im_eve[tau] = Find_best_fitting_AIC_range(con_fun, x, Even_im[tau,:], Even_im_b[tau,:,:])
    
        ER_re_odd[tau] = Find_best_fitting_AIC_range(exp_fun, x, Odd_re[tau,:], Odd_re_b[tau,:,:],p0=[1e-5, -1e-5, 0.5],bounds=[[-1, -1, 0], [1, 0, 1]])
        ER_re_eve[tau] = Find_best_fitting_AIC_range(exp_fun, x, Even_re[tau,:], Even_re_b[tau,:,:],p0=[1e-5, -1e-5, 0.5],bounds=[[-1, -1, 0], [1, 0, 1]])
        ER_im_odd[tau] = Find_best_fitting_AIC_range(exp_fun, x, Odd_im[tau,:], Odd_im_b[tau,:,:],p0=[1e-5, -1e-5, 0.5],bounds=[[-1, -1, 0], [1, 0, 1]])
        ER_im_eve[tau] = Find_best_fitting_AIC_range(exp_fun, x, Even_im[tau,:], Even_im_b[tau,:,:],p0=[1e-5, -1e-5, 0.5],bounds=[[-1, -1, 0], [1, 0, 1]])
    for tau in range(Ntau):
        MR_re_odd[tau] = R_re_odd[tau].res[0]
        MR_re_eve[tau] = R_re_eve[tau].res[0]
        MR_im_odd[tau] = R_im_odd[tau].res[0]
        MR_im_eve[tau] = R_im_eve[tau].res[0]
        
        AMR_re_odd[tau] = AR_re_odd[tau].best_fit.res[0]
        AMR_re_eve[tau] = AR_re_eve[tau].best_fit.res[0]
        AMR_im_odd[tau] = AR_im_odd[tau].best_fit.res[0]
        AMR_im_eve[tau] = AR_im_eve[tau].best_fit.res[0]
        
        EMR_re_odd[tau] = ER_re_odd[tau].best_fit.res[0]
        EMR_re_eve[tau] = ER_re_eve[tau].best_fit.res[0]
        EMR_im_odd[tau] = ER_im_odd[tau].best_fit.res[0]
        EMR_im_eve[tau] = ER_im_eve[tau].best_fit.res[0]
    
    for tau in range(Ntau):
        BR_re_odd[tau] = np.array(R_re_odd[tau].boots_res)[:,0]
        BR_re_eve[tau] = np.array(R_re_eve[tau].boots_res)[:,0]
        BR_im_odd[tau] = np.array(R_im_odd[tau].boots_res)[:,0]
        BR_im_eve[tau] = np.array(R_im_eve[tau].boots_res)[:,0]
        
        ABR_re_odd[tau] = np.array(AR_re_odd[tau].best_fit.boots_res)[:,0]
        ABR_re_eve[tau] = np.array(AR_re_eve[tau].best_fit.boots_res)[:,0]
        ABR_im_odd[tau] = np.array(AR_im_odd[tau].best_fit.boots_res)[:,0]
        ABR_im_eve[tau] = np.array(AR_im_eve[tau].best_fit.boots_res)[:,0]
        
        EBR_re_odd[tau] = np.array(ER_re_odd[tau].best_fit.boots_res)[:,0]
        EBR_re_eve[tau] = np.array(ER_re_eve[tau].best_fit.boots_res)[:,0]
        EBR_im_odd[tau] = np.array(ER_im_odd[tau].best_fit.boots_res)[:,0]
        EBR_im_eve[tau] = np.array(ER_im_eve[tau].best_fit.boots_res)[:,0]
    
    # tb.Plot(Even_im.T,tb.Bootstrap_erro(Even_im_b,2).T,xshift=0.5,Title="im_even")
    # tb.Plot(Even_re.T,tb.Bootstrap_erro(Even_re_b,2).T,xshift=0.5,Title="re_even")
    # tb.Plot(Odd_im.T,tb.Bootstrap_erro(Odd_im_b,2).T,xshift=0.5,Title="im_odd")
    # tb.Plot(Odd_re.T,tb.Bootstrap_erro(Odd_re_b,2).T,xshift=0.5,Title="re_odd")
    # tb.Plot(MR_im_odd,tb.Bootstrap_erro(BR_im_odd,1),Title="im_odd " + str(2*np.array(alist) + 4))
    # tb.Plot(MR_re_odd,tb.Bootstrap_erro(BR_re_odd,1),Title="re_odd " + str(2*np.array(alist) + 4))
    # tb.Plot(MR_re_eve,tb.Bootstrap_erro(BR_re_eve,1),Title="re_even "+ str(2*np.array(alist) + 4))
    # tb.Plot(MR_im_eve,tb.Bootstrap_erro(BR_im_eve,1),Title="im_even "+ str(2*np.array(alist) + 4))
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{even,Im}$")
    for i in range(len(tau_e)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Even_im[:,i], tb.Bootstrap_erro(Even_im_b[:,i,:],1), linestyle = ''
              , marker = 's', ms = 4)
    for j in range(Ntau):
        y_fit = MR_im_eve[j]
        y_err = tb.Bootstrap_erro(BR_im_eve,1)[j]
        ax.fill_between(np.linspace(j,j+1,10), y_fit - y_err, y_fit + y_err, color='red' ,alpha=0.3)
        y_fit2 = AMR_im_eve[j]
        y_err2 = tb.Bootstrap_erro(ABR_im_eve,1)[j]
        ax.fill_between(np.linspace(j,j+1,10), y_fit2 - y_err2, y_fit2 + y_err2, color='blue' ,alpha=0.3)
        # y_fit3 = EMR_im_eve[j]
        # y_err3 = tb.Bootstrap_erro(EBR_im_eve,1)[j]
        # ax.fill_between(np.linspace(j,j+1,10), y_fit3 - y_err3, y_fit3 + y_err3, color='green' ,alpha=0.3)
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{even,Re}$")
    for i in range(len(tau_e)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Even_re[:,i], tb.Bootstrap_erro(Even_re_b[:,i,:],1), linestyle = ''
              , marker = 's', ms = 4)
    for j in range(Ntau):
        y_fit = MR_re_eve[j]
        y_err = tb.Bootstrap_erro(BR_re_eve,1)[j]
        ax.fill_between(np.linspace(j,j+1,10), y_fit - y_err, y_fit + y_err, color='red' ,alpha=0.3)
        y_fit2 = AMR_re_eve[j]
        y_err2 = tb.Bootstrap_erro(ABR_re_eve,1)[j]
        ax.fill_between(np.linspace(j,j+1,10), y_fit2 - y_err2, y_fit2 + y_err2, color='blue' ,alpha=0.3)
        # y_fit3 = EMR_re_eve[j]
        # y_err3 = tb.Bootstrap_erro(EBR_re_eve,1)[j]
        # ax.fill_between(np.linspace(j,j+1,10), y_fit3 - y_err3, y_fit3 + y_err3, color='green' ,alpha=0.3)
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{odd,Im}$")
    for i in range(len(tau_e)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Odd_im[:,i], tb.Bootstrap_erro(Odd_im_b[:,i,:],1), linestyle = ''
              , marker = 's', ms = 4)
    for j in range(Ntau):
        y_fit = MR_im_odd[j]
        y_err = tb.Bootstrap_erro(BR_im_odd,1)[j]
        ax.fill_between(np.linspace(j,j+1,10), y_fit - y_err, y_fit + y_err, color='red' ,alpha=0.3)
        y_fit2 = AMR_im_odd[j]
        y_err2 = tb.Bootstrap_erro(ABR_im_odd,1)[j]
        ax.fill_between(np.linspace(j,j+1,10), y_fit2 - y_err2, y_fit2 + y_err2, color='blue' ,alpha=0.3)
        # y_fit3 = EMR_im_odd[j]
        # y_err3 = tb.Bootstrap_erro(EBR_im_odd,1)[j]
        # ax.fill_between(np.linspace(j,j+1,10), y_fit3 - y_err3, y_fit3 + y_err3, color='green' ,alpha=0.3)
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{odd,Re}$")
    for i in range(len(tau_e)):        
        ax.errorbar(np.array(range(Ntau)) + 0.1*i, Odd_re[:,i], tb.Bootstrap_erro(Odd_re_b[:,i,:],1), linestyle = ''
              , marker = 's', ms = 4)
    for j in range(Ntau):
        y_fit = MR_re_odd[j]
        y_err = tb.Bootstrap_erro(BR_re_odd,1)[j]
        ax.fill_between(np.linspace(j,j+1,10), y_fit - y_err, y_fit + y_err, color='red' ,alpha=0.3)
        y_fit2 = AMR_re_odd[j]
        y_err2 = tb.Bootstrap_erro(ABR_re_odd,1)[j]
        ax.fill_between(np.linspace(j,j+1,10), y_fit2 - y_err2, y_fit2 + y_err2, color='blue' ,alpha=0.3)
        y_fit3 = EMR_re_odd[j]
        y_err3 = tb.Bootstrap_erro(EBR_re_odd,1)[j]
        ax.fill_between(np.linspace(j,j+1,10), y_fit3 - y_err3, y_fit3 + y_err3, color='green' ,alpha=0.3)
    
    # cutdata = 3
    # x0,_ = opt.curve_fit(R_even_im_fun, np.array(range(10))[cutdata:], MR_im_eve[cutdata:], sigma=np.cov(np.array(BR_im_eve)[cutdata:]), maxfev=100000, p0 = [1.0,1.0,1.0,1.0])
    # Nexp = R_even_im_fun(np.array(range(10))[cutdata:], *x0)
    # r =  MR_im_eve[cutdata:] - Nexp
    # chisq = np.dot(r, np.dot(np.linalg.inv(np.cov(BR_im_eve[cutdata:])), r.T))/3
    # print(chisq)
    # fig, ax = plt.subplots(1, 1, figsize=(14, 6), dpi = 150)
    # ax.plot(np.array(range(10))[cutdata:], R_even_im_fun(np.array(range(10))[cutdata:], *x0), 'r-',
    #      label='fit: a=%5.3f, b=%5.3f, c=%5.3f, d=%5.3f' % tuple(x0))
    # ax.errorbar(np.array(range(10))[cutdata:], MR_im_eve[cutdata:], tb.Bootstrap_erro(BR_im_eve,1)[cutdata:], linestyle = '', color = 'blue'
    #           , marker = 's', ms = 2, label = 'data')
    # plt.legend(loc = 0)
    
    # x0,_ = opt.curve_fit(R_even_re_fun, np.array(range(10))[cutdata:], MR_re_eve[cutdata:], sigma=np.cov(np.array(BR_im_eve)[cutdata:]), maxfev=100000, p0 = [1.0,1.0,1.0,1.0])
    # Nexp = R_even_re_fun(np.array(range(10))[cutdata:], *x0)
    # r =  MR_re_eve[cutdata:] - Nexp
    # chisq = np.dot(r, np.dot(np.linalg.inv(np.cov(BR_re_eve[cutdata:])), r.T))/3
    # fig, ax = plt.subplots(1, 1, figsize=(14, 6), dpi = 150)
    # ax.plot(np.array(range(10))[cutdata:], R_even_re_fun(np.array(range(10))[cutdata:], *x0), 'r-',
    #      label='fit: a=%5.3f, b=%5.3f, c=%5.3f, d=%5.3f' % tuple(x0))
    # ax.errorbar(np.array(range(10))[cutdata:], MR_re_eve[cutdata:], tb.Bootstrap_erro(BR_re_eve,1)[cutdata:], linestyle = '', color = 'blue'
    #           , marker = 's', ms = 2, label = 'data')
    # plt.legend(loc = 0)
    
    """
    cutdata = 5
    
    q3 = 1 * 2 *np.pi /32
    Ek = 0.294732
    qsquare = 1.25 * 2 *np.pi /32 * 2 *np.pi /32
    pq = 0.5 * 2 *np.pi /32 * 2 *np.pi /32
    
    def R_even_im_fun_tree(t, *a):
        A = a[0] * 2 * Ek * q3
        #Ephi = (a[1]**2 - qsquare)**0.5# Epsi**2 = mphi**2 - q**2
        Ephi = a[1]
        C0 = (A/2/Ephi)*np.exp(-Ephi*t)
        return C0
    
    fit_even_im = Fit_cov(R_even_im_fun_tree, np.array(range(Ntau))[cutdata:], np.array(MR_im_eve[cutdata:]), np.array(BR_im_eve)[cutdata:], maxfev=100000, p0 = [1.0,1.0], bounds= [[-100,-100],[100,100]])
    Ephi = fit_even_im.res[1]
    Fk = fit_even_im.res[0]

    def R_even_re_fun_tree(t, *a):
        A = Fk * 2 * Ek * q3
        chi2 = a[0]
        C0 = (A/2/Ephi)*np.exp(-Ephi*t)
        C2 = 2*t*Ek*pq /8 /Ephi**2 *(abs(t)*Ephi + 1)
        return C0*(C2*chi2)

    def R_odd_im_fun_tree(t, *a):
        A = Fk * 2 * Ek * q3
        chi = a[0]
        C = (A/4/Ephi)*np.exp(-Ephi*t)
        C1 = pq / Ephi**2 * (1 + Ephi *t)
        return C*(C1*chi)

    def R_odd_re_fun_tree(t, *a):
        A = Fk * 2 * Ek * q3
        chi = a[0]
        C = (A/4/Ephi)*np.exp(-Ephi*t)
        C1 = Ek * t
        return C*(C1*chi)
    
    fit_even_re = Fit_cov(R_even_re_fun_tree, np.array(range(Ntau))[cutdata:], np.array(MR_re_eve[cutdata:]), np.array(BR_re_eve)[cutdata:], maxfev=100000, p0 = [1.0], bounds= [[-100],[100]])
    fit_odd_im = Fit_cov(R_odd_im_fun_tree, np.array(range(Ntau))[cutdata:], np.array(MR_im_odd[cutdata:]), np.array(BR_im_odd)[cutdata:], maxfev=100000, p0 = [1.0], bounds= [[-100],[100]])
    fit_odd_re = Fit_cov(R_odd_re_fun_tree, np.array(range(Ntau))[cutdata:], np.array(MR_re_odd[cutdata:]), np.array(BR_re_odd)[cutdata:], maxfev=100000, p0 = [1.0], bounds= [[-100],[100]])
    af = 0.075
    beta = 5.068
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{even,Im}$")
    ax.plot(np.array(range(Ntau))[cutdata:], R_even_im_fun_tree(np.array(range(Ntau))[cutdata:], *fit_even_im.res), 'r-',
         label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\chi^2$: %4f' %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                      ,(fit_even_im.res[1]**2 + qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 + qsquare)**0.5/af/beta)
                                                                                      ,fit_even_im.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_im_eve[cutdata:], tb.Bootstrap_erro(BR_im_eve,1)[cutdata:], linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("flash/" + str(time.thread_time()) + ".png")
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{even,Re}$")
    ax.plot(np.array(range(Ntau))[cutdata:], R_even_re_fun_tree(np.array(range(Ntau))[cutdata:], *fit_even_re.res), 'r-',
         label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\phi^2$=%4f +- %4f \n$\chi^2$: %4f' 
                                                                                     %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                      ,(fit_even_im.res[1]**2 + qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 + qsquare)**0.5/af/beta)
                                                                                      ,fit_even_re.res[0],tb.Bootstrap_erro(np.array(fit_even_re.boots_res)[:,0])
                                                                                      ,fit_even_re.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_re_eve[cutdata:], tb.Bootstrap_erro(BR_re_eve,1)[cutdata:], linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("flash/" + str(time.thread_time()) + ".png")
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{odd,Im}$")
    ax.plot(np.array(range(Ntau))[cutdata:], R_odd_im_fun_tree(np.array(range(Ntau))[cutdata:], *fit_odd_im.res), 'r-',
         label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\phi$=%4f +- %4f \n$\chi^2$: %4f' 
                                                                                     %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                      ,(fit_even_im.res[1]**2 + qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 + qsquare)**0.5/af/beta)
                                                                                      ,fit_odd_im.res[0],tb.Bootstrap_erro(np.array(fit_odd_im.boots_res)[:,0])
                                                                                      ,fit_odd_im.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_im_odd[cutdata:], tb.Bootstrap_erro(BR_im_odd,1)[cutdata:], linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("flash/" + str(time.thread_time()) + ".png")
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{odd,Re}$")
    ax.plot(np.array(range(Ntau))[cutdata:], R_odd_re_fun_tree(np.array(range(Ntau))[cutdata:], *fit_odd_re.res), 'r-',
         label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\phi$=%4f +- %4f \n$\chi^2$: %4f' 
                                                                                     %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                      ,(fit_even_im.res[1]**2 + qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 + qsquare)**0.5/af/beta)
                                                                                      ,fit_odd_re.res[0],tb.Bootstrap_erro(np.array(fit_odd_re.boots_res)[:,0])
                                                                                      ,fit_odd_re.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_re_odd[cutdata:], tb.Bootstrap_erro(BR_re_odd,1)[cutdata:], linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("flash/" + str(time.thread_time()) + ".png")
    
    
    def R_even_im_fun_tree_B(t, *a):
        A = 2 * Ek * q3 *Fk
        chi2 = a[0]     
        C0 = (A/2/Ephi)*np.exp(-Ephi*t)
        C1 = pq**2 /(8*Ephi**4) * (3*Ephi*abs(t) + (Ephi*t)**2 +3) - Ek**2 /(8*Ephi**2) * (Ephi*abs(t) - (Ephi*t)**2 + 1)
        return C0*(1 + C1*chi2 )
    
    fit_even_im_B = Fit_cov(R_even_im_fun_tree_B, np.array(range(Ntau))[cutdata:], np.array(MR_im_eve[cutdata:]), np.array(BR_im_eve)[cutdata:], maxfev=100000, p0 = [1.0,1.0,1.0], bounds= [[0,0,0],[100,100,100]])
    Ephi = fit_even_im.res[1]
    Fk = fit_even_im.res[0] 
    
    def R_even_re_fun_tree_B(t, *a):
        A = 2 * Ek * q3 *Fk
        chi2 = fit_even_re.res[0]
        chi4 = a[0]
        C0 = (A / (2 * Ephi)) * np.exp(-Ephi * t)
        # First term
        term1 = (2 * t * Ek * pq / (8 * Ephi**2)) * (abs(t) * Ephi + 1) * chi2
        
        # Second term
        term2 = (4 * t * Ek * pq**3 / (384 * Ephi**6)) * \
                (6 * (Ephi * t)**2 + 15 + np.sign(t) * (Ephi * t)**3 + 15 * np.sign(t) * Ephi * t)
        
        # Third term
        term3 = (4 * t * (Ek**3) * pq / (384 * Ephi**4)) * \
                (((Ephi * abs(t))**3 - 9 * Ephi * abs(t) - 2 * ((Ephi * t)**2 - 9))) 
        return C0 * (term1 + (term2 + term3) * chi4)
    
    # Function for R_odd_re_fun_tree_B
    def R_odd_re_fun_tree_B(t, *a):
        A = 2 * Ek * q3 *Fk
        chi = fit_odd_re.res[0]
        chi3 = a[0]
        C0 = (A / (4 * Ephi)) * np.exp(-Ephi * t)
        term1 = Ek * chi
        term2 = (t / (24 * Ephi**2)) * (Ek**3 * (-3 - 3 * Ephi * t + Ephi**2 * t**2) + \
            (Ek * pq**2 / Ephi**2) * (3 + 3 * Ephi * t + Ephi**2 * t**2)) * chi3
        return C0 * (term1 + term2)

    # Function for R_odd_im_fun_tree_B
    def R_odd_im_fun_tree_B(t, *a):
        A = 2 * Ek * q3 * Fk
        chi = fit_odd_im.res[0]
        chi3 = a[0]
        C0 = (A / (4 * Ephi)) * np.exp(-Ephi * t)
        term1 = (pq / Ephi**2) * (1 + Ephi * t) * chi
        term2 = (1 / (24 * Ephi**2)) * (-Ek**2 *pq /Ephi**2 * (3 + 3 * Ephi * t - Ephi**2 * t**2) + \
            (pq**3 / Ephi**4) * (15 + 15 * Ephi * t + 6 * Ephi**2 * t**2 + Ephi**3 * t**3)) * chi3
        return C0 * (term1 + term2)
    
    fit_even_re_B = Fit_cov(R_even_re_fun_tree_B, np.array(range(Ntau))[cutdata:], np.array(MR_re_eve[cutdata:]), np.array(BR_re_eve)[cutdata:], maxfev=10000000, p0 = [1.0], bounds= [[0],[100]])
    fit_odd_im_B = Fit_cov(R_odd_im_fun_tree_B, np.array(range(Ntau))[cutdata:], np.array(MR_im_odd[cutdata:]), np.array(BR_im_odd)[cutdata:], maxfev=10000000, p0 = [1.0], bounds= [[0],[100]])
    fit_odd_re_B = Fit_cov(R_odd_re_fun_tree_B, np.array(range(Ntau))[cutdata:], np.array(MR_re_odd[cutdata:]), np.array(BR_re_odd)[cutdata:], maxfev=10000000, p0 = [1.0], bounds= [[0],[100]])
 
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{even,Im}$")
    ax.plot(np.array(range(Ntau))[cutdata:], R_even_im_fun_tree_B(np.array(range(Ntau))[cutdata:], *fit_even_im_B.res), 'r-',
         label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\phi^2$=%4f +- %4f\n$\chi^2$: %4f' %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                      ,(fit_even_im.res[1]**2 + qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 + qsquare)**0.5/af/beta)
                                                                                      ,fit_even_im_B.res[0],tb.Bootstrap_erro(np.array(fit_even_im_B.boots_res)[:,0])
                                                                                      ,fit_even_im_B.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_im_eve[cutdata:], tb.Bootstrap_erro(BR_im_eve,1)[cutdata:], linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("flash/" + str(time.thread_time()) + ".png")
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{even,Re}$")
    ax.plot(np.array(range(Ntau))[cutdata:], R_even_re_fun_tree_B(np.array(range(Ntau))[cutdata:], *fit_even_re_B.res), 'r-',
         label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\phi^2$=%4f +- %4f\n$\phi^4$=%4f +- %4f \n$\chi^2$: %4f' 
                                                                                     %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                      ,(fit_even_im.res[1]**2 + qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 + qsquare)**0.5/af/beta)
                                                                                      ,fit_even_re.res[0],tb.Bootstrap_erro(np.array(fit_even_re.boots_res)[:,0])
                                                                                      ,fit_even_re_B.res[0],tb.Bootstrap_erro(np.array(fit_even_re_B.boots_res)[:,0])
                                                                                      ,fit_even_re_B.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_re_eve[cutdata:], tb.Bootstrap_erro(BR_re_eve,1)[cutdata:], linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("flash/" + str(time.thread_time()) + ".png")
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{odd,Im}$")
    ax.plot(np.array(range(Ntau))[cutdata:], R_odd_im_fun_tree(np.array(range(Ntau))[cutdata:], *fit_odd_im.res), 'r-',
         label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\phi$=%4f +- %4f\n$\phi^3$=%4f +- %4f \n$\chi^2$: %4f' 
                                                                                     %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                      ,(fit_even_im.res[1]**2 + qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 + qsquare)**0.5/af/beta)
                                                                                      ,fit_odd_im.res[0],tb.Bootstrap_erro(np.array(fit_odd_im.boots_res)[:,0])
                                                                                      ,fit_odd_im_B.res[0],tb.Bootstrap_erro(np.array(fit_odd_im_B.boots_res)[:,0])
                                                                                      ,fit_odd_im_B.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_im_odd[cutdata:], tb.Bootstrap_erro(BR_im_odd,1)[cutdata:], linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("flash/" + str(time.thread_time()) + ".png")
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{odd,Re}$")
    ax.plot(np.array(range(Ntau))[cutdata:], R_odd_re_fun_tree(np.array(range(Ntau))[cutdata:], *fit_odd_re.res), 'r-',
         label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\phi$=%4f +- %4f\n$\phi^3$=%4f +- %4f \n$\chi^2$: %4f' 
                                                                                     %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                      ,(fit_even_im.res[1]**2 + qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 + qsquare)**0.5/af/beta)
                                                                                      ,fit_odd_re.res[0],tb.Bootstrap_erro(np.array(fit_odd_re.boots_res)[:,0])
                                                                                      ,fit_odd_re_B.res[0],tb.Bootstrap_erro(np.array(fit_odd_re_B.boots_res)[:,0])
                                                                                      ,fit_odd_re_B.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_re_odd[cutdata:], tb.Bootstrap_erro(BR_re_odd,1)[cutdata:], linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("flash/" + str(time.thread_time()) + ".png")
    """
    