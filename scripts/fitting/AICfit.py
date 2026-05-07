# -*- coding: utf-8 -*-
"""
Created on Mon Jul 15 19:53:01 2024

@author: s9503
"""

import numpy as np
import Toolbox as tb
import matplotlib.pyplot as plt
import scipy.optimize as opt
import time
from multiprocessing import Pool, freeze_support
import itertools

class Pair:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, str(k), v)

def exp_fun(x,*a):
    return a[0]*np.exp(-a[1]*x) + a[2]
       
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
            x0, _ = opt.curve_fit(fun, x, meandata, p0=p0, sigma=cov_matrix,maxfev=maxfev,bounds=bounds )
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
    return Pair(res=main_result, chi=main_chi_square, chi_aic=main_chi_square*(len(meandata) - len(x0) - 1), boots_res=results, boots_chi=chi_squares, x0=x0 , x=x)

def Akaike_Information_Criterion(fit_result, Ncut):      
    return np.exp(-0.5 * fit_result.chi_aic - len(fit_result.x0) - Ncut) 

def Find_best_fitting_AIC(fun, x, meandata, bootsdata, p0=[-1e-5,0.5,1e-5], maxfev=10000, bounds=[[-1,0,-1],[0,1,1]], num_processes=8, x0=None, Method='Nelder-Mead'):
    ranges_to_fit = [(fun, x[start:end], meandata[start:end], bootsdata[start:end, :], p0, maxfev, bounds, x0, Method) 
                     for start in range(len(x) - len(p0) - 1)
                     for end in range(start + len(p0) + 1, len(x))]
    start_time = time.time()
    print("start")
    with Pool(processes=num_processes) as pool:
        all_fit = pool.starmap(Fit_cov, ranges_to_fit)
    end_time = time.time()
    print(f"Multiprocessing execution time: {end_time - start_time} seconds")
    all_results = [fit.res for fit in all_fit]
    all_chi_square = [fit.chi for fit in all_fit]
    all_AIC = [Akaike_Information_Criterion(fit, len(x) - len(fit.x)) for fit in all_fit]

    max_AIC_index = np.argmax(all_AIC)
    best_fit = all_fit[max_AIC_index]
    best_result = best_fit.res
    best_chi_square = best_fit.chi
    best_range = ranges_to_fit[max_AIC_index][1]
    return Pair(max_AIC=all_AIC[max_AIC_index], best_chi=best_chi_square, best_range=(best_range[0], best_range[-1]), 
                best_result=best_result, best_fit=best_fit, all_fit=all_fit, all_results=all_results, 
                all_chi_square=all_chi_square, all_AIC=all_AIC)

def Find_best_fitting_AIC_subset(fun, x, meandata, bootsdata, p0=[-1e-5, 0.5, 1e-5], maxfev=10000, bounds=[[-1, 0, -1], [0, 1, 1]], num_processes=12, x0=None, Method='Nelder-Mead', max_subset_size=None):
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

def R_uv(corre,E_p,Z_p,tau_e,T):
    corre = np.array(corre)
    R = np.zeros(corre.shape)
    for tau_m in range(T):
        R[tau_e - tau_m] = 2*E_p*corre[tau_m]/(Z_p*np.exp(-E_p*(tau_e + tau_m)/2))
    return R

def Tensor(Nconf,Nb,tau_e_min,tau_e_max,tau_e_sep):
    Data = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Lt))
    Data_b = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Nb*Nconf,Lt))
    R = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Lt))
    R_b = np.zeros((len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)),4,Nb*Nconf,Lt))
    F_V_im_A = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
    F_V_im_B = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
    F_V_im_b_A = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
    F_V_im_b_B = [[] for i in range(len(range(tau_e_min,tau_e_max+tau_e_sep,tau_e_sep)))]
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
            data_A = tb.Cut_conf(np.loadtxt(filenameA[n_f]),Lt)[:,:,1]
            data_B = tb.Cut_conf(np.loadtxt(filenameB[n_f]),Lt)[:,:,1]
            data_f = A*data_A - B*data_B
            Data[n_t,n_f,:] = np.mean(data_f,0)
            Data_b[n_t,n_f,:,:] = tb.Bootstrap(data_f,Nb,0)
            R[n_t,n_f,:] = R_uv(np.mean(data_f,0), Ek, Zk, tau_e, Lt)
            R_b[n_t,n_f,:,:] = R_uv(tb.Bootstrap(data_f,Nb,0).T, Ek, Zk, tau_e, Lt).T
        R_tau_p_A =  R[n_t,0] + R[n_t,2]
        R_tau_n_A =  - R[n_t,3] - R[n_t,1]
        R_tau_p_b_A = R_b[n_t,0] + R_b[n_t,2]
        R_tau_n_b_A = - R_b[n_t,3] - R_b[n_t,1]
        R_tau_sym_A =  R_tau_p_A + R_tau_n_A 
        R_tau_ant_A =  R_tau_p_A - R_tau_n_A
        R_tau_sym_b_A = R_tau_p_b_A + R_tau_n_b_A
        R_tau_ant_b_A = R_tau_p_b_A - R_tau_n_b_A
        r = tau_e_min+n_t*tau_e_sep
        q_max = np.pi
        t_space = np.linspace(0,r,r+1)
        k_space = np.linspace(-q_max,q_max,2*r+1)
        V_re_A = tb.DFTsin(1j*R_tau_ant_A, k_space, t_space)
        V_re_b_A = tb.DFTsin(1j*R_tau_ant_b_A.T, k_space, t_space).T
        V_im_A = tb.DFTcos(1j*R_tau_sym_A, k_space, t_space)
        V_im_b_A = tb.DFTcos(1j*R_tau_sym_b_A.T, k_space, t_space).T
        R_tau_p_B =  R[n_t,0] - R[n_t,2]
        R_tau_n_B =  - R[n_t,3] + R[n_t,1]
        R_tau_p_b_B = R_b[n_t,0] - R_b[n_t,2]
        R_tau_n_b_B = - R_b[n_t,3] + R_b[n_t,1]
        R_tau_sym_B =  R_tau_p_B + R_tau_n_B 
        R_tau_ant_B =  R_tau_p_B - R_tau_n_B
        R_tau_sym_b_B = R_tau_p_b_B + R_tau_n_b_B
        R_tau_ant_b_B = R_tau_p_b_B - R_tau_n_b_B
        V_re_B = tb.DFTsin(1j*R_tau_ant_B, k_space, t_space)
        V_re_b_B = tb.DFTsin(1j*R_tau_ant_b_B.T, k_space, t_space).T
        V_im_B = tb.DFTcos(1j*R_tau_sym_B, k_space, t_space)
        V_im_b_B = tb.DFTcos(1j*R_tau_sym_b_B.T, k_space, t_space).T        
        F_V_im_A[n_t].append(1j*R_tau_sym_A/1j)
        F_V_im_B[n_t].append(1j*R_tau_sym_B/1j)
        F_V_im_b_A[n_t].append(1j*R_tau_sym_b_A/1j)
        F_V_im_b_B[n_t].append(1j*R_tau_sym_b_B/1j)
        
    return [F_V_im_A,F_V_im_B,F_V_im_b_A,F_V_im_b_B,R,R_b,V_re_A,V_re_B,V_im_A,V_im_B,V_re_b_A,V_re_b_B,V_im_b_A,V_im_b_B]


def plot_exp(xdata,xline,data,data_b,fitting,title=''):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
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
             
        
Lt = 64
Lx = 32
af = 0.075
beta = 5.068
Nconf_A = 500
Nconf_B = 300
# twopt_result = np.load('2pt_kaonfittingresult.npz')
# Ek = twopt_result['arr_0'][1]
# Zk = (twopt_result['arr_0'][0]*2*twopt_result['arr_0'][1])**0.5
# Ek_b = twopt_result['arr_1'][:,1]
# Zk_b = (twopt_result['arr_1'][:,0]*2*twopt_result['arr_1'][:,1])**0.5
Ek = 0.2948
Zk = (1.351e-4*2*Ek)**0.5
A,B = [0.7710, -0.6367]
###
Lsize = "L32"
gamma_k = "15"
gamma_h = "ge-14-gm-13"
kappa_l = "0.136981"
kappa_s = "0.136409"
kappa_h = "0.104000"
tau_e_max_A = 16
tau_e_min_A = 8
tau_e_max_B = 6
tau_e_min_B = 4
tau_e_sep = 2

###
Data_A = Tensor(Nconf_A, 3, tau_e_min_A, tau_e_max_A, tau_e_sep)
Data_B = Tensor(Nconf_B, 5, tau_e_min_B, tau_e_max_B, tau_e_sep)
###
R = list(Data_B[4]) + list(Data_A[4])
R_b = list(Data_B[5]) + list(Data_A[5])
F_V_im_odd = Data_B[0] + Data_A[0]
F_V_im_even = Data_B[1] + Data_A[1]  
F_V_im_odd_b = Data_B[2] + Data_A[2]
F_V_im_even_b = Data_B[3] + Data_A[3]
###

def result(tau):
    tau_e = [4,6,8,10,12,14,16]
    Odd_im = np.zeros((len(tau_e)))
    Even_im = np.zeros((len(tau_e)))
    Odd_im_err = np.zeros((len(tau_e)))
    Even_im_err = np.zeros((len(tau_e)))
    for t_e in range(len(tau_e)):
        Odd_im[t_e] = F_V_im_odd[t_e][0][-tau]
        Even_im[t_e] = F_V_im_even[t_e][0][-tau]
        Odd_im_err[t_e] = tb.Bootstrap_erro(F_V_im_odd_b[t_e][0][:,-tau])
        Even_im_err[t_e] = tb.Bootstrap_erro(F_V_im_even_b[t_e][0][:,-tau])     
    tb.Plot(Odd_im,Odd_im_err,x=tau_e,Title="Odd tau= " + str(tau), Xlabel="tau_e", Ylabel="R_sym")
    tb.Plot(Even_im,Even_im_err,x=tau_e,Title="Even tau= " + str(tau), Xlabel="tau_e", Ylabel="R_sym")    

def result_fit(tau,AIC=False,Range=None,Plot=True):
    tau_e = [4,6,8,10,12,14,16]
    x = np.array(tau_e)
    xline_odd = np.linspace(4, 16, 100)
    xline_even = np.linspace(4, 16, 100)
    Odd_im = np.zeros((len(tau_e)))
    Even_im = np.zeros((len(tau_e)))
    Odd_im_b = np.zeros((len(tau_e),1500))
    Even_im_b = np.zeros((len(tau_e),1500))
    Odd_all_fit = 0
    Even_all_fit = 0
    for t_e in range(len(tau_e)):
        Odd_im[t_e] = F_V_im_odd[t_e][0][-tau]
        Even_im[t_e] = F_V_im_even[t_e][0][-tau]
        Odd_im_b[t_e] = F_V_im_odd_b[t_e][0][:,-tau]
        Even_im_b[t_e] = F_V_im_even_b[t_e][0][:,-tau]
    
    if AIC is True:
        Odd_all_fit=Find_best_fitting_AIC_subset(exp_fun, x, Odd_im, Odd_im_b)
        Even_all_fit=Find_best_fitting_AIC_subset(exp_fun, x, Even_im, Even_im_b)
        Odd_fit = Odd_all_fit.best_fit
        Even_fit = Even_all_fit.best_fit
        st,ed = Odd_all_fit.best_range
        xline_odd = np.linspace(st, ed, 100)
        st,ed = Even_all_fit.best_range
        xline_even = np.linspace(st, ed, 100)
    else:
        if Range is None:
            Odd_fit=Fit_cov(exp_fun, x, Odd_im, Odd_im_b)
            Even_fit=Fit_cov(exp_fun, x, Even_im, Even_im_b)
        else:
            st , ed = Range
            xline_odd = np.linspace(st, ed, 100)
            xline_even = np.linspace(st, ed, 100)
            Odd_fit=Fit_cov(exp_fun, x[st:ed], Odd_im[st:ed], Odd_im_b[st:ed])
            Even_fit=Fit_cov(exp_fun, x[st:ed], Even_im[st:ed], Even_im_b[st:ed])
    
    if Plot is True:
        plot_exp(x, xline_odd, Odd_im, Odd_im_b, Odd_fit, title='Odd tau='+str(tau))
        plot_exp(x, xline_even, Even_im, Even_im_b, Even_fit, title='Even tau='+str(tau))
    
    return [Odd_fit,Even_fit,Odd_all_fit,Even_all_fit]
        
def all_result(L):
    tau_e = [4,6,8,10,12,14,16]
    Odd_im = np.zeros((len(tau_e),Lt))
    Even_im = np.zeros((len(tau_e),Lt))
    Odd_im_err = np.zeros((len(tau_e),Lt))
    Even_im_err = np.zeros((len(tau_e),Lt))
    for t_e in range(len(tau_e)):
        Odd_im[t_e] = F_V_im_odd[t_e][0][::-1]
        Even_im[t_e] = F_V_im_even[t_e][0][::-1]
        Odd_im_err[t_e] = tb.Bootstrap_erro(F_V_im_odd_b[t_e][0][:,::-1])
        Even_im_err[t_e] = tb.Bootstrap_erro(F_V_im_even_b[t_e][0][:,::-1])     
    tb.Plot(Odd_im[:,:L] , Odd_im_err[:,:L] , Title="Odd " ,xshift=0.1, Xlabel="tau" , Label=["4","6","8","10","12","14","16"] , Ltitle="tau_e" , Ylabel="R_sym")
    tb.Plot(Even_im[:,:L] , Even_im_err[:,:L] , Title="Even " ,xshift=0.1, Xlabel="tau" , Label=["4","6","8","10","12","14","16"] , Ltitle="tau_e" , Ylabel="R_sym")


def model(q4,p,q,ek,mpsi,fk,xis):
    p4=1j*ek
    # Removed (i) from definition of OPE. Seems to agree with data then.                                                                                                                  
    Qs=np.dot(q,q)+q4**2+mpsi**2
    omega=2*(np.dot(p,q)+p4*q4)/Qs
    norm=2*fk*p4*q[2]/Qs
    ans=1.0
    for n,x in enumerate(xis):
        ans+=x*(omega/2.)**(n+1)
    return norm*ans   

def plot_aic_values(subsets, aic_values):
    """
    Plot AIC values for each subset.

    :param subsets: List of subsets used for fitting (as indices or unique labels).
    :param aic_values: List of AIC values corresponding to each subset.
    """
    plt.figure(figsize=(12, 6))

    # Plot AIC values against subset labels
    plt.plot(subsets, aic_values, marker='o', linestyle='-', color='blue')

    plt.xlabel('Subsets')
    plt.ylabel('AIC Values')
    plt.title('AIC Values for Different Subsets')
    plt.xticks(rotation=90)  # Rotate x-axis labels for readability
    plt.grid(True)

    # Add labels for better readability
    for i, (subset, aic) in enumerate(zip(subsets, aic_values)):
        plt.text(subset, aic, f'{aic:.2e}', ha='center', va='bottom')

    plt.tight_layout()
    plt.show()
    
    
# if __name__ == '__main__':
#     freeze_support()
#     L = 10
#     n = 2
#     All = [[] for x in range(n) ]
#     Odd = [[] for x in range(n) ]
#     Even = [[] for x in range(n) ]
#     Odd_err = [[] for x in range(n) ]
#     Even_err = [[] for x in range(n) ]
#     for i in range(1,L+1):
#         a=result_fit(i,Plot=False)
#         All[0].append(a)
#         a_odd = a[0]
#         a_even = a[1]
#         Odd[0].append(a_odd.res[2])
#         Even[0].append(a_even.res[2])
#         Odd_err[0].append(tb.Bootstrap_erro(np.array(a_odd.boots_res)[:,2]))
#         Even_err[0].append(tb.Bootstrap_erro(np.array(a_even.boots_res)[:,2]))
#     for i in range(1,L+1):
#         a=result_fit(i,AIC=True,Plot=True)
#         All[1].append(a)
#         a_odd = a[0]
#         a_even = a[1]
#         Odd[1].append(a_odd.res[2])
#         Even[1].append(a_even.res[2])
#         Odd_err[1].append(tb.Bootstrap_erro(np.array(a_odd.boots_res)[:,2]))
#         Even_err[1].append(tb.Bootstrap_erro(np.array(a_even.boots_res)[:,2]))
#     aresult = np.load('AIC_exfit.npz',allow_pickle=True)
#     All = aresult['All']
#     Odd = aresult['Odd']
#     Even = aresult['Even']
#     Odd_err = aresult['Odd_err']
#     Even_err = aresult['Even_err']
#     tau_e = [4,6,8,10,12,14,16]
#     Odd_im = np.zeros((len(tau_e)+n,Lt))
#     Even_im = np.zeros((len(tau_e)+n,Lt))
#     Odd_im_err = np.zeros((len(tau_e)+n,Lt))
#     Even_im_err = np.zeros((len(tau_e)+n,Lt))
#     for t_e in range(len(tau_e)):
#         Odd_im[t_e] = (F_V_im_odd[t_e][0][::-1])
#         Even_im[t_e] = (F_V_im_even[t_e][0][::-1])
#         Odd_im_err[t_e] = (tb.Bootstrap_erro(F_V_im_odd_b[t_e][0][:,::-1]))
#         Even_im_err[t_e] = (tb.Bootstrap_erro(F_V_im_even_b[t_e][0][:,::-1]))
#     for i in range(n):
#         Odd_im[t_e+1+i][:L] = np.array(Odd[i])
#         Even_im[t_e+1+i][:L] = np.array(Even[i])
#         Odd_im_err[t_e+1+i][:L] = np.array(Odd_err[i])
#         Even_im_err[t_e+1+i][:L] = np.array(Odd_err[i])
    
#     tb.Plot(Odd_im[:,:L] , Odd_im_err[:,:L] , origin=[1,1], Title="Odd " ,xshift=0.1, Xlabel="tau" , Label=["4","6","8","10","12","14","16","fit","AIC_fit"] , Ltitle="tau_e" , Ylabel="R_sym")
#     tb.Plot(Even_im[:,:L] , Even_im_err[:,:L] , origin=[1,1], Title="Even " ,xshift=0.1, Xlabel="tau" , Label=["4","6","8","10","12","14","16","fit","AIC_fit"] , Ltitle="tau_e" , Ylabel="R_sym")
    
#     np.savez('AIC_exfit.npz', All=All, Odd=Odd, Even=Even, Odd_err=Odd_err, Even_err=Even_err)    
#     i = 5
#     n = 2
#     all_list = All[1][i][n].all_subsets
#     subsets = [f'{np.array(tau_e)[list(subset)]}' for subset in all_list]  # Generate subset labels
#     aic_values = All[1][i][n].all_AIC  # Extract AIC values from the fitting results
#     all_fit = All[1][i][n].all_fit
#     all_results = []
#     all_chis = []
#     all_results_err = []
#     for i in range(len(subsets)):
#         all_chis.append(all_fit[i].chi)
#         all_results.append(all_fit[i].res[2])
#         all_results_err.append(tb.Bootstrap_erro(np.array(all_fit[i].boots_res)[:,2]))
    
#     ###
#     plt.figure(figsize=(14, 6))

#     # Plot AIC values against subset labels
#     plt.plot(subsets, aic_values, marker='o', linestyle='-', color='blue')

#     plt.xlabel('Subsets')
#     plt.ylabel('AIC Values')
#     plt.title('AIC Values for Different Subsets')
#     plt.xticks(rotation=90)  # Rotate x-axis labels for readability
#     plt.grid(True)

#     # Add labels for better readability
#     for i, (subset, aic) in enumerate(zip(subsets, aic_values)):
#         plt.text(subset, aic, f'{aic:.3e}', ha='center', va='bottom')

#     plt.tight_layout()
#     plt.show()
    
#     ###
#     plt.figure(figsize=(14, 6))

#     # Plot chi2 values against subset labels
#     plt.plot(subsets, all_chis, marker='o', linestyle='-', color='blue')

#     plt.xlabel('Subsets')
#     plt.ylabel('$\chi^2$ Values')
#     plt.title('$\chi^2$ Values for Different Subsets')
#     plt.xticks(rotation=90)  # Rotate x-axis labels for readability
#     plt.grid(True)

#     # Add labels for better readability
#     for i, (subset, chis) in enumerate(zip(subsets, all_chis)):
#         plt.text(subset, chis, f'{chis:.3e}', ha='center', va='bottom')

#     plt.tight_layout()
#     plt.show()
    
#     ###
#     plt.figure(figsize=(14, 6))

#     # Plot fitting values against subset labels
#     plt.errorbar(subsets, all_results, all_results_err, marker='o', linestyle='-', color='blue')

#     plt.xlabel('Subsets')
#     plt.ylabel('Fitting result')
#     plt.title('Fitting result for Different Subsets')
#     plt.xticks(rotation=90)  # Rotate x-axis labels for readability
#     plt.grid(True)

#     # Add labels for better readability
#     for i, (subset, res) in enumerate(zip(subsets, all_results)):
#         plt.text(subset, res, f'{res:.3e}', ha='center', va='bottom')

#     plt.tight_layout()
#     plt.show()
    
    
    