# -*- coding: utf-8 -*-
"""
Created on Tue Nov 19 22:09:38 2024

@author: s9503
"""
import numpy as np
import Toolbox as tb
import matplotlib.pyplot as plt
import scipy.optimize as opt
import time
from multiprocessing import Pool, freeze_support
import pickle
import warnings
warnings.filterwarnings("ignore")

class Pair:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, str(k), v)
            
def exp_fun(x,*a):
    return a[0]*np.exp(a[1]*x)

def con_fun(x, *a):
    return a[0]

def Fit_cov(fun, x, meandata, bootsdata, p0=[-1e-5,0.5,1e-5], x0=None, Method='Nelder-Mead'):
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
        #x0, _ = opt.curve_fit(fun, x, meandata, p0=p0, sigma=cov_matrix,maxfev=maxfev,bounds=bounds)
        try:
            x0, _ = opt.curve_fit(fun, x, meandata, p0=p0)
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
    return Pair(res=main_result, chi=main_chi_square, chi_aic=main_chi_square*(len(meandata) - len(x0) - 1), boots_res=results, boots_chi=chi_squares, x0=x0, x=x)

def Akaike_Information_Criterion(fit_result, Ncut):      
    return np.exp(-0.5 * fit_result.chi_aic - len(fit_result.x0) - Ncut)

def Find_best_fitting_AIC_range(fun, x, meandata, bootsdata, p0=[-1e-5, 0.5, 1e-5], num_processes=4, x0=None, Method='Nelder-Mead', min_range_size=None):
    """
    Find the best fitting using the Akaike Information Criterion (AIC) over all possible ranges of data points.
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
    :param min_range_size: Minimum size of the range to consider for fitting.
    :return: Pair object containing best fitting results.
    """
    # Determine the number of data points
    num_points = len(x)

    # Default min range size to the number of parameters + 1 if not specified
    if min_range_size is None:
        min_range_size = len(p0) + 1

    # Generate all possible ranges of data points
    ranges_to_fit = []
    for start in range(num_points):
        for end in range(start + min_range_size, num_points):
            ranges_to_fit.append((fun, x[start:end], meandata[start:end], bootsdata[start:end, :], p0, x0, Method))
    start_time = time.time()
    print("Start fitting with all possible ranges of data points")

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
    best_range = ranges_to_fit[max_AIC_index][1]  # Retrieve the range from the tuple
    return Pair(max_AIC=all_AIC[max_AIC_index], best_chi=best_chi_square, best_subset=None, best_range=(best_range[0], best_range[-1]),
                best_result=best_result, best_fit=best_fit, all_fit=all_fit, all_results=all_results, 
                all_chi_square=all_chi_square, all_AIC=all_AIC, all_ranges=ranges_to_fit)

def plot_corr(xdata,xline,gevp_vel,gevp_vel_b,fitting_cosh):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.title( 'correlator',fontsize = 14)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    ax.errorbar(xdata,gevp_vel,tb.Bootstrap_erro(gevp_vel_b.real,1),linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    ax.plot(xline, exp_fun(xline, fitting_cosh.res[0], fitting_cosh.res[1])
        , linestyle = '-', color = 'red', linewidth = 2
        , label='fit:\nmass= %4f +- %4f \ncoeff= %4E +- %4E \n$\chi^2$: %4f' %(fitting_cosh.res[1],tb.Bootstrap_erro(np.array(fitting_cosh.boots_res)[:,1])
                                                                               ,fitting_cosh.res[0],tb.Bootstrap_erro(np.array(fitting_cosh.boots_res)[:,0])
                                                                               ,fitting_cosh.chi)) 
    plt.legend(loc = 0)
    plt.ylabel('correlator')
    
def plot_ln(xdata,xline,gevp_vel,gevp_vel_b,fitting_ln):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.title( 'effectmass',fontsize = 14)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    ax.errorbar(xdata,gevp_vel.real,tb.Bootstrap_erro(gevp_vel_b.real,1),linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    ax.plot(xline, tb.Const_fun(xline, fitting_ln.res[0])
        , linestyle = '-', color = 'red', linewidth = 2
        , label='fit:\nmass= %4f +- %4f\n$\chi^2$: %4f' %(fitting_ln.res[0],tb.Bootstrap_erro(np.array(fitting_ln.boots_res)[:,0])
                                                                               ,fitting_ln.chi)) 
    plt.legend(loc = 0)
    plt.ylabel('effectmass') 

# Parameters and constants
Lt = 64
Lx = 32
Nconf = 400
af = 0.075
beta = 5.068
Lsize = "L32"
moment = ["000","100"]
kappa_1 = "0.137045"
kappa_2 = "0.136378"
gs = "-gs90-gs90"

data_m = [[] for m in range(len(moment))]
data_b = [[] for m in range(len(moment))]
data = [[] for m in range(len(moment))]
gevp_vel = [[] for m in range(len(moment))]
gevp_vel_b = [[] for m in range(len(moment))]
gevp_vec = [[] for m in range(len(moment))]
###
xdata = np.linspace(0,Lx,Lx+1)
###
for m in range(len(moment)):
    filename = [
        "B452/average_data/2pt_data/correlator-15-15-"+kappa_1+"-"+kappa_2+"-"+moment[m]+gs+".dat",
        "B452/average_data/2pt_data/correlator-15-7-"+kappa_1+"-"+kappa_2+"-"+moment[m]+gs+".dat",
        "B452/average_data/2pt_data/correlator-7-15-"+kappa_1+"-"+kappa_2+"-"+moment[m]+gs+".dat",
        "B452/average_data/2pt_data/correlator-7-7-"+kappa_1+"-"+kappa_2+"-"+moment[m]+gs+".dat",
        ]
    
    for f in range(len(filename)):
        data_f = tb.Cut_conf(np.loadtxt(filename[f]),Lt)[:Nconf,:Lx+1,0]
        data[m].append(data_f)
        data_m[m].append(np.mean(data_f,0))
        data_b[m].append(tb.Bootstrap(data_f,4,0))

    data_m[m] = np.reshape(np.array(data_m[m]), (2,2,Lx+1)) 
    data_b[m] = np.reshape(np.array(data_b[m]), (2,2,4*Nconf,Lx+1))
    ### flip sign
    data_m[m][1,1] = -1*data_m[m][1,1]
    data_m[m][0,1] = -1*data_m[m][0,1]
    data_b[m][1,1] = -1*data_b[m][1,1]
    data_b[m][0,1] = -1*data_b[m][0,1]
    ###
    data_m[m] = np.swapaxes(data_m[m],0,2)
    data_m[m] = np.swapaxes(data_m[m],1,2)
    data_b[m] = np.swapaxes(data_b[m],0,3)
    data_b[m] = np.swapaxes(data_b[m],1,2)
    data_b[m] = np.swapaxes(data_b[m],2,3)
    ###
    gevp_res = tb.GEVP(data_m[m], data_b[m], [0,1])
    gevp_vel[m] = gevp_res.vel
    gevp_vel_b[m] = gevp_res.vel_bs
    gevp_vec[m] = gevp_res.vec
    ###
    
# [up,down] = [5,25]
# Bfitting_effectmass1 = Fit_cov(con_fun, xdata[up:down], tb.Effectmass_ln(gevp_vel[1][up:down,0],Lx),tb.Effectmass_ln(gevp_vel_b[1][up:down,:,0],Lx),p0=[1])
# Bfitting_exp1 = Fit_cov(exp_fun, xdata[up:down], gevp_vel[1][up:down,0],gevp_vel_b[1][up:down,:,0],p0=[1,-1])
# '''check data'''
# namelist = np.array([["15-15" , "15-7"] , ["7-15" , "7-7"]])
# for i in range(2):
#     for j in range(2):
#         tb.Plot(data_m[1][:,i,j],tb.Bootstrap_erro(data_b[1][:,:,i,j],1),Title=namelist[i,j])
# tb.Plot(gevp_vel[1][:,0],tb.Bootstrap_erro(gevp_vel_b[1][:,:,0],1),Title="GEVP")
    
if __name__=="__main__":
    freeze_support()    
    [up,down] = [5,1]
    # GEVPfitting_effectmass1 = Find_best_fitting_AIC_range(con_fun, xdata[up:down], tb.Effectmass_ln(gevp_vel[1][up:down,0],Lx),tb.Effectmass_ln(gevp_vel_b[1][up:down,:,0],Lx),p0=[1])
    # GEVPfitting_exp1 = Find_best_fitting_AIC_range(exp_fun, xdata[up:down], gevp_vel[1][up:down,0],gevp_vel_b[1][up:down,:,0],p0=[1,1])
    # a,b = GEVPfitting_exp1.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_corr(xdata, x_line1, gevp_vel[1][:,0], gevp_vel_b[1][:,:,0],GEVPfitting_exp1.best_fit)
    # a,b = GEVPfitting_effectmass1.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_ln(xdata[:-1], x_line1, tb.Effectmass_ln(gevp_vel[1][:,0]), tb.Effectmass_ln(gevp_vel_b[1][:,:,0]),GEVPfitting_effectmass1.best_fit)
    # ###
    # vec0 = gevp_vec[1][int(b)][:,0]
    # vec0 = vec0/np.linalg.norm(vec0)
    # op_res = tb.GEVP(data_m[1], data_b[1], [0,1], vec0=vec0)
    # op_vel = op_res.optimize
    # op_vel_b = op_res.optimize_bs
    # OPfitting_effectmass1 = Find_best_fitting_AIC_range(con_fun, xdata[up:down], tb.Effectmass_ln(op_vel[up:down,0],Lx),tb.Effectmass_ln(op_vel_b[up:down,:,0],Lx),p0=[1])
    # OPfitting_exp1 = Find_best_fitting_AIC_range(exp_fun, xdata[up:down], op_vel[up:down,0],op_vel_b[up:down,:,0],p0=[1,1])
    # a,b = OPfitting_exp1.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_corr(xdata, x_line1, op_vel[:,0], op_vel_b[:,:,0],OPfitting_exp1.best_fit)
    # a,b = OPfitting_effectmass1.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_ln(xdata[:-1], x_line1, tb.Effectmass_ln(op_vel[:,0]), tb.Effectmass_ln(op_vel_b[:,:,0]),OPfitting_effectmass1.best_fit)
    # with open('kaon2pt_GEVP_exp_fit.pickle', 'wb') as file:
    #     pickle.dump(GEVPfitting_exp1, file)
    # with open('kaon2pt_GEVP_ln_fit.pickle', 'wb') as file:
    #     pickle.dump(GEVPfitting_effectmass1, file)
    # with open('kaon2pt_OP_exp_fit.pickle', 'wb') as file:
    #     pickle.dump(OPfitting_exp1, file)
    # with open('kaon2pt_OP_ln_fit.pickle', 'wb') as file:
    #     pickle.dump(OPfitting_effectmass1, file)
    # up, down = int(a), int(b)
    fitting_effectmass1_15 = Find_best_fitting_AIC_range(con_fun, xdata[up:down], tb.Effectmass_ln(data_m[1][up:down,0,0],Lx),tb.Effectmass_ln(data_b[1][up:down,:,0,0],Lx),p0=[1])
    fitting_exp1_15 = Find_best_fitting_AIC_range(exp_fun, xdata[up:down], data_m[1][up:down,0,0], data_b[1][up:down,:,0,0], p0=[1,1])
    a,b = fitting_effectmass1_15.best_range
    x_line1 = np.arange(a,b, 0.01)
    plot_ln(xdata[:-1], x_line1, tb.Effectmass_ln(data_m[1][:,0,0],Lx), tb.Effectmass_ln(data_b[1][:,:,0,0],Lx), fitting_effectmass1_15.best_fit)
    a,b = fitting_exp1_15.best_range
    x_line1 = np.arange(a,b, 0.01)
    plot_corr(xdata[:], x_line1, data_m[1][:,0,0], data_b[1][:,:,0,0], fitting_exp1_15.best_fit)
    
    fitting_effectmass1_15 = Find_best_fitting_AIC_range(con_fun, xdata[up:down], tb.Effectmass_ln(data_m[0][up:down,0,0],Lx),tb.Effectmass_ln(data_b[0][up:down,:,0,0],Lx),p0=[1])
    fitting_exp1_15 = Find_best_fitting_AIC_range(exp_fun, xdata[up:down], data_m[0][up:down,0,0], data_b[0][up:down,:,0,0], p0=[1,1])
    a,b = fitting_effectmass1_15.best_range
    x_line1 = np.arange(a,b, 0.01)
    plot_ln(xdata[:-1], x_line1, tb.Effectmass_ln(data_m[0][:,0,0],Lx), tb.Effectmass_ln(data_b[0][:,:,0,0],Lx), fitting_effectmass1_15.best_fit)
    a,b = fitting_exp1_15.best_range
    x_line1 = np.arange(a,b, 0.01)
    plot_corr(xdata[:], x_line1, data_m[0][:,0,0], data_b[0][:,:,0,0], fitting_exp1_15.best_fit)
    # fitting_effectmass1_7 = Find_best_fitting_AIC_range(con_fun, xdata[up:down], tb.Effectmass_ln(data_m[1][up:down,1,1],Lx),tb.Effectmass_ln(data_b[1][up:down,:,1,1],Lx),p0=[1])
    # fitting_exp1_7 = Find_best_fitting_AIC_range(exp_fun, xdata[up:down], data_m[1][up:down,1,1], data_b[1][up:down,:,1,1], p0=[1,1])
    # a,b = fitting_effectmass1_7.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_ln(xdata[:-1], x_line1, tb.Effectmass_ln(data_m[1][:,1,1],Lx), tb.Effectmass_ln(data_b[1][:,:,1,1],Lx), fitting_effectmass1_7.best_fit)
    # a,b = fitting_exp1_7.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_corr(xdata[:], x_line1, data_m[1][:,1,1], data_b[1][:,:,1,1], fitting_exp1_7.best_fit)
    # with open('kaon2pt_g15_exp_fit.pickle', 'wb') as file:
    #     pickle.dump(fitting_exp1_15, file)
    # with open('kaon2pt_g15_ln_fit.pickle', 'wb') as file:
    #     pickle.dump(fitting_effectmass1_15, file)
    # with open('kaon2pt_g7_exp_fit.pickle', 'wb') as file:
    #     pickle.dump(fitting_exp1_7, file)
    # with open('kaon2pt_g7_ln_fit.pickle', 'wb') as file:
    #     pickle.dump(fitting_effectmass1_7, file)
    # with open('kaon2pt_GEVP_exp_fit.pickle', 'rb') as file:
    #     A = pickle.load(file)
    
    
    
    
    
    
    
    
    