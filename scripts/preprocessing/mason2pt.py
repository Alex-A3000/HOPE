# -*- coding: utf-8 -*-
"""
Created on Fri Apr 19 15:30:49 2024

@author: s9503
"""

import numpy as np
import Toolbox as tb
import matplotlib.pyplot as plt
import scipy.optimize as opt
import time
from multiprocessing import Pool, freeze_support

class Pair:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, str(k), v)
            
def exp_fun(x,*a):
    return a[0]*np.exp(a[1]*x)

def con_fun(x, *a):
    return a[0]

def Fit_cov(model, x, meandata, bootsdata, p0=2, x0=None, Method='Nelder-Mead', **kwargs):
    ### bootsdata -> conf 
    # Calculate covariance matrix and its inverse
    cov_matrix = np.cov(bootsdata)
    inv_cov_matrix = np.linalg.inv(cov_matrix)
    # Set the global variable dict
    global_vars_chi = {"x": np.array(x),"np": np}
    global_vars_fun = {"np": np}
    for k, v in kwargs.items():
        global_vars_chi[str(k)] = v
        global_vars_fun[str(k)] = v
    # Define the objective function based on the model
    def fun(x, *a):
        local_vars = {"x": x,"a": a}
        return eval(model,global_vars_fun,local_vars)
    
    # Define the chi-square function
    def chisqfun(a):
        local_vars = {"a": a}
        residuals = meandata - eval(model,global_vars_chi,local_vars)
        return np.dot(residuals, np.dot(inv_cov_matrix, residuals.T))
    
    # Estimate initial parameters if x0 is not provided
    if x0 is None:
        x0, _ = opt.curve_fit(fun, x, meandata, p0=np.ones(p0))
    
    # Perform fitting for mean chi-square
    result = opt.minimize(chisqfun, x0, method=Method, tol=1e-8)
    red_chi_square = chisqfun(result.x) / (len(meandata) - len(x0))
    main_result = result.x
    main_chi_square = red_chi_square
    
    # Perform fitting for each bootstrapped sample
    results = []
    chi_squares = []
    for i in range(len(bootsdata[0])):
        def chisqfun(a):
            local_vars = {"a": a}
            residuals = bootsdata[:, i] - eval(model,global_vars_chi,local_vars)
            return np.dot(residuals, np.dot(inv_cov_matrix, residuals.T))
        
        result = opt.minimize(chisqfun, x0, method=Method, tol=1e-8)
        red_chi_square = chisqfun(result.x) / (len(meandata) - len(x0))
        results.append(result.x)
        chi_squares.append(red_chi_square)                  
    return Pair(res=main_result, chi=main_chi_square, chi_aic=main_chi_square*(len(meandata) - len(x0)), boots_res=results, boots_chi=chi_squares, x0=x0 , x=x)

def Akaike_Information_Criterion(fit_result, Ncut):      
    chi_square = fit_result.chi_aic
    evidence = np.exp(-0.5 * chi_square - len(fit_result.x0) - Ncut)  # Assuming a flat prior   
    return evidence

def find_best_fitting_range_AIC(model, x, meandata, bootsdata, num_processes=8, p0=2, x0=None, Method='Nelder-Mead'):
    ranges_to_fit = [(model, x[start:end], meandata[start:end], bootsdata[start:end, :], p0, x0, Method) 
                     for start in range(len(x) - p0 - 1)
                     for end in range(start + p0 + 1, len(x))]
    
    start_time = time.time()
    print("start")
    with Pool(processes=num_processes) as pool:
        print("doing")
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
       
    
def plot_corr(xdata,xline,gevp_vel,gevp_vel_b,fitting_cosh):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.title( 'correlator',fontsize = 14)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    ax.errorbar(xdata,gevp_vel.real,tb.Bootstrap_erro(gevp_vel_b.real,1),linestyle = '', color = 'blue'
              , marker = 's', ms = 2, label = 'data')
    ax.plot(xline, tb.Cosh_fun(xline, fitting_cosh.res[0],fitting_cosh.res[1],Lt)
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
Nconf = 500
af = 0.075
beta = 5.068
Lsize = "L32"
moment = ["000","100"]
kappa_1 = "0.136981"
kappa_2 = "0.136409"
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
        "2pt_data/correlator-15-15-"+kappa_1+"-"+kappa_2+"-"+moment[m]+gs+".dat",
        "2pt_data/correlator-15-7-"+kappa_1+"-"+kappa_2+"-"+moment[m]+gs+".dat",
        "2pt_data/correlator-7-15-"+kappa_1+"-"+kappa_2+"-"+moment[m]+gs+".dat",
        "2pt_data/correlator-7-7-"+kappa_1+"-"+kappa_2+"-"+moment[m]+gs+".dat",
        ]
    
    for f in range(len(filename)):
        data_f = tb.Cut_conf(np.loadtxt(filename[f])[:],Lt)[:Nconf,:Lx+1,0]
        #data_f = tb.Fold_data(data_f.T,(-1)**f).T
        data[m].append(data_f)
        data_m[m].append(np.mean(data_f,0))
        data_b[m].append(tb.Bootstrap(data_f,4,0))
    
    data_m[m] = np.reshape(np.array(data_m[m]), (2,2,Lx+1)) 
    data_b[m] = np.reshape(np.array(data_b[m]), (2,2,4*Nconf,Lx+1))
    ###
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

if __name__=="__main__":
    freeze_support()
    [up,down] = [10,20]
    x_line = np.arange(up,down, 0.01)
    effectmass = Fit_cov("a[0]", xdata[up:down], tb.Effectmass_ln(data_m[0][up:down,0,0],Lx),tb.Effectmass_ln(data_b[0][up:down,:,0,0],Lx),p0=1)
    plot_ln(xdata[:-1], x_line, tb.Effectmass_ln(data_m[0][:,0,0]), tb.Effectmass_ln(data_b[0][:,:,0,0]),effectmass)
    ###
    # Afitting_effectmass1 = find_best_fitting_range_AIC("a[0]", xdata[up:down], tb.Effectmass_ln(data_m[1][up:down,0,0],Lx),tb.Effectmass_ln(data_b[1][up:down,:,0,0],Lx),p0=1)
    # Afitting_exp1 = find_best_fitting_range_AIC("a[0]*np.exp(-a[1]*x)", xdata[up:down], data_m[1][up:down,0,0],data_b[1][up:down,:,0,0],p0=2)
    # a,b = Afitting_exp1.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_corr(xdata, x_line1, data_m[1][:,0,0],  data_b[1][:,:,0,0],Afitting_exp1.best_fit)
    # a,b = Afitting_effectmass1.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_ln(xdata[:-1], x_line1, tb.Effectmass_ln(data_m[1][:,0,0]), tb.Effectmass_ln(data_b[1][:,:,0,0]),Afitting_effectmass1.best_fit)
    ###
    # Bfitting_effectmass1 = find_best_fitting_range_AIC("a[0]", xdata[up:down], tb.Effectmass_ln(gevp_vel[1][up:down,0],Lx),tb.Effectmass_ln(gevp_vel_b[1][up:down,:,0],Lx),p0=1)
    # Bfitting_exp1 = find_best_fitting_range_AIC("a[0]*np.exp(-a[1]*x)", xdata[up:down], gevp_vel[1][up:down,0],gevp_vel_b[1][up:down,:,0],p0=2)
    # a,b = Bfitting_exp1.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_corr(xdata, x_line1, gevp_vel[1][:,0], gevp_vel_b[1][:,:,0],Bfitting_exp1.best_fit)
    # a,b = Bfitting_effectmass1.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_ln(xdata[:-1], x_line1, tb.Effectmass_ln(gevp_vel[1][:,0]), tb.Effectmass_ln(gevp_vel_b[1][:,:,0]),Bfitting_effectmass1.best_fit)
    # ###
    # vec0 = gevp_vec[1][b][:,0]
    # vec0 = vec0/np.linalg.norm(vec0)
    # op_res = tb.GEVP(data_m[1], data_b[1], [0,1], vec0=vec0)
    # op_vel = op_res.optimize
    # op_vel_b = op_res.optimize_bs
    # fitting_effectmass1_op = find_best_fitting_range_AIC("a[0]", xdata[up:down], tb.Effectmass_ln(op_vel[up:down,0],Lx),tb.Effectmass_ln(op_vel_b[up:down,:,0],Lx),p0=1)
    # fitting_exp1_op = find_best_fitting_range_AIC("a[0]*np.exp(-a[1]*x)", xdata[up:down], op_vel[up:down,0],op_vel_b[up:down,:,0],p0=2)
    # a,b = fitting_exp1_op.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_corr(xdata, x_line1, op_vel[:,0], op_vel_b[:,:,0],fitting_exp1_op.best_fit)
    # a,b = fitting_effectmass1_op.best_range
    # x_line1 = np.arange(a,b, 0.01)
    # plot_ln(xdata[:-1], x_line1, tb.Effectmass_ln(op_vel[:,0]), tb.Effectmass_ln(op_vel_b[:,:,0]),fitting_effectmass1_op.best_fit)














