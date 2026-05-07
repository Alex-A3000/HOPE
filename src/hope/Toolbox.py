# -*- coding: utf-8 -*-
"""
Created on Wed Jan 31 02:58:01 2024

@author: s9503
"""

import numpy as np
import scipy.optimize as opt
import matplotlib.pyplot as plt
import random
import math
from scipy import linalg
import csv

### this file include GEVP, fitting, Bootstrap, FourierTF, Plt, Effectmass_correlation
def Include():
    print("GEVP, fitting, Bootstrap, FourierTF, Plt, Effectmass_correlation")
    
class Pair:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, str(k), v)
            
def GEVP(meandata, bootsdata, section, t0=0, vec0=None, flip=True):
    Lmatrix = len(section)
    A  = np.zeros((Lmatrix,Lmatrix))
    B  = np.zeros((Lmatrix,Lmatrix))
    vec0=np.array(vec0)
    
    Lt = meandata.shape[0]
    Nconf = bootsdata.shape[1]
    vel = np.zeros((Lt-t0,Lmatrix),dtype=complex)
    vec = np.zeros((Lt-t0,Lmatrix,Lmatrix),dtype=complex)
    vel_boots = np.zeros((Lt-t0,Nconf,Lmatrix),dtype=complex)
    vec_boots = np.zeros((Lt-t0,Nconf,Lmatrix,Lmatrix),dtype=complex)
    
    optimize = np.zeros((Lt-t0,Lmatrix),dtype=complex)
    optimize_boots = np.zeros((Lt-t0,Nconf,Lmatrix),dtype=complex)
    
    for t in range(Lt - t0):
        for x in range(Lmatrix):
            for y in range(Lmatrix):
                A[y,x] = meandata[t0,section[y],section[x]]
                B[y,x] = meandata[t0+t,section[y],section[x]]
        
        A = np.asmatrix(A)
        B = np.asmatrix(B)
        eigenValues, eigenVectors = linalg.eig(B,A,left=False,right=True)
        idx = eigenValues.argsort()[::-1]
        vel[t] = eigenValues[idx]
        if flip == True:
            eigenVectors[:,idx][0] < 0
            eigenVectors = -eigenVectors
        vec[t] = eigenVectors[:,idx]
        
        if vec0.all() != None:
            for x in range(Lmatrix):
                for y in range(Lmatrix):
                    optimize[t] += meandata[t0+t,section[y],section[x]]*vec0[x]*np.conjugate(vec0[y])
        
    for conf in range(Nconf):
        for t in range(Lt - t0):
            for x in range(Lmatrix):
                for y in range(Lmatrix):
                    A[y,x] = bootsdata[t0,conf,section[y],section[x]]
                    B[y,x] = bootsdata[t0+t,conf,section[y],section[x]]
            
            A = np.asmatrix(A)
            B = np.asmatrix(B)
            eigenValues, eigenVectors = linalg.eig(B,A,left=False,right=True)
            idx = eigenValues.argsort()[::-1]
            vel_boots[t,conf] = eigenValues[idx]
            if flip == True:
                eigenVectors[:,idx][0] < 0
                eigenVectors = -eigenVectors
            vec_boots[t,conf] = eigenVectors[:,idx]
            
            if vec0.all() != None:
                for x in range(Lmatrix):
                    for y in range(Lmatrix):
                        optimize_boots[t,conf] += bootsdata[t0+t,conf,section[y],section[x]]*vec0[x]*np.conjugate(vec0[y])
    
    return Pair(vel=vel,vec=vec,vel_bs=vel_boots,vec_bs=vec_boots,optimize=optimize,optimize_bs=optimize_boots)

def GEVP_2(meandata, bootsdata, section1, section2, t0=0, vec0=None, flip=False):
    Lmatrix = len(section1)*len(section2)
    A  = np.zeros((Lmatrix,Lmatrix))
    B  = np.zeros((Lmatrix,Lmatrix))
    vec0=np.array(vec0)
    
    Lt = meandata.shape[0]
    Nconf = bootsdata.shape[1]
    vel = np.zeros((Lt-t0,Lmatrix),dtype=complex)
    vec = np.zeros((Lt-t0,Lmatrix,Lmatrix),dtype=complex)
    vel_boots = np.zeros((Lt-t0,Nconf,Lmatrix),dtype=complex)
    vec_boots = np.zeros((Lt-t0,Nconf,Lmatrix,Lmatrix),dtype=complex)
    
    optimize = np.zeros((Lt-t0,Lmatrix),dtype=complex)
    optimize_boots = np.zeros((Lt-t0,Nconf,Lmatrix),dtype=complex)
    
    for t in range(Lt - t0):
        for x1 in range(len(section1)):
            for y1 in range(len(section1)):
                for x2 in range(len(section2)):
                    for y2 in range(len(section2)):
                        A[len(section2)*y1+y2,len(section2)*x1+x2] = meandata[t0,section1[y1],section1[x1],section2[y2],section2[x2]]
                        B[len(section2)*y1+y2,len(section2)*x1+x2] = meandata[t0+t,section1[y1],section1[x1],section2[y2],section2[x2]]
        
        A = np.asmatrix(A)
        B = np.asmatrix(B)
        eigenValues, eigenVectors = linalg.eig(B,A,left=False,right=True)
        idx = eigenValues.argsort()[::-1]
        vel[t] = eigenValues[idx]
        if flip == True:
            eigenVectors[:,idx][0] < 0
            eigenVectors = -eigenVectors
        vec[t] = eigenVectors[:,idx]
        
        if vec0.all() != None:
            for x in range(Lmatrix):
                for y in range(Lmatrix):
                    optimize[t] += meandata[t0+t,section1[y1],section1[x1],section2[y2],section2[x2]]*vec0[x]*np.conjugate(vec0[y])
        
    for conf in range(Nconf):
        for t in range(Lt - t0):
            for x1 in range(len(section1)):
                for y1 in range(len(section1)):
                    for x2 in range(len(section2)):
                        for y2 in range(len(section2)):
                            A[len(section2)*y1+y2,len(section2)*x1+x2] = bootsdata[t0,conf,section1[y1],section1[x1],section2[y2],section2[x2]]
                            B[len(section2)*y1+y2,len(section2)*x1+x2] = bootsdata[t0+t,conf,section1[y1],section1[x1],section2[y2],section2[x2]]
            
            A = np.asmatrix(A)
            B = np.asmatrix(B)
            eigenValues, eigenVectors = linalg.eig(B,A,left=False,right=True)
            idx = eigenValues.argsort()[::-1]
            vel_boots[t,conf] = eigenValues[idx]
            if flip == True:
                eigenVectors[:,idx][0] < 0
                eigenVectors = -eigenVectors
            vec_boots[t,conf] = eigenVectors[:,idx]
            
            if vec0.all() != None:
                for x in range(Lmatrix):
                    for y in range(Lmatrix):
                        optimize_boots[t,conf] += bootsdata[t0+t,conf,section1[y1],section1[x1],section2[y2],section2[x2]]
    
    return Pair(vel=vel,vec=vec,vel_bs=vel_boots,vec_bs=vec_boots,optimize=optimize,optimize_bs=optimize_boots)
              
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
    red_chi_square = chisqfun(result.x) / (len(meandata) - len(x0) - 1)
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
        red_chi_square = chisqfun(result.x) / (len(meandata) - len(x0) - 1)
        results.append(result.x)
        chi_squares.append(red_chi_square)                  
    return Pair(res=main_result, chi=main_chi_square, boots_res=results, boots_chi=chi_squares, fun=fun, x0=x0)

def Plot(data,erro=None,origin=[0,1],x=None,xshift=0,Title='',Xlabel='',Ylabel='',Xlimt=None,Ylimt=None,Label='',Ltitle='',Line='',Mark='o'):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    data = np.array(data)
    erro = np.array(erro)
    x = np.array(x)
    d = len(list(data.shape))
    plt.title(Title,fontsize = 14)
    plt.xlabel(Xlabel)
    plt.ylabel(Ylabel)
    if erro.all() != None:
        xdata = np.linspace(origin[0],origin[0] + origin[1]*(data.T.shape[0] - 1),data.T.shape[0],axis= 0)
        dx = xshift*np.ones(len(xdata))
        if x.all() != None:
            xdata = x
        if d != 1:
            if Label != '':    
                if len(Label) <= 1:
                    Label = [Label[0] for i in range(data.shape[0])]
            for i in range(data.shape[0]):
                if Label != '':
                    ax.errorbar(xdata+i*dx,data[i],erro[i],linestyle=Line,marker=Mark,ms=4,label=Label[i])
                else:
                    ax.errorbar(xdata+i*dx,data[i],erro[i],linestyle=Line,marker=Mark,ms=4,label=Label)
        elif d == 1:
            ax.errorbar(xdata,data,erro,linestyle=Line,marker=Mark,ms=2,label=Label)
    elif erro.all() == None:
        xdata = np.linspace(origin[0]*np.ones(1),(origin[0] + origin[1]*(data.T.shape[0] - 1))*np.ones(1),data.T.shape[0],axis= 1)
        if x.all() != None:
            xdata = x
        ax.plot(xdata.T,data.T,linestyle=Line,marker=Mark,ms=2,label=Label)
    if Xlimt != None:
        plt.xlim(Xlimt)
    if Ylimt != None:
        plt.ylim(Ylimt)
    if Label != '':
        plt.legend(loc = 0,title=Ltitle)
    plt.show()
    
def Bootstrap(data,boots,conf_axi=0,seed0=0):
    data = np.swapaxes(np.array(data), 0, conf_axi)
    a = list(data.shape)
    a[0] = boots*a[0]
    A = np.zeros(a)
    random.seed(seed0)
    for i in range(boots*data.shape[0]):
        x = random.choices(data , k = data.shape[0])
        A[i] = np.mean(x,0)
    return np.swapaxes(A, conf_axi, 0)

def Bootstrap_erro(data,conf_axi=0):
    data = np.swapaxes(np.array(data), 0, conf_axi)
    B = np.sort(data,0)
    Erro = (1/2)*(B[math.ceil(data.shape[0]*(0.5 + 0.341344746))] - B[math.ceil(data.shape[0]*(0.5 - 0.341344746))])
    return np.squeeze(np.swapaxes(np.array([Erro]), conf_axi, 0),conf_axi)

def Cut_conf(data,T):
    a = 0
    A = np.zeros((np.int64(data.shape[0]/T),T,data.shape[1]))
    for i in range(np.int64(data.shape[0]/T)):
        A[i] = data[a:a+T]
        a += T
    return A

def Save_csv(filename,data):
    with open(filename, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(data)

def Effectmass(data,L,t0=0): # L is half of lattice size, t0 is start point
    a = (data[1:] + np.sqrt(np.abs(data[1:]**2 - data[L - t0]**2)))/(data[0:-1] + np.sqrt(np.abs(data[0:-1]**2 - data[L - t0]**2)))
    return(-1*np.log(a))

def Effectmass_ln(data,L=1,t0=0): # L is half of lattice size, t0 is start point
    a = (data[1:])/(data[0:-1])
    return(-1*np.log(a))

def Effectmass_cosh(data,L=1,t0=0): # L is half of lattice size, t0 is start point
    a = ((data[2:])+(data[0:-2]))/(2*data[1:-1])
    return(np.arccosh(a))

def Fold_data_cosh(data): 
    A = []
    A.append(data[0])
    for i in range(1,np.int64(len(data)/2)):
        A.append((data[i] + data[-i])/2)
    A.append(data[np.int64(len(data)/2)])
    A = np.array(A)
    return A

def Fold_data_sinh(data):
    A = []
    A.append(data[0])
    for i in range(1,np.int64(len(data)/2)):
        A.append((data[i] - data[-i])/2)    
    A.append(data[np.int64(len(data)/2)])
    A = np.array(A)
    return A

def Fold_data(data,i=1):
    if i == 1:
        return Fold_data_cosh(data)
    elif i == -1:
        return Fold_data_sinh(data)

def FT(data,k_space,t_space):
    Fdata = []
    for k in range(len(k_space)):
        fdata = 0
        for t in range(len(t_space)):
            fdata += data[t]*np.exp(1j*k_space[k]*t_space[t])
        Fdata.append(fdata)
    return np.array(Fdata)

def DFT(data,k_space,t_space):
    Fdata = []
    for k in k_space:
        fdata = 0 + 0*1j
        for t in t_space:
            fdata += np.array(data[int(t)])*np.array(np.exp(1j*k*t))
        Fdata.append(fdata)
    return np.array(Fdata)

def IDFT(data,k_space,t_space):
    Fdata = []
    for t in t_space:
        fdata = 0 + 0*1j
        for k in k_space:
            fdata += np.array(data[int(k)])*np.array(np.exp(-1j*k*t))
        Fdata.append(fdata)
    return np.array(Fdata)/np.pi/2

def DFTcos(data,k_space,t_space):
    Fdata = []
    for k in k_space:
        fdata = 0 + 0*1j
        for t in t_space:
            fdata += np.array(data[int(t)])*np.array(np.cos(k*t))
            if t == 0:
                fdata -= (1/2)*np.array(data[int(t)])*np.array(np.cos(k*t))
        Fdata.append(fdata)
    return np.array(Fdata)

def DFTsin(data,k_space,t_space):
    Fdata = []
    for k in k_space:
        fdata = 0 + 0*1j
        for t in t_space:
            fdata += np.array(data[int(t)])*np.array(np.sin(k*t))
        Fdata.append(fdata)
    return np.array(Fdata)*1j

def IDFTcos(data,k_space,t_space):
    Fdata = []
    for t in t_space:
        fdata = 0 + 0*1j
        for k in k_space:
            fdata += np.array(data[int(k)])*np.array(np.cos(k*t))
        Fdata.append(fdata)
    return np.array(Fdata)/np.pi/2

def IDFTsin(data,k_space,t_space):
    Fdata = []
    for t in t_space:
        fdata = 0 + 0*1j
        for k in k_space:
            fdata += np.array(data[int(k)])*np.array(np.sin(k*t))
        Fdata.append(fdata)
    return np.array(Fdata)*(-1j)/np.pi/2

def IFT(data,k_space,t_space):
    Fdata = []
    for k in range(len(k_space)):
        fdata = 0
        for t in range(len(t_space)):
            fdata += data[t]*np.exp(-1j*k_space[k]*t_space[t])
        Fdata.append(fdata)
    return np.array(Fdata)/np.pi/2

def FTcos(data,k_space,t_space):
    Fdata = []
    for k in range(len(k_space)):
        fdata = 0
        for t in range(len(t_space)):
            fdata += data[t]*np.cos(k_space[k]*t_space[t])
        Fdata.append(fdata)
    return np.array(Fdata)

def FTsin(data,k_space,t_space):
    Fdata = []
    for k in range(len(k_space)):
        fdata = 0
        for t in range(len(t_space)):
            fdata += data[t]*np.sin(k_space[k]*t_space[t])
        Fdata.append(fdata)
    return np.array(Fdata)*1j

def IFTcos(data,k_space,t_space):
    Fdata = []
    for t in range(len(t_space)):
        fdata = 0
        for k in range(len(k_space)):
            fdata += data[k]*np.cos(k_space[k]*t_space[t])
        Fdata.append(fdata)
    return np.array(Fdata)/2/np.pi

def IFTsin(data,k_space,t_space):
    Fdata = []
    for t in range(len(t_space)):
        fdata = 0
        for k in range(len(k_space)):
            fdata += data[k]*np.sin(k_space[k]*t_space[t])
        Fdata.append(fdata)
    return np.array(Fdata)*(-1j)/2/np.pi

def Const_fun(x,a):
    return a*np.ones(len(x))

def P1_fun(x,a,b):
    return a + b*x

def P2_fun(x,a,b,c):
    return a + b*x + c*x**2

def Exp_fun(x,a,b):
    return a*np.exp(b*x)

def Cosh_fun(x,a,b,L):
    return a*np.exp(-b*x) + a*np.exp(b*(x-L))

def Sinh_fun(x,a,b,L):
    return a*np.exp(-b*x) - a*np.exp(b*(x-L))

def Csw_dynamic(beta):
    g_square=6/beta
    csw=(1 - 0.1921*g_square - 0.1378*g_square**2 + 0.0717*g_square**3)/(1 - 0.3881*g_square)
    print("Csw: ", csw)
    return csw