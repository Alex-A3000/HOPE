import matplotlib.pyplot as plt
import numpy as np
import pickle
import matplotlib.colors as mcolors
import function_kaon as tb
import scipy.optimize as opt
berr = tb.Bootstrap_erro
#%%
# plt.rcParams.update({"text.usetex": True})  # Enable LaTeX rendering
# plt.rcParams.update({'font.size': 16})
List = [
    ["B451", 500, 0.136981, 0.136409, 64,  [10, 12, 14,],    0.075],
    ["B452", 400, 0.137045, 0.136378, 64,  [10, 12, 14, 16], 0.075],
    ["N450", 280, 0.137099, 0.136353, 128, [10, 12, 14, 16], 0.075],
    ["N304", 420, 0.137079, 0.136665, 128, [15, 18, 21, 24], 0.049],
    ["N305", 250, 0.137025, 0.136676, 128, [15, 18, 21, 24], 0.049],
]
# throw odd config

conf_names = ["B451", "B452", "N450", "N304", "N305"]

kappa_hs = ["0.124500","0.115000"]
dir = "kaon_result/"
fminv_to_GEV = 1/5.068
# Load the fit results of kaon mass
kaon_mass = {}
for i_conf, conf_name in enumerate(conf_names):
    kaon_mass[conf_name] = {}
    file_name = dir + conf_name + "GEVP_OP_fitting_result.pickle"
    with open(file_name, 'rb') as f:
        fitting_result = pickle.load(f)
    OPfitting_exponential = fitting_result["exponential"]
    fitting = OPfitting_exponential[0].best_fit
    kaon_mass[conf_name]["mass"] = fitting.res[0]*fminv_to_GEV/(List[i_conf][6])
    kaon_mass[conf_name]["mass_err"] = tb.Bootstrap_erro(np.array(fitting.boots_res)[:,0])*fminv_to_GEV/(List[i_conf][6])
    kaon_mass[conf_name]["a2"] = List[i_conf][6]**2

plt.figure(figsize=(8, 5))

for conf_name in conf_names:
    mass = kaon_mass[conf_name]["mass"]
    mass_err = kaon_mass[conf_name]["mass_err"]
    a2 = kaon_mass[conf_name]["a2"]
    
    plt.errorbar(a2, mass, yerr=mass_err, fmt="o", label=conf_name, capsize=5)

# Labels and formatting
plt.xlabel("$a^2$ (${fm}^2$)")
plt.ylabel("Kaon Mass (GeV)")
plt.title("Kaon Mass vs. $a^2$ for Different Ensemble")
plt.legend()
plt.grid()
plt.xlim((0,0.008))
# Show plot
plt.show()

kaon_mass = {}
for i_conf, conf_name in enumerate(conf_names):
    kaon_mass[conf_name] = {}
    file_name = dir + conf_name + "GEVP_OP_fitting_result.pickle"
    with open(file_name, 'rb') as f:
        fitting_result = pickle.load(f)
    OPfitting_exponential = fitting_result["exponential"]
    fitting = OPfitting_exponential[1].best_fit
    kaon_mass[conf_name]["mass"] = fitting.res[0]*fminv_to_GEV/(List[i_conf][6])
    kaon_mass[conf_name]["mass_err"] = tb.Bootstrap_erro(np.array(fitting.boots_res)[:,0])*fminv_to_GEV/(List[i_conf][6])
    kaon_mass[conf_name]["a2"] = List[i_conf][6]**2

plt.figure(figsize=(8, 5))

for conf_name in conf_names:
    mass = kaon_mass[conf_name]["mass"]
    mass_err = kaon_mass[conf_name]["mass_err"]
    a2 = kaon_mass[conf_name]["a2"]
    
    plt.errorbar(a2, mass, yerr=mass_err, fmt="o", label=conf_name, capsize=5)

# Labels and formatting
plt.xlabel("$a^2$ (${fm}^2$)")
plt.ylabel("Kaon Mass (p = 1) (GeV)")
plt.title("Kaon Mass (p = 1) vs. $a^2$ for Different Ensemble")
plt.legend()
plt.grid()
plt.xlim((0,0.008))
# Show plot
plt.show()
#%%
# Load the fit results from the files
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

fit_results = {}
for i_conf, conf_name in enumerate(conf_names):
    for kappa_h in kappa_hs:
        fit_results[(kappa_h, conf_name)] = {}
        try:
            with open('OneLoopfitting2/'+conf_name+kappa_h+'EI.pickle', 'rb') as file:
                fitei = pickle.load(file)
            with open('OneLoopfitting2/'+conf_name+kappa_h+'ER.pickle', 'rb') as file:
                fiter = pickle.load(file) 
            with open('OneLoopfitting2/'+conf_name+kappa_h+'OI.pickle', 'rb') as file:
                fitoi = pickle.load(file) 
            # with open('OneLoopfitting/'+conf_name+kappa_h+'OR.pickle', 'rb') as file:
            #     fitor = pickle.load(file)
            fit_results[(kappa_h, conf_name)]["fk"] = fitei.res[0]
            fit_results[(kappa_h, conf_name)]["mpsi"] = fitei.res[1]
            fit_results[(kappa_h, conf_name)]["mom1"] = Mmoment2Gmoment(fitoi.res[0],1,inv=True)
            #fit_results[(kappa_h, conf_name)]["mom1r"] = Mmoment2Gmoment(fitor.res[0],1,inv=True)
            fit_results[(kappa_h, conf_name)]["mom2"] = Mmoment2Gmoment(fiter.res[0],2,inv=True)
           # fit_results[(kappa_h, conf_name)]["mom3"] = Mmoment2Gmoment([fitoi.res[0],fitoi.res[1]],n=3,inv=True)
           # fit_results[(kappa_h, conf_name)]["mom3r"] = Mmoment2Gmoment([fitor.res[0],fitor.res[1]],n=3,inv=True)
            
            fit_results[(kappa_h, conf_name)]["fk_b"] = fitei.boots_res[:,0]
            fit_results[(kappa_h, conf_name)]["mpsi_b"] = fitei.boots_res[:,1]
            fit_results[(kappa_h, conf_name)]["mom1_b"] = Mmoment2Gmoment(fitoi.boots_res[:,0],1,inv=True)
            #fit_results[(kappa_h, conf_name)]["mom1r_b"] = Mmoment2Gmoment(fitor.boots_res[:,0],1,inv=True)
            fit_results[(kappa_h, conf_name)]["mom2_b"] = Mmoment2Gmoment(fiter.boots_res[:,0],2,inv=True)
            #fit_results[(kappa_h, conf_name)]["mom3_b"] = Mmoment2Gmoment([fitoi.boots_res[:,0],fitoi.boots_res[:,1]],n=3,inv=True)
           # fit_results[(kappa_h, conf_name)]["mom3r_b"] = Mmoment2Gmoment([fitor.boots_res[:,0],fitor.boots_res[:,1]],n=3,inv=True)
        except Exception as e:
            print()
             
#%%
plt.rcParams.update({'font.size': 24})
# Define a color map for the configurations
conf_colors = {
    "B451": "tab:blue",
    "B452": "tab:orange",
    "N450": "tab:green",
    "N304": "tab:red",
    "N305": "tab:gray",
}

conf_markers = {
    "B451": "o",
    "B452": "s",
    "N450": "^",
    "N304": "D",
    "N305": "x",
}

shift = 2e-4
shift_back = 0.0004
# Function to adjust color based on kappa_h
def adjust_color(base_color, kappa_h, adjustment_factor=0.3):
    # Convert base color to RGB
    rgb_color = mcolors.to_rgb(base_color)
    
    # Create a slight adjustment to the color based on kappa_h
    adjustment = (kappa_hs.index(kappa_h) / len(kappa_hs)) * adjustment_factor
    
    # Adjust the RGB values
    adjusted_rgb = [min(1, max(0, c + adjustment)) for c in rgb_color]
    
    return adjusted_rgb

# Create figure
plt.figure(figsize=(8, 5))

# Loop through kappa_h values and configurations
for conf_name in conf_names:
    for kappa_h in kappa_hs:
        key = (kappa_h, conf_name)
        if key not in fit_results:
            continue  # Skip missing data
        # Extract values
        m_Psi = fit_results[key]["mpsi"]
        m_Psi_b = fit_results[key]["mpsi_b"] 
        a = List[conf_names.index(conf_name)][6]  # Extract lattice spacing
        a_m_Psi_sq = (m_Psi) ** 2  # Compute (a m_Psi)^2
        a_m_Psi_sq_err = tb.Bootstrap_erro((m_Psi_b) ** 2)
        m_Psi_inv = 1 / m_Psi  * a / fminv_to_GEV# Compute m_Psi^{-1}
        m_Psi_inv_err = tb.Bootstrap_erro(1 / m_Psi_b  * a / fminv_to_GEV)# Error propagation
        base_color = conf_colors[conf_name]  # Base color for configuration
        color = adjust_color(base_color, kappa_h)
        # Plot
        plt.errorbar(a_m_Psi_sq, m_Psi_inv, xerr=a_m_Psi_sq_err, yerr=m_Psi_inv_err, fmt=conf_markers[conf_name],
                     label=f"{conf_name},$\kappa _h$={kappa_h}",color=color, capsize=5)

# Labels and formatting
# plt.xlabel("${(am_{\Psi})}^2$")
# plt.ylabel("${m_{\Psi}}^{-1}$ (${GeV}^{-1}$)")
# plt.title("${m_{\Psi}}^{-1}$ vs. ${(am_{\Psi})}^2$ for Different Ensemble")
# Move legend outside the plot (upper right)
plt.legend(fontsize=12)#, bbox_to_anchor=(1.2, 1))

# Adjust layout to fit the legend
plt.tight_layout()
plt.grid()
# Show plot
plt.show()
#%%
# Create figure
plt.figure(figsize=(9, 6))
plt.rcParams.update({'font.size': 22})
# Loop through kappa_h values and configurations
for conf_name in conf_names:
    for kappa_h in kappa_hs:
        key = (kappa_h, conf_name)
        if key not in fit_results:
            continue  # Skip missing data

        try:
            # Extract values
            a = List[conf_names.index(conf_name)][6]  # Extract lattice spacing
            a_squared = a ** 2  # Compute a^2
            f_k = fit_results[key]["fk"] /a * fminv_to_GEV
            f_k_err = berr(fit_results[key]["fk_b"] /a * fminv_to_GEV)
            m_Psi = fit_results[key]["mpsi"]  /a * fminv_to_GEV # Extract m_Psi for shifting
            
            
            # Shift x-axis (a^2) by subtracting m_Psi
            shifted_a_squared = a_squared - (1 - m_Psi/2.35)*0.001 # Subtract m_Psi from a^2

            # Get base color for configuration
            base_color = conf_colors[conf_name]
            
            # Adjust color based on kappa_h
            adjusted_color = adjust_color(base_color, kappa_h)

            # Plot f_k vs shifted a^2 (x-axis)
            plt.errorbar(shifted_a_squared, f_k, yerr=f_k_err,
                         label=fr"{conf_name},$m_\Psi$={m_Psi:.2f}GeV", color=adjusted_color, fmt=conf_markers[conf_name], markersize=7, capsize=5)

            # Add m_Psi value as annotation inside the plot for each point
            # plt.text(shifted_a_squared, f_k, "$m_{\Psi}$:" + f"{m_Psi:.3f}", color=adjusted_color, fontsize=12,
            #          ha='right', va='bottom')  # Adjust position for better readability
        except Exception as e:
            print()
# Labels and formatting
plt.xlabel(r"$a^2$ (${fm}^2$)")
plt.ylabel(r"$f _k^B$ (GeV)")
plt.legend(loc=1)
plt.tight_layout()
plt.legend(loc=1,fontsize=14)
plt.xlim((0.001,0.009))
plt.grid()
# Add "Preliminary" label to the plot in the center
# plt.text(plt.xlim()[0] + (plt.xlim()[1] - plt.xlim()[0]) / 2,
#          plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) / 2,
#          "Preliminary", fontsize=48, color='gray', alpha=0.6,
#          ha='center', va='center', fontweight='bold')

plt.tick_params(axis='both', which='major', labelsize=16)  
plt.tick_params(axis='both', which='minor', labelsize=12)  
# Show plot
plt.show()
#%%

# Create figure
plt.figure(figsize=(9, 6))

# Loop through kappa_h values and configurations
for conf_name in conf_names:
    for kappa_h in kappa_hs:
        key = (kappa_h, conf_name)
        if key not in fit_results:
            continue  # Skip missing data
        try:
            # Extract values
            phi = fit_results[key]["mom1"]
            phi_err = berr(fit_results[key]["mom1_b"])
            a = List[conf_names.index(conf_name)][6]  # Extract lattice spacing
            m_Psi = fit_results[key]["mpsi"] /a * fminv_to_GEV# Extract m_Psi for shifting
            a_squared = a ** 2  # Compute a^2
            
            # Shift x-axis (a^2) by subtracting m_Psi
            shifted_a_squared = a_squared - (1 - m_Psi/2.35)*0.001  # Subtract m_Psi from a^2
    
            # Get base color for configuration
            base_color = conf_colors[conf_name]
            
            # Adjust color based on kappa_h
            adjusted_color = adjust_color(base_color, kappa_h)
    
            # Plot f_k vs shifted a^2 (x-axis)
            plt.errorbar(shifted_a_squared, phi, yerr=phi_err, fmt=conf_markers[conf_name], markersize=7,
                         label=fr"{conf_name},$m_\Psi$={m_Psi:.2f}GeV", color=adjusted_color, capsize=5)
            # +"$m_{\Psi}$: " + f"{m_Psi:.3f} (GeV)"
            # Add m_Psi value as annotation inside the plot for each point
            # plt.text(shifted_a_squared, phi, "$am_{\Psi}$:" + f"{m_Psi:.3f}", color=adjusted_color, fontsize=14,
            #           ha='right', va='bottom')  # Adjust position for better readability
        except Exception as e:
             print()

# Add Bali et al. data point at x = 0
bali_mom1 = 0.0315
bali_err = 0.0010

# plt.errorbar(0, bali_mom1, yerr=bali_err, fmt='s', color='black',
#              markersize=12, capsize=7,
#              label=r"Bali, et al.(2019)")
# plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=20, borderaxespad=0)
plt.legend(loc=1)
plt.tight_layout()
# Labels and formatting
plt.xlabel(r"$a^2$ (${fm}^2$)",)
plt.ylabel(r"$\langle \xi \rangle_k$",)

plt.grid()
plt.legend(loc=1,fontsize=14)
plt.xlim((0.001,0.009))
# # Add "Preliminary" label to the plot in the center
# plt.text(plt.xlim()[0] + (plt.xlim()[1] - plt.xlim()[0]) / 2,
#          plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) / 2,
#          "Preliminary", fontsize=48, color='gray', alpha=0.6,
#          ha='center', va='center', fontweight='bold')

plt.tick_params(axis='both', which='major', labelsize=16)  
plt.tick_params(axis='both', which='minor', labelsize=12)  


# Show plot
plt.show()
#%%
# Create figure
plt.figure(figsize=(9, 6))

# Loop through kappa_h values and configurations
for conf_name in conf_names:
    for kappa_h in kappa_hs:
        key = (kappa_h, conf_name)
        if key not in fit_results:
            continue  # Skip missing data
        try:
            
            # Extract values
            phi = fit_results[key]["mom2"]
            print(phi)
            phi_err = berr(fit_results[key]["mom2_b"])
            a = List[conf_names.index(conf_name)][6]  # Extract lattice spacing
            m_Psi = fit_results[key]["mpsi"] /a * fminv_to_GEV # Extract m_Psi for shifting
            a_squared = a ** 2  # Compute a^2
            
            # Shift x-axis (a^2) by subtracting m_Psi
            shifted_a_squared = a_squared - (1 - m_Psi/2.35)*0.001  # Subtract m_Psi from a^2
    
            # Get base color for configuration
            base_color = conf_colors[conf_name]
            
            # Adjust color based on kappa_h
            adjusted_color = adjust_color(base_color, kappa_h)
    
            # Plot f_k vs shifted a^2 (x-axis)
            plt.errorbar(shifted_a_squared, phi, yerr=phi_err, fmt=conf_markers[conf_name], markersize=7,
                         label=fr"{conf_name},$m_\Psi$={m_Psi:.2f}GeV", color=adjusted_color, capsize=5)
            # +"$m_{\Psi}$: " + f"{m_Psi:.3f} (GeV)"
            # Add m_Psi value as annotation inside the plot for each point
            # plt.text(shifted_a_squared, phi, "$am_{\Psi}$:" + f"{m_Psi:.3f}", color=adjusted_color, fontsize=14,
            #         ha='right', va='bottom')  # Adjust position for better readability
        except Exception as e:
            print()


# Add Bali et al. data point at x = 0
bali_mom1 = 0.236
bali_err = 0.004

# plt.errorbar(0, bali_mom1, yerr=bali_err, fmt='s', color='black',
#              markersize=12, capsize=7,
#              label=r"Bali, et al.(2019)")
# plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=20, borderaxespad=0)
plt.legend(loc=1)
plt.tight_layout()
plt.tight_layout()
# Labels and formatting
plt.xlabel(r"$a^2$ (${fm}^2$)",)
plt.ylabel(r"$\langle \xi^2 \rangle_k$", )

plt.grid()
plt.legend(loc=1,fontsize=14)
plt.xlim((0.001,0.009))
# Add "Preliminary" label to the plot in the center
# plt.text(plt.xlim()[0] + (plt.xlim()[1] - plt.xlim()[0]) / 2,
#          plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) / 2,
#          "Preliminary", fontsize=48, color='gray', alpha=0.6,
#          ha='center', va='center', fontweight='bold')

plt.tick_params(axis='both', which='major', labelsize=16)  # 主刻度字
plt.tick_params(axis='both', which='minor', labelsize=12)  # 次刻度字 (可省略)


# Show plot
plt.show()
#%%
plt.figure(figsize=(9, 6))
# Loop through kappa_h values and configurations
for conf_name in conf_names:
    for kappa_h in kappa_hs:
        key = (kappa_h, conf_name)
        if key not in fit_results:
            continue  # Skip missing data
        try:
            
            # Extract values
            phi = fit_results[key]["mom3"]
            phi_err = berr(fit_results[key]["mom3_b"])
            a = List[conf_names.index(conf_name)][6]  # Extract lattice spacing
            m_Psi = fit_results[key]["mpsi"]  /a * fminv_to_GEV # Extract m_Psi for shifting
            a_squared = a ** 2  # Compute a^2
            
            # Shift x-axis (a^2) by subtracting m_Psi
            shifted_a_squared = a_squared - (1 - m_Psi/2.35)*0.001# Subtract m_Psi from a^2
    
            # Get base color for configuration
            base_color = conf_colors[conf_name]
            
            # Adjust color based on kappa_h
            adjusted_color = adjust_color(base_color, kappa_h)
    
            # Plot f_k vs shifted a^2 (x-axis)/a * fminv_to_GEV
            plt.errorbar(shifted_a_squared, phi, yerr=phi_err, fmt=conf_markers[conf_name], markersize=7,
                         label=fr"{conf_name},$m_\Psi$={m_Psi:.2f}GeV", color=adjusted_color, capsize=5)
            # Add m_Psi value as annotation inside the plot for each point
            # plt.text(shifted_a_squared, phi, "$m_{\Psi}$:" + f"{m_Psi:.3f}", color=adjusted_color, fontsize=12,
            #          ha='right', va='bottom')  # Adjust position for better readability
        except Exception as e:
            print()
# Labels and formatting
plt.xlabel(r"$a^2$ (${fm}^2$)", )
plt.ylabel(r"$\langle {\xi}^3 \rangle_k$", )
plt.legend(loc=1)#'upper left', bbox_to_anchor=(1.02, 1.0), fontsize=20, borderaxespad=0)
plt.grid()
plt.legend(loc=1,fontsize=14)
plt.xlim((0.001,0.009))
# Add "Preliminary" label to the plot in the center
# plt.text(plt.xlim()[0] + (plt.xlim()[1] - plt.xlim()[0]) / 2,
#          plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) / 2,
#          "Preliminary", fontsize=48, color='gray', alpha=0.6,
#          ha='center', va='center', fontweight='bold')

plt.tick_params(axis='both', which='major', labelsize=16)  
plt.tick_params(axis='both', which='minor', labelsize=12)  

# Show plot
plt.show()
# #%%
# def Continue_Extrapolation(vars, *a):
#     m_Psi, mass, a_squared = vars
#     return a[0] + a[1]/m_Psi + a[2]*a_squared + a[3]*a_squared*m_Psi + a[4]*a_squared*m_Psi*m_Psi #+ a[5]*mass*mass

# def Global_Fitting(fit_results, kaon_mass):
#     # Prepare data for fitting
#     m_Psi_vals, m_Pi_vals, a_sq_vals, phi2_vals, phi_vals = [], [], [], [], []
#     for (kappa_h, conf_name), values in fit_results.items():
#         m_Psi_vals.append(values["m_Psi"])
#         m_Pi_vals.append(kaon_mass[conf_name]["mass"])
#         a_sq_vals.append(kaon_mass[conf_name]["a2"])
#         phi2_vals.append(values["phi2"])
#         phi_vals.append(values["phi"])
    
#     # Convert to numpy arrays
#     m_Psi_vals = np.array(m_Psi_vals)
#     m_Pi_vals = np.array(m_Pi_vals)
#     a_sq_vals = np.array(a_sq_vals)
#     phi2_vals = np.array(phi2_vals)
#     phi_vals = np.array(phi_vals)
#     # Initial parameter guess
#     initial_guess = np.ones(6)
    
#     # Perform curve fitting
#     params, covariance = opt.curve_fit(Continue_Extrapolation, (m_Psi_vals, m_Pi_vals, a_sq_vals), phi_vals, p0=initial_guess)
    
#     # Print fitted parameters
#     print("Fitted Parameters (first):")
#     print(f"Phi1 = {params[0]}")
#     print(f"a1 = {params[1]}")
#     print(f"a2 = {params[2]}")
#     print(f"a3 = {params[3]}")
#     print(f"a4 = {params[4]}")
#     print(f"a5 = {params[5]}")
    
#     params, covariance = opt.curve_fit(Continue_Extrapolation, (m_Psi_vals, m_Pi_vals, a_sq_vals), phi2_vals, p0=initial_guess)
    
#     # Print fitted parameters
#     print("Fitted Parameters (second):")
#     print(f"Phi2 = {params[0]}")
#     print(f"a1 = {params[1]}")
#     print(f"a2 = {params[2]}")
#     print(f"a3 = {params[3]}")
#     print(f"a4 = {params[4]}")
#     print(f"a5 = {params[5]}")
    
#     return

# def Global_Fitting_two(fit_results, kaon_mass):
#     # Prepare data
#     m_Psi_vals, m_Pi_vals, a_sq_vals, phi2_vals, phi_vals = [], [], [], [], []
#     for (kappa_h, conf_name), values in fit_results.items():
#         m_Psi_vals.append(values["m_Psi"])
#         m_Pi_vals.append(kaon_mass[conf_name]["mass"])
#         a_sq_vals.append(kaon_mass[conf_name]["a2"])
#         phi2_vals.append(values["phi2"])
#         phi_vals.append(values["phi"])
    
#     # Convert to numpy arrays
#     m_Psi_vals = np.array(m_Psi_vals)
#     m_Pi_vals = np.array(m_Pi_vals)
#     a_sq_vals = np.array(a_sq_vals)
#     phi2_vals = np.array(phi2_vals)
#     phi_vals = np.array(phi_vals)
    
#     # Define the objective function for simultaneous fitting
#     def objective(params, m_Psi, m_Pi, a_sq, phi_vals, phi2_vals):
#         Phi1, Phi2, a1, a2, a3, a4, a5 = params
#         fit_phi = Continue_Extrapolation((Phi1, a1, a2, a3, a4, a5), m_Psi, m_Pi, a_sq)
#         fit_phi2 = Continue_Extrapolation((Phi2, a1, a2, a3, a4, a5), m_Psi, m_Pi, a_sq)
#         return np.concatenate([(fit_phi - phi_vals), (fit_phi2 - phi2_vals)])
    
#     # Initial parameter guess
#     initial_guess = np.ones(7)  # 2 Phis + 5 shared coefficients
    
#     # Perform curve fitting
#     params, covariance = opt.least_squares(objective, initial_guess, args=(m_Psi_vals, m_Pi_vals, a_sq_vals, phi_vals, phi2_vals)).x, None
    
#     # Print fitted parameters
#     print("Fitted Parameters:")
#     print(f"Phi1 = {params[0]}")
#     print(f"Phi2 = {params[1]}")
#     print(f"a1 = {params[2]}")
#     print(f"a2 = {params[3]}")
#     print(f"a3 = {params[4]}")
#     print(f"a4 = {params[5]}")
#     print(f"a5 = {params[6]}")
    
#     return 
#%%
# Create figure
# plt.figure(figsize=(8, 5))

# # Loop through kappa_h values and configurations
# for conf_name in conf_names:
#     for kappa_h in kappa_hs:
#         key = (kappa_h, conf_name)
#         if key not in fit_results:
#             continue  # Skip missing data

#         # Extract values
#         a = List[conf_names.index(conf_name)][6]  # Extract lattice spacing
#         a_squared = a ** 2  # Compute a^2
#         f_k = fit_results[key]["f_k"] /a * fminv_to_GEV
#         f_k_err = fit_results[key]["f_k_err"] /a * fminv_to_GEV
#         m_Psi = fit_results[key]["m_Psi"]  /a * fminv_to_GEV # Extract m_Psi for shifting
#         m_Psi_err = fit_results[key]["m_Psi_err"]  /a * fminv_to_GEV 
#         # Get base color for configuration
#         base_color = conf_colors[conf_name]
        
#         # Adjust color based on kappa_h
#         adjusted_color = adjust_color(base_color, kappa_h)

#         # Plot f_k vs shifted a^2 (x-axis)
#         plt.errorbar(m_Psi, f_k, xerr=m_Psi_err, yerr=f_k_err, fmt="o",
#                      label=f"{conf_name}, $\kappa _h$={kappa_h}", color=adjusted_color, capsize=5)

# # Labels and formatting
# plt.xlabel(r"$m_{\Psi}$ (GeV)")
# plt.ylabel(r"$f_k$ (GeV)")
# plt.title(r"$f_k$ vs. $m_{\Psi}$ for Different Ensemble")
# plt.legend()
# plt.grid()
# # Show plot
# plt.show()

# # Create figure
# plt.figure(figsize=(8, 5))

# # Loop through kappa_h values and configurations
# for conf_name in conf_names:
#     for kappa_h in kappa_hs:
#         key = (kappa_h, conf_name)
#         if key not in fit_results:
#             continue  # Skip missing data

#         # Extract values
#         phi = fit_results[key]["phi"]
#         phi_err = fit_results[key]["phi_err"]
#         m_Psi = fit_results[key]["m_Psi"]  /a * fminv_to_GEV # Extract m_Psi for shifting
#         m_Psi_err = fit_results[key]["m_Psi_err"]  /a * fminv_to_GEV 
#         # Get base color for configuration
#         base_color = conf_colors[conf_name]
        
#         # Adjust color based on kappa_h
#         adjusted_color = adjust_color(base_color, kappa_h)

#         # Plot f_k vs shifted a^2 (x-axis)
#         plt.errorbar(m_Psi, phi, xerr=m_Psi_err, yerr=phi_err, fmt="o",
#                      label=f"{conf_name}, $\kappa _h$={kappa_h}", color=adjusted_color, capsize=5)

# # Labels and formatting
# plt.xlabel(r"$m_{\Psi}$ (GeV)")
# plt.ylabel(r"$\phi$")
# plt.title(r"$\phi$ vs. $m_{\Psi}$ for Different Ensemble")
# plt.legend()
# plt.grid()
# # Show plot
# plt.show()

# # Create figure
# plt.figure(figsize=(8, 5))


# # Loop through kappa_h values and configurations
# for conf_name in conf_names:
#     for kappa_h in kappa_hs:
#         key = (kappa_h, conf_name)
#         if key not in fit_results:
#             continue  # Skip missing data

#         # Extract values
#         phi = fit_results[key]["phi2"]
#         phi_err = fit_results[key]["phi2_err"]
#         m_Psi = fit_results[key]["m_Psi"]  /a * fminv_to_GEV # Extract m_Psi for shifting
#         m_Psi_err = fit_results[key]["m_Psi_err"]  /a * fminv_to_GEV 
#         # Get base color for configuration
#         base_color = conf_colors[conf_name]
        
#         # Adjust color based on kappa_h
#         adjusted_color = adjust_color(base_color, kappa_h)

#         # Plot f_k vs shifted a^2 (x-axis)
#         plt.errorbar(m_Psi, phi, xerr=m_Psi_err, yerr=phi_err, fmt="o",
#                      label=f"{conf_name}, $\kappa _h$={kappa_h}", color=adjusted_color, capsize=5)

# # Labels and formatting
# plt.xlabel(r"$m_{\Psi}$ (GeV)")
# plt.ylabel(r"${\phi}^2$")
# plt.title(r"${\phi}^2$ vs. $m_{\Psi}$ for Different Ensemble")
# plt.legend()
# plt.grid()
# # Show plot
# plt.show()
