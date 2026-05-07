import numpy as np
import matplotlib.pyplot as plt
import warnings
import pickle
warnings.filterwarnings("ignore")
import function_kaon as tb
import matplotlib.colors as mcolors

# Ensemble list
List = [
    ["B451", 500, 0.136981, 0.136409, 64,  [10, 12, 14,],    0.075, 32],
    ["B452", 400, 0.137045, 0.136378, 64,  [10, 12, 14, 16], 0.075, 32],
    ["N450", 280, 0.137099, 0.136353, 128, [10, 12, 14, 16], 0.075, 48],
    ["N304", 420, 0.137079, 0.136665, 128, [15, 18, 21, 24], 0.049, 48],
    ["N305", 250, 0.137025, 0.136676, 128, [15, 18, 21, 24], 0.049, 48],
]

i = 3
latt_space = List[i][6]
Lx = List[i][7]
conf_name = List[i][0]
Lt = List[i][4]
Nconf = List[i][1]
kappa_l = str(List[i][2])
kappa_s = str(List[i][3])
tau_es = List[i][5]
fminv_to_GEV = 1/5.068
Ntau = 15
cutdata = 0

"""Excited state contamination"""
# fitting model
def con_fun(x, *a):
    return a[0]

def exp_fun(x,*a):
    return a[0] + a[1]*np.exp(-1*a[2]*x)

bounds = [(0,np.inf)]
p0 = [1e-5]

# load the fitting result from 2pt correlator
dir = "kaon_result/"
name = conf_name + "GEVP_OP_fitting_result.pickle"

with open(dir + name, 'rb') as f:
    fitting_result = pickle.load(f)

eigenvectors = fitting_result["eigenvector"]
OPfitting_exponential = fitting_result["exponential"]

#define the directory of input data
three_pt_dir = conf_name + "/"
kappa_hs = ["0.104000","0.115000","0.124500"]

"""kaon hardronic amplitude (R) - 3pt data analysis"""
R_im_odd, R_re_odd, R_im_eve, R_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
MR_im_odd, MR_re_odd, MR_im_eve, MR_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
BR_im_odd, BR_re_odd, BR_im_eve, BR_re_eve = [np.zeros((len(kappa_hs), Ntau)).tolist() for _ in range(4)]
Odd_im, Even_im, Odd_re, Even_re = [np.zeros((len(kappa_hs), Ntau, len(tau_es))) for _ in range(4)]
Odd_im_b, Even_im_b, Odd_re_b, Even_re_b = [np.zeros((len(kappa_hs), Ntau, len(tau_es), 4*Nconf)) for _ in range(4)]
R = np.zeros((len(kappa_hs), Ntau, len(tau_es), 4))
R_b = np.zeros((len(kappa_hs), Ntau, len(tau_es), 4, 4*Nconf))
for i, kappa_h in enumerate(kappa_hs):
    three_pt_data = tb.hadronic_tensor(three_pt_dir, kappa_l, kappa_s, kappa_h, Nconf, Lt, tau_es, fitting_result)
    for tau in range(Ntau):
        for t_e in range(len(tau_es)):
            R[i][tau][t_e] = 1*three_pt_data.R[t_e,:,-tau]
            R_b[i][tau][t_e] = 1*three_pt_data.R_b[t_e,:,:,-tau]
            Odd_im[i][tau][t_e] = 1*three_pt_data.im_odd[t_e][0][-tau]
            Even_im[i][tau][t_e] = 1*three_pt_data.im_even[t_e][0][-tau]
            Odd_im_b[i][tau][t_e] = 1*three_pt_data.im_odd_b[t_e][0][:,-tau]
            Even_im_b[i][tau][t_e] = 1*three_pt_data.im_even_b[t_e][0][:,-tau]
            Odd_re[i][tau][t_e] = -1*three_pt_data.re_odd[t_e][0][-tau]
            Even_re[i][tau][t_e] = -1*three_pt_data.re_even[t_e][0][-tau]
            Odd_re_b[i][tau][t_e] = -1*three_pt_data.re_odd_b[t_e][0][:,-tau]
            Even_re_b[i][tau][t_e] = -1*three_pt_data.re_even_b[t_e][0][:,-tau]
        if tau >= cutdata-1:
            R_re_odd[i][tau] = tb.Fit_cov(con_fun, np.array(tau_es)[2:], Odd_re[i][tau][2:], Odd_re_b[i][tau][2:][:], bounds=bounds, p0=p0)
            R_re_eve[i][tau] = tb.Fit_cov(con_fun, np.array(tau_es)[2:], Even_re[i][tau][2:], Even_re_b[i][tau][2:][:], bounds=bounds, p0=p0)
            R_im_odd[i][tau] = tb.Fit_cov(con_fun, np.array(tau_es)[1:], Odd_im[i][tau][1:], Odd_im_b[i][tau][1:][:], bounds=bounds, p0=p0)
            R_im_eve[i][tau] = tb.Fit_cov(con_fun, np.array(tau_es)[1:], Even_im[i][tau][1:], Even_im_b[i][tau][1:][:], bounds=bounds, p0=p0)

            MR_re_odd[i][tau] = R_re_odd[i][tau].res[0]
            MR_re_eve[i][tau] = R_re_eve[i][tau].res[0]
            MR_im_odd[i][tau] = R_im_odd[i][tau].res[0]
            MR_im_eve[i][tau] = R_im_eve[i][tau].res[0]
            
            BR_re_odd[i][tau] = np.array(R_re_odd[i][tau].boots_res)[:,0]
            BR_re_eve[i][tau] = np.array(R_re_eve[i][tau].boots_res)[:,0]
            BR_im_odd[i][tau] = np.array(R_im_odd[i][tau].boots_res)[:,0]
            BR_im_eve[i][tau] = np.array(R_im_eve[i][tau].boots_res)[:,0]

#%%
"""showing excited state contamination"""     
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
"""kaon hardronic amplitude (R) - tree level OPE fitting"""
Ek = OPfitting_exponential[1].best_fit.res[0]
q3 = 1 * 2 *np.pi /Lx
qsquare = 1.25 * 2 *np.pi /Lx * 2 *np.pi /Lx
pq = 0.5 * 2 *np.pi /Lx * 2 *np.pi /Lx
af = latt_space
beta = fminv_to_GEV

def R_even_im_fun_tree(t, *a):
    A = a[0] * 2 * Ek * q3
    #Ephi = (a[1]**2 - qsquare)**0.5# Epsi**2 = mphi**2 - q**2
    Ephi = a[1]
    C0 = (A/2/Ephi)*np.exp(-Ephi*t)
    return C0

for h, kappa_h in enumerate(kappa_hs):
    fit_even_im = tb.Fit_cov(R_even_im_fun_tree, np.array(range(Ntau))[cutdata:], np.array(MR_im_eve[h][cutdata:]), np.array(BR_im_eve[h][cutdata:]), maxfev=100000, p0 = [1e-5,1e-5], bounds= [(0,100),(0,100)])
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

    fit_even_re = tb.Fit_cov(R_even_re_fun_tree, np.array(range(Ntau))[cutdata:], np.array(MR_re_eve[h][cutdata:]), np.array(BR_re_eve[h][cutdata:]), maxfev=100000, p0 = [1e-5], bounds= [(1e-10,100)])
    fit_odd_im = tb.Fit_cov(R_odd_im_fun_tree, np.array(range(Ntau))[cutdata:], np.array(MR_im_odd[h][cutdata:]), np.array(BR_im_odd[h][cutdata:]), maxfev=100000, p0 = [1e-5], bounds= [(1e-14,100)])
    fit_odd_re = tb.Fit_cov(R_odd_re_fun_tree, np.array(range(Ntau))[cutdata:], np.array(MR_re_odd[h][cutdata:]), np.array(BR_re_odd[h][cutdata:]), maxfev=100000, p0 = [1e-5], bounds= [(1e-14,100)])

    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{even,Im}$" + " for kappa_h={}".format(kappa_h))
    ax.plot(np.array(range(Ntau))[cutdata:], R_even_im_fun_tree(np.array(range(Ntau))[cutdata:], *fit_even_im.res), 'r-',
            label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\chi^2$: %4f' %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                    ,(fit_even_im.res[1]**2 - qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 - qsquare)**0.5/af/beta)
                                                                                    ,fit_even_im.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_im_eve[h][cutdata:], tb.Bootstrap_erro(BR_im_eve[h][cutdata:],1), linestyle = '', color = 'blue'
                , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("tree_level_fitting/" + conf_name + "$R_{even,Im}$" + " for kappa_h={}.png".format(kappa_h))

    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{even,Re}$" + " for kappa_h={}".format(kappa_h))
    ax.plot(np.array(range(Ntau))[cutdata:], R_even_re_fun_tree(np.array(range(Ntau))[cutdata:], *fit_even_re.res), 'r-',
            label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\phi^2$=%4f +- %4f \n$\chi^2$: %4f' 
                                                                                    %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                    ,(fit_even_im.res[1]**2 - qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 - qsquare)**0.5/af/beta)
                                                                                    ,fit_even_re.res[0],tb.Bootstrap_erro(np.array(fit_even_re.boots_res)[:,0])
                                                                                    ,fit_even_re.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_re_eve[h][cutdata:], tb.Bootstrap_erro(BR_re_eve[h][cutdata:],1), linestyle = '', color = 'blue'
                , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("tree_level_fitting/" + conf_name + "$R_{even,Re}$" + " for kappa_h={}.png".format(kappa_h))

    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{odd,Im}$" + " for kappa_h={}".format(kappa_h))
    ax.plot(np.array(range(Ntau))[cutdata:], R_odd_im_fun_tree(np.array(range(Ntau))[cutdata:], *fit_odd_im.res), 'r-',
            label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\phi$=%4f +- %4f \n$\chi^2$: %4f' 
                                                                                    %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                    ,(fit_even_im.res[1]**2 - qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 - qsquare)**0.5/af/beta)
                                                                                    ,fit_odd_im.res[0],tb.Bootstrap_erro(np.array(fit_odd_im.boots_res)[:,0])
                                                                                    ,fit_odd_im.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_im_odd[h][cutdata:], tb.Bootstrap_erro(BR_im_odd[h][cutdata:],1), linestyle = '', color = 'blue'
                , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("tree_level_fitting/" + conf_name + "$R_{odd,Im}$" + " for kappa_h={}.png".format(kappa_h))

    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 150)
    plt.grid(color = 'gray', linestyle = '--', linewidth = 1)
    plt.title("$R_{odd,Re}$" + " for kappa_h={}".format(kappa_h))
    ax.plot(np.array(range(Ntau))[cutdata:], R_odd_re_fun_tree(np.array(range(Ntau))[cutdata:], *fit_odd_re.res), 'r-',
            label='fit: \n$f_k$=%4f +- %4f MeV\n$m_\Psi$=%4f +- %4f GeV\n$\phi$=%4f +- %4f \n$\chi^2$: %4f' 
                                                                                    %(fit_even_im.res[0]/af/beta*1000,tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0]/af/beta*1000)
                                                                                    ,(fit_even_im.res[1]**2 - qsquare)**0.5/af/beta,tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 - qsquare)**0.5/af/beta)
                                                                                    ,fit_odd_re.res[0],tb.Bootstrap_erro(np.array(fit_odd_re.boots_res)[:,0])
                                                                                    ,fit_odd_re.chi))
    ax.errorbar(np.array(range(Ntau))[cutdata:], MR_re_odd[h][cutdata:], tb.Bootstrap_erro(BR_re_odd[h][cutdata:],1), linestyle = '', color = 'blue'
                , marker = 's', ms = 2, label = 'data')
    plt.legend(loc = 0)
    plt.savefig("tree_level_fitting/" + conf_name + "$R_{odd,Re}$" + " for kappa_h={}.png".format(kappa_h))
    #Save the fit results to a file
    with open(dir + conf_name + "tree_fit_results_kappa_h_{}.txt".format(kappa_h), "w") as f:
        f.write("Fit results for kappa_h = {}\n".format(kappa_h))
        f.write("f_k = {} +/- {}\n".format(fit_even_im.res[0], tb.Bootstrap_erro(np.array(fit_even_im.boots_res)[:,0])))
        f.write("m_Psi = {} +/- {}\n".format((fit_even_im.res[1]**2 - qsquare)**0.5, tb.Bootstrap_erro((np.array(fit_even_im.boots_res)[:,1]**2 + qsquare)**0.5)))
        f.write("chi^2 = {}\n".format(fit_even_im.chi))
        f.write("phi^2 = {} +/- {}\n".format(fit_even_re.res[0], tb.Bootstrap_erro(np.array(fit_even_re.boots_res)[:,0])))
        f.write("chi^2 = {}\n".format(fit_even_re.chi))
        f.write("phi = {} +/- {}\n".format(fit_odd_im.res[0], tb.Bootstrap_erro(np.array(fit_odd_im.boots_res)[:,0])))
        f.write("chi^2 = {}\n".format(fit_odd_im.chi))
        f.write("phi~ = {} +/- {}\n".format(fit_odd_re.res[0], tb.Bootstrap_erro(np.array(fit_odd_re.boots_res)[:,0])))
        f.write("chi^2 = {}\n".format(fit_odd_re.chi))
#%%
# Load the fit results from the files
conf_names = ["B451", "B452", "N450", "N304", "N305"]
fit_results = {}
for kappa_h in kappa_hs:
    for i_conf, conf_name in enumerate(conf_names):
        file_name = dir + conf_name + "tree_fit_results_kappa_h_{}.txt".format(kappa_h)
        with open(file_name, "r") as f:
            lines = f.readlines()
            fit_results[(kappa_h, conf_name)] = {}
            for line in lines:
                if line.startswith("f_k = "):
                    fit_results[(kappa_h, conf_name)]["f_k"] = float(line.split("=")[1].split("+/-")[0])
                    fit_results[(kappa_h, conf_name)]["f_k_err"] = float(line.split("+/-")[1])
                elif line.startswith("m_Psi = "):
                    fit_results[(kappa_h, conf_name)]["m_Psi"] = float(line.split("=")[1].split("+/-")[0])
                    fit_results[(kappa_h, conf_name)]["m_Psi_err"] = float(line.split("+/-")[1])
                elif line.startswith("phi^2 = "):
                    fit_results[(kappa_h, conf_name)]["phi2"] = float(line.split("=")[1].split("+/-")[0])
                    fit_results[(kappa_h, conf_name)]["phi2_err"] = float(line.split("+/-")[1])
                elif line.startswith("phi = "):
                    fit_results[(kappa_h, conf_name)]["phi"] = float(line.split("=")[1].split("+/-")[0])
                    fit_results[(kappa_h, conf_name)]["phi_err"] = float(line.split("+/-")[1])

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
        m_Psi = fit_results[key]["m_Psi"]
        m_Psi_err = fit_results[key]["m_Psi_err"] 
        a = List[conf_names.index(conf_name)][6]  # Extract lattice spacing
        a_m_Psi_sq = (m_Psi) ** 2  # Compute (a m_Psi)^2
        a_m_Psi_sq_err = m_Psi * m_Psi_err
        m_Psi_inv = 1 / m_Psi  * a / fminv_to_GEV# Compute m_Psi^{-1}
        m_Psi_inv_err = m_Psi_err / (m_Psi**2)  * a / fminv_to_GEV# Error propagation
        base_color = conf_colors[conf_name]  # Base color for configuration
        color = adjust_color(base_color, kappa_h)
        # Plot
        plt.errorbar(a_m_Psi_sq, m_Psi_inv, xerr=a_m_Psi_sq_err, yerr=m_Psi_inv_err, fmt="o",
                     label=f"{conf_name},$\kappa _h$={kappa_h}",color=color, capsize=5)

# Labels and formatting
plt.xlabel("${(am_{\Psi})}^2$")
plt.ylabel("${m_{\Psi}}^{-1}$ (${GeV}^{-1}$)")
plt.title("${m_{\Psi}}^{-1}$ vs. ${(am_{\Psi})}^2$ for Different Ensemble")
# Move legend outside the plot (upper right)
plt.legend(fontsize=12)#, bbox_to_anchor=(1.2, 1))

# Adjust layout to fit the legend
plt.tight_layout()
plt.grid()
# Show plot
plt.show()

# Create figure
plt.figure(figsize=(8, 5))

# Loop through kappa_h values and configurations
for conf_name in conf_names:
    for kappa_h in kappa_hs:
        key = (kappa_h, conf_name)
        if key not in fit_results:
            continue  # Skip missing data

        # Extract values
        a = List[conf_names.index(conf_name)][6]  # Extract lattice spacing
        a_squared = a ** 2  # Compute a^2
        f_k = fit_results[key]["f_k"] /a * fminv_to_GEV
        f_k_err = fit_results[key]["f_k_err"] /a * fminv_to_GEV
        m_Psi = fit_results[key]["m_Psi"]  /a * fminv_to_GEV # Extract m_Psi for shifting
        
        
        # Shift x-axis (a^2) by subtracting m_Psi
        shifted_a_squared = a_squared - shift * m_Psi + shift_back # Subtract m_Psi from a^2

        # Get base color for configuration
        base_color = conf_colors[conf_name]
        
        # Adjust color based on kappa_h
        adjusted_color = adjust_color(base_color, kappa_h)

        # Plot f_k vs shifted a^2 (x-axis)
        plt.errorbar(shifted_a_squared, f_k, yerr=f_k_err,
                     label=f"{conf_name}, " +"$m_{\Psi}$: " + f"{m_Psi:.3f} (GeV)", color=adjusted_color, fmt=conf_markers[conf_name], markersize=7, capsize=5)

        # Add m_Psi value as annotation inside the plot for each point
        # plt.text(shifted_a_squared, f_k, "$m_{\Psi}$:" + f"{m_Psi:.3f}", color=adjusted_color, fontsize=12,
        #          ha='right', va='bottom')  # Adjust position for better readability
# Labels and formatting
plt.xlabel(r"$a^2$ (${fm}^2$)")
plt.ylabel(r"$f_k$ (GeV)")
plt.title(r"$f_k$ vs. $(a^2)$ for Different Ensemble")
plt.legend(fontsize=22)
plt.grid()
plt.xlim((0,0.008))
# Add "Preliminary" label to the plot in the center
plt.text(plt.xlim()[0] + (plt.xlim()[1] - plt.xlim()[0]) / 2,
         plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) / 2,
         "Preliminary", fontsize=48, color='gray', alpha=0.6,
         ha='center', va='center', fontweight='bold')
# Show plot
plt.show()

# Create figure
plt.figure(figsize=(8, 5))

# Loop through kappa_h values and configurations
for conf_name in conf_names:
    for kappa_h in kappa_hs:
        key = (kappa_h, conf_name)
        if key not in fit_results:
            continue  # Skip missing data

        # Extract values
        phi = fit_results[key]["phi"]
        phi_err = fit_results[key]["phi_err"]
        a = List[conf_names.index(conf_name)][6]  # Extract lattice spacing
        m_Psi = fit_results[key]["m_Psi"] /a * fminv_to_GEV  # Extract m_Psi for shifting
        a_squared = a ** 2  # Compute a^2
        
        # Shift x-axis (a^2) by subtracting m_Psi
        shifted_a_squared = a_squared - shift * m_Psi + shift_back  # Subtract m_Psi from a^2

        # Get base color for configuration
        base_color = conf_colors[conf_name]
        
        # Adjust color based on kappa_h
        adjusted_color = adjust_color(base_color, kappa_h)

        # Plot phi vs shifted a^2 (x-axis)
        plt.errorbar(shifted_a_squared, phi, yerr=phi_err, fmt=conf_markers[conf_name], markersize=7,
                     label=f"{conf_name}, " +"$m_{\Psi}$: " + f"{m_Psi:.3f} (GeV)", color=adjusted_color, capsize=5)

        # Add m_Psi value as annotation inside the plot for each point
        # plt.text(shifted_a_squared, phi, "$m_{\Psi}$:" + f"{m_Psi:.3f}", color=adjusted_color, fontsize=12,
        #          ha='right', va='bottom')  # Adjust position for better readability

# Labels and formatting
plt.xlabel(r"$a^2$ (${fm}^2$)")
plt.ylabel(r"$\langle \phi \rangle$")
plt.title(r"First Moment $\langle \phi \rangle$ vs. $(a^2)$ for Different Ensemble")
plt.legend(fontsize=22)
plt.grid()
plt.xlim((0,0.008))
# Add "Preliminary" label to the plot in the center
plt.text(plt.xlim()[0] + (plt.xlim()[1] - plt.xlim()[0]) / 2,
         plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) / 2,
         "Preliminary", fontsize=48, color='gray', alpha=0.6,
         ha='center', va='center', fontweight='bold')
# Show plot
plt.show()

plt.figure(figsize=(8, 5))
# Loop through kappa_h values and configurations
for conf_name in conf_names:
    for kappa_h in kappa_hs:
        key = (kappa_h, conf_name)
        if key not in fit_results:
            continue  # Skip missing data

        # Extract values
        phi = fit_results[key]["phi2"]
        phi_err = fit_results[key]["phi2_err"]
        a = List[conf_names.index(conf_name)][6]  # Extract lattice spacing
        m_Psi = fit_results[key]["m_Psi"] /a * fminv_to_GEV  # Extract m_Psi for shifting
        a_squared = a ** 2  # Compute a^2
        
        # Shift x-axis (a^2) by subtracting m_Psi
        shifted_a_squared = a_squared - shift * m_Psi + shift_back # Subtract m_Psi from a^2

        # Get base color for configuration
        base_color = conf_colors[conf_name]
        
        # Adjust color based on kappa_h
        adjusted_color = adjust_color(base_color, kappa_h)

        # Plot phi^2 vs shifted a^2 (x-axis)
        plt.errorbar(shifted_a_squared, phi, yerr=phi_err, fmt=conf_markers[conf_name], markersize=7,
                     label=f"{conf_name}, " +"$m_{\Psi}$: " + f"{m_Psi:.3f} (GeV)", color=adjusted_color, capsize=5)

        # Add m_Psi value as annotation inside the plot for each point
        # plt.text(shifted_a_squared, phi, "$m_{\Psi}$:" + f"{m_Psi:.3f}", color=adjusted_color, fontsize=12,
        #          ha='right', va='bottom')  # Adjust position for better readability
# Labels and formatting
plt.xlabel(r"$a^2$ (${fm}^2$)")
plt.ylabel(r"$\langle {\phi}^2 \rangle$")
plt.title(r"Second Moment $\langle {\phi}^2 \rangle$ vs. $(a^2)$ for Different Ensemble")
plt.legend(fontsize=22)
plt.grid()
plt.xlim((0,0.008))
# Add "Preliminary" label to the plot in the center
plt.text(plt.xlim()[0] + (plt.xlim()[1] - plt.xlim()[0]) / 2,
         plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) / 2,
         "Preliminary", fontsize=48, color='gray', alpha=0.6,
         ha='center', va='center', fontweight='bold')
# Show plot
plt.show()
