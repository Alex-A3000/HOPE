# -*- coding: utf-8 -*-
"""
Created on Sun Feb 16 21:36:45 2025

@author: s9503
"""
import numpy as np

Ncfg=1
Lt=1
Nsou=24

spacingt=24
spacing=24

# Define start and end points for loops
startX=0
startY=0
startZ=0
startT=0

endX=1
endY=1
endZ=1
endT=2

# Define offsets for each dimension (odd)
x0_o=0
y0_o=0
z0_o=0
t0_o=24

# Define offsets for each dimension (even)
x0_e=12
y0_e=12
z0_e=12
t0_e=24

# Define filename
Gamma = ["15-15","15-7","7-15","7-7"]
kappa_1 = "0.136981"
kappa_2 = "0.136409"
moment_sink = "000"
moment1_sink = ["100","010","001","-100","0-10","00-1"]
smearing = ["90"]

def filename_2pt(gamma, kappa_1, kappa_2, moment_sink, sink_sm, source_sm, cfgi, cfgf):
    return "correlator-"+gamma+"-"+kappa_1+"-"+kappa_2+"-"+moment_sink+"-gs"+sink_sm+"-gs"+source_sm+"-"+str(cfgi)+"-"+str(cfgf)+"-1.dat"

for gamma in Gamma:
    for sink_sm in smearing:
        for source_sm in smearing:
            Data = np.zeros((Ncfg*Lt,2))
            Data1 = np.zeros((Ncfg*Lt,2))
            for x in range(startX, endX + 1):
                for y in range(startY, endY + 1):
                    for z in range(startZ, endZ + 1):
                        for t in range(startT, endT + 1):
                            data = []
                            for cfg in range(Ncfg):
                                configini = cfg + 1
                                configfin = configini
                                
                                if configini % 2 == 0:
                                    # Calculate positions with offsets
                                    posX = spacing * x + x0_e
                                    posY = spacing * y + y0_e
                                    posZ = spacing * z + z0_e
                                    posT = spacingt * t + t0_e
                                else:
                                    # Calculate positions with offsets
                                    posX = spacing * x + x0_o
                                    posY = spacing * y + y0_o
                                    posZ = spacing * z + z0_o
                                    posT = spacingt * t + t0_o

                                dir_name = f"{posX}-{posY}-{posZ}-{posT}"
                                filename=filename_2pt(gamma, kappa_1, kappa_2, moment_sink, sink_sm, source_sm, configini, configfin)
                                adata = np.loadtxt("souce/"+dir_name+"/2pt_data/"+f"{configini}-{configfin}/"+filename)
                                adata = np.roll(adata, -posT, 0)
                                data.append(adata)
                                
                            Data += np.reshape(np.array(data),(Ncfg*Lt,2))
                            
                            for mom in moment1_sink:
                                data1 = []
                                for cfg in range(Ncfg):
                                    configini = cfg + 1
                                    configfin = configini
                                    
                                    if configini % 2 == 0:
                                        # Calculate positions with offsets
                                        posX = spacing * x + x0_e
                                        posY = spacing * y + y0_e
                                        posZ = spacing * z + z0_e
                                        posT = spacingt * t + t0_e
                                    else:
                                        # Calculate positions with offsets
                                        posX = spacing * x + x0_o
                                        posY = spacing * y + y0_o
                                        posZ = spacing * z + z0_o
                                        posT = spacingt * t + t0_o

                                    dir_name = f"{posX}-{posY}-{posZ}-{posT}"
                                    filename=filename_2pt(gamma, kappa_1, kappa_2, mom, sink_sm, source_sm, configini, configfin)
                                    adata = np.loadtxt("souce/"+dir_name+"/2pt_data/"+f"{configini}-{configfin}"+filename)
                                    adata = np.roll(adata, -posT, 0)
                                    data1.append(adata)
                                
                                Data1 += np.reshape(np.array(data1),(Ncfg*Lt,2))
                                
            np.savetxt("average_data/2pt_data/correlator-"+gamma+"-"+kappa_1+"-"+kappa_2+"-"+moment_sink+"-gs"+sink_sm+"-gs"+source_sm+".dat", Data/Nsou)
            np.savetxt("average_data/2pt_data/correlator-"+gamma+"-"+kappa_1+"-"+kappa_2+"-"+moment1_sink[0]+"-gs"+sink_sm+"-gs"+source_sm+".dat", Data1/Nsou)