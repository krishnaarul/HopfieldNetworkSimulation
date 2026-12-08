# Hopfield Network Simulation
This is a repository containing code for simulating digital Hopfield Neural networks as well as analog Hopfield Neural Networks using SoC FPAA Parameters.

neuron.py and hopfield.py are required in the same directory for analog and digital simulations respectively, as they are used as libraries for the simulations. 

Parameters are typically near the top of each file

Overview:
    Analog:
        neuron.py - Sets up neuron equations and constants, prerequisite file
        4neuron_maxcut.py - Simulates an analog Hopfield network for solving MaxCut, requires neuron.py. Default is 4 neurons, but could theoretically be used for other graph sizes, as long as parameters are adjusted accordingly.
        
