# Hopfield Network Simulation
This is a repository containing code for simulating digital Hopfield Neural networks as well as analog Hopfield Neural Networks using SoC FPAA Parameters.

neuron.py and hopfield.py are required in the same directory for analog and digital simulations respectively, as they are used as libraries for the simulations. 

Parameters are typically near the top of each file

Overview:
    
Analog:
> neuron.py - Sets up neuron equations and constants; prerequisite file

> 4neuron_maxcut.py - Simulates an analog Hopfield network for solving MaxCut. Default is 4 neurons, but could theoretically be used for other graph sizes, as long as other parameters (n, edges, V_Q) are adjusted accordingly.
        
Digital:
> hopfield.py - Sets up digital neurons, network, energy, and Hebbian learning; prerequisite file

> binary_strings.py - Code for string <-> binary operations; prerequisite file

> one_run.py - Associative memory: pure binary array patterns

> one_run_strings.py - Associative memory: strings

> one_run_maxcut.py - Sets up MaxCut problem and solves with digital network

> average_recall_time_strings.py - Solves associative memory many times to see average step count and energy change
