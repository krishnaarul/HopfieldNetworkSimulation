"""Equations for one analog Hopfield neuron on the SoC FPAA.

Each neuron has a + row and a - row of floating-gate (FG) transistors. Each row's total current is turned into a
voltage, and a transconductance amplifier (TA) compares the two voltages to set the output.
State of one neuron: Vp (+ row voltage), Vm (- row voltage), Vout (output voltage).
"""
import numpy as np

UT = 0.0258   #thermal voltage (V)
CL = 50e-15   #load capacitance at the TA output (F)
Vdd = 2.5     #supply voltage (V)
I_G = 10e-9   #scales the current out through the ground transistor - same as I_0


def input_fraction(Vin, k_eff):
    """Fraction of its programmed current an FG transistor passes: 1 when the input is at Vdd, ~0 when LOW."""
    return np.exp(k_eff * (np.clip(Vin, 0.0, Vdd) - Vdd) / UT)


def row_current_in(Vin, I_row, k_eff):
    """Total current into a row: every transistor's programmed current times its input fraction (KCL)."""
    return np.sum(I_row * input_fraction(Vin, k_eff))


def row_current_out(Vrow):
    """Current leaving a row through its ground transistor. Grows exponentially with the row voltage."""
    return I_G * np.exp(np.clip(Vrow/ UT, -60.0, 60.0))


def row_voltage(I_in):
    """Settled row voltage, where current in = current out (used for the starting state)."""
    return UT * np.log(I_in / I_G)


def neuron_rhs(Vp, Vm, Vout, Vin, Ip_row, Im_row, p):
    """The three differential equations of one neuron. Returns dVp/dt, dVm/dt, dVout/dt.
    Vin: voltages of all input lines. Ip_row, Im_row: programmed currents on the + and - rows. p: parameters."""
    m = len(Vin)  #number of input lines on each row

    #rows: current in minus current out charges the row capacitance (m lines, Cd each)
    dVp = (row_current_in(Vin, Ip_row, p["k_eff"]) - row_current_out(Vp)) / (m * p["Cd"])
    dVm = (row_current_in(Vin, Im_row, p["k_eff"]) - row_current_out(Vm)) / (m * p["Cd"])

    #output: the TA current charges CL. VA sets the gain; the output stops smoothly at 0 V and Vdd
    I = p["I_bias"] * np.tanh((Vp - Vm + p["V_Q"]) / p["VL"]) - p["I_bias"] * (Vout - Vdd / 2) / p["VA"]
    headroom = Vdd - Vout if I > 0 else Vout
    I = I * (1.0 - np.exp(np.clip(-headroom / UT, -60.0, 60.0)))
    dVout = I / CL
    return dVp, dVm, dVout