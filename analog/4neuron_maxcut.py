"""MaxCut on the SoC FPAA: simulation of analog Hopfield neurons.

Set the graph with n and edges below. Input 1 is held HIGH, which forces every neuron LOW. 
At t = 0 it is released and the network runs on its own.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import EngFormatter
from neuron import Vdd, neuron_rhs, row_current_in, row_voltage
from scipy.integrate import solve_ivp

print("\n")
# ---------- graph ----------
this_run = "4N6E" #Affects naming of graph and plot output pngs; Will overwrite files with same naming
n = 4

typed_edges = [(1, 2), (1, 3), (1, 4), (2, 3), (3, 4), (2, 4)]  #node pairs, counting from 1

edges = [(i - 1, j - 1) for i, j in typed_edges]  #same pairs counting from 0, used by the code

t_end = 5e-6  #simulate until 5 us after the release
thres = 1.25  #read-out threshold (V): above = 1, below = 0

# ---------- parameters ----------
P = {"Cd": 50e-15,      #capacitance of each input line (F)
     "k_eff": 0.73,     #how strongly an input voltage controls its FG transistor
     "I_bias": 10e-6,   #TA bias current (A)
     "VA": 15.0,        #sets the amplifier's gain (V)
     "VL": 0.7}         #amplifier input range (V)
V_Q = [-0.005, -0.01, -0.015, -0.02]  #amplifier input offset of each neuron (V)

# ---------- forcing input (input 1) ----------
V_ext_high, V_ext_low = 2.5, 0.33  #V
t_fall = 0.07e-6                   #falls in 70 ns after the release at t = 0


def V_ext(t):
    return V_ext_high + (V_ext_low - V_ext_high) * np.clip(t / t_fall, 0.0, 1.0)


# ---------- CAB weight matrix, built from the graph (A) ----------
#rows: n1 +, n1 -, n2 +, n2 -, ...   columns: input 1 (forcing), bias, n1, n2, ...
def make_CAB(n, edges, unit=100e-9, zero=1e-12, force=2e-6):
    CAB = np.full((2 * n, n + 2), zero)  #1e-12 A means "0"
    CAB[1::2, 0] = force                 #forcing input: 2 uA on every - row
    degree = np.zeros(n)
    for i, j in edges:
        CAB[2 * i + 1, 2 + j] = unit     #edge: 100 nA on the - row of both neurons
        CAB[2 * j + 1, 2 + i] = unit
        degree[i] += 1
        degree[j] += 1
    CAB[0::2, 1] = degree / 2 * unit     #bias = (number of edges) / 2, on the + row
    return CAB


CAB = make_CAB(n, edges)
Ip_rows, Im_rows = CAB[0::2], CAB[1::2]  #+ rows and - rows
params = []  #parameters of each neuron: the shared ones in P, plus its own offset
for i in range(n):
    p = P.copy()
    p["V_Q"] = V_Q[i]
    params.append(p)

eng = EngFormatter(unit="A")
print("CAB Matrix: \n")
for row in CAB:
    print("  ".join(f"{eng(v):>8}" for v in row))
    
print("\n")

# ---------- simulation ----------
def inputs(t, Vout):
    """Voltages of the input lines: forcing input, bias (Vdd), then the neuron outputs."""
    return np.concatenate([[V_ext(t), Vdd], Vout])


def network_rhs(t, y):
    """3 equations per neuron: Vp, Vm and Vout, all coupled through the neuron outputs."""
    Vp, Vm, Vout = y[:n], y[n:2 * n], y[2 * n:]
    Vin = inputs(t, Vout)
    d = np.array([neuron_rhs(Vp[i], Vm[i], Vout[i], Vin, Ip_rows[i], Im_rows[i], params[i]) for i in range(n)])
    return np.concatenate([d[:, 0], d[:, 1], d[:, 2]])


def simulate(t_start=-5e-6):
    """Start in the forced state (all outputs at 0 V, rows settled) and solve with RK45."""
    Vout0 = np.zeros(n)
    Vin0 = inputs(t_start, Vout0)
    Vp0 = [row_voltage(row_current_in(Vin0, Ip_rows[i], P["k_eff"])) for i in range(n)]
    Vm0 = [row_voltage(row_current_in(Vin0, Im_rows[i], P["k_eff"])) for i in range(n)]
    sol = solve_ivp(network_rhs, (t_start, t_end), np.concatenate([Vp0, Vm0, Vout0]), method="RK45",
                    t_eval=np.linspace(t_start, t_end, 4000), rtol=1e-6, atol=1e-9, max_step=0.05e-6)
    return sol.t, sol.y[2 * n:]



def draw_graph(ax, edges, x):
    """Draw the graph. Filled node = 1 (HIGH), white node = 0 (LOW). Cut edges are orange and dashed."""
    angle = np.pi / 2 + np.pi / n - 2 * np.pi * np.arange(n) / n
    px, py = np.cos(angle), np.sin(angle)
    for i, j in edges:
        cut = x[i] != x[j]
        ax.plot([px[i], px[j]], [py[i], py[j]], color="C1" if cut else "0.3", ls="--" if cut else "-", lw=2, zorder=1)
    for i in range(n):
        ax.scatter(px[i], py[i], s=500, color="C0" if x[i] else "white", edgecolors="C0", linewidths=2, zorder=2)
        ax.text(px[i], py[i], str(i + 1), ha="center", va="center", color="white" if x[i] else "black", fontsize=10, zorder=3)
    cut = sum(x[i] != x[j] for i, j in edges)
    state = "".join(map(str, x))
    ax.set_title(f"Final state {state}, cut {cut} of {len(edges)}")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4)


# ---------- run and plot ----------
if __name__ == "__main__":
    t, Vout = simulate()
    x = (Vout[:, -1] > thres).astype(int)
    cut = sum(x[i] != x[j] for i, j in edges)
    state = "".join(map(str, x))
    volts = ", ".join(f"{v:.3f}" for v in Vout[:, -1])
    print(f"Final state {state},\nCut {cut} of {len(edges)},\nFinal Vout (V) = {volts}")

    shift = np.linspace(-0.03, 0.03, n).reshape(n, 1)  #small vertical shift per trace (plot only)
    Vplot = Vout + shift

    #figure 1: simulation -> <this_run>.png
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    for i in range(n):
        ax1.plot(t * 1e6, Vplot[i], color=f"C{i}", label=f"n{i + 1}")
    ax1.axhline(thres, color="0.6", ls="--", lw=0.8)
    ax1.set_xlim(0, t_end * 1e6); ax1.set_xlabel("time after release (us)"); ax1.set_ylabel("neuron output (V)")
    ax1.set_title("Simulation"); ax1.grid(alpha=0.3); ax1.legend()
    fig1.tight_layout()
    fig1.savefig(f"{this_run}.png", dpi=200)

    #figure 2: graph with the final cut -> <this_run>_graph.png
    fig2, ax2 = plt.subplots(figsize=(3.2, 3.2))
    draw_graph(ax2, edges, x)
    fig2.tight_layout()
    fig2.savefig(f"{this_run}_graph.png", dpi=200)


    plt.show()
