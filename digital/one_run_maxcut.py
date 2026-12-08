"""MaxCut on a digital Hopfield network with 0/1 neurons: weight -1 on every edge, random start, compare with the brute-force best cut."""
import itertools

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from hopfield import Network, Neuron, thresholds
from matplotlib.patches import Patch

# ---------- graph ----------
edges = [(1, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5), (4, 6), (5, 6)]  #6 node example
#edges = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]  #4 node fully connected
#edges = [(1, 2), (2, 3), (3, 4), (4, 1)]  #4 node square

N = max(max(e) for e in edges)  #number of nodes (neurons)
num_steps = 100                  #number of random single-neuron updates


def make_maxcut_weights(N, edges):
    """Weight matrix from the graph: -1 for every edge, 0 otherwise (no Hebbian learning)."""
    T = np.zeros((N, N))
    for (a, b) in edges:
        T[a - 1][b - 1] = -1
        T[b - 1][a - 1] = -1
    return T


def cut_edges(state, edges):
    """Edges whose two nodes are in different groups."""
    return [(a, b) for (a, b) in edges if state[a - 1] != state[b - 1]]


def cut_value(state, edges):
    """Number of cut edges."""
    return len(cut_edges(state, edges))


def brute_force_maxcut(N, edges):
    """Best possible cut, by trying every split (2^N of them)."""
    best_value, best_state = -1, None
    for bits in itertools.product([0, 1], repeat=N):
        value = cut_value(bits, edges)
        if value > best_value:
            best_value, best_state = value, bits
    return best_value, best_state


# ---------- run ----------
T = make_maxcut_weights(N, edges)
U = thresholds(T)  #T_i = -(number of edges on node i) / 2
optimal_value, optimal_state = brute_force_maxcut(N, edges)

start_state = [int(np.random.choice([0, 1])) for _ in range(N)]  #random starting split
hnn = Network([Neuron(start_state[i], U[i]) for i in range(N)], T)

states, energies, cut_values = [], [], []
for k in range(num_steps + 1):
    current_state = hnn.states_array()
    states.append(current_state)
    energies.append(hnn.energy())
    cut_values.append(cut_value(current_state, edges))
    hnn.update()

final_state = hnn.states_array()
cut = cut_edges(final_state, edges)
kept = [e for e in edges if e not in cut]

print("Final partition:", final_state)
print("Group 1:", [i + 1 for i in range(N) if final_state[i] == 1])
print("Group 2:", [i + 1 for i in range(N) if final_state[i] == 0])
print("Edges cut:", cut)
print("Edges kept (inside a group):", kept)
print("Final cut value:", len(cut))
print("Optimal cut value (brute force):", optimal_value)

# ---------- plots ----------
states = np.array(states)
steps = np.arange(num_steps + 1)

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 11), sharex=True)

#node groups over time: rows are nodes, columns are steps
cmap = plt.get_cmap('coolwarm')
ax1.imshow(states.T, aspect='auto', cmap=cmap, vmin=0, vmax=1, extent=[0, num_steps, N, 0])
ax1.set_ylabel('Node index')
ax1.set_title('Node Partition Over Time')
ax1.legend(handles=[Patch(color=cmap(0.0), label='0'), Patch(color=cmap(1.0), label='1')],
           title='Partition', loc='upper left', bbox_to_anchor=(1.01, 1.0))

#cut value over time
ax2.plot(steps, cut_values, color='steelblue', linewidth=2)
ax2.axhline(optimal_value, color='green', linestyle='--', linewidth=1, label='Optimal cut')
ax2.set_ylabel('Cut value')
ax2.grid(True, alpha=0.3)
ax2.legend()

#energy over time
ax3.plot(steps, energies, color='purple', linewidth=2)
ax3.set_xlabel('Update Step')
ax3.set_ylabel('Energy')
ax3.grid(True, alpha=0.3)
plt.tight_layout()

#final graph: node colour = group, dashed green = cut edges
G = nx.Graph()
G.add_nodes_from(range(1, N + 1))
G.add_edges_from(edges)
pos = nx.spring_layout(G, seed=1)
node_colors = ['tab:red' if final_state[node - 1] == 1 else 'tab:blue' for node in G.nodes]

plt.figure(figsize=(6, 6))
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=600)
nx.draw_networkx_labels(G, pos, font_color='white')
nx.draw_networkx_edges(G, pos, edgelist=kept, width=1.5)
nx.draw_networkx_edges(G, pos, edgelist=cut, width=2.5, edge_color='green', style='dashed')
plt.axis('off')
plt.title(f"Cut value: {len(cut)}")
plt.show()
