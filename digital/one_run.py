import time

import matplotlib.pyplot as plt
import numpy as np
from hopfield import Network, Neuron, hebbian

plt.style.use('_mpl-gallery')

# make slideshow for next meeting
# investigate connectivity and how it affects 
# efficiency and num of steps to memory recall

#N number of neurons
N = 4

#how many random neuron update steps
num_steps = 20

#vector of neurons
v = []

#loop adding N neurons to v
for i in range(N):
    v.append(Neuron(-1.0))

#'memories' to choose connection weights from via Hebbian Learning
memories = [[1.0, -1.0, -1.0, 1.0], [-1.0, -1.0, -1.0, 1.0]]

#creates connection weight matrix T w/ hebbian learning
T = hebbian(N, memories)

#creates network object with neurons and connection weights
hnn = Network(v, T)

states = []

for k in range(num_steps + 1):
    current_state = hnn.states_array()
    print(f'{k}: ' + hnn.states_string(), "\n")

    states.append(current_state)

    hnn.update()
    time.sleep(0.01)

states = np.array(states)

fig, ax = plt.subplots()
steps = np.arange(num_steps + 1)
colors = ['red', 'blue', 'green', 'purple']

# How far apart overlapping neurons should be
spacing = 0.01

plot_states = np.zeros_like(states, dtype=float)

for k in range(len(steps)):
    for state in [-1, 1]:
        # Find neurons currently at this state
        indices = np.where(states[k, :] == state)[0]

        # Center the offsets around zero
        n = len(indices)
        offsets = (np.arange(n) - (n - 1) / 2) * spacing

        # Apply offsets
        for offset, i in zip(offsets, indices):
            plot_states[k, i] = state + offset

# Plot
for i in range(N):
    ax.step(
        steps,
        plot_states[:, i],
        where='post',
        linewidth=2,
        color=colors[i],
        label=f'Neuron {i + 1}'
    )

ax.set(
    xlim=(0, num_steps),
    ylim=(-1.4, 1.4),
    xticks=np.arange(0, num_steps + 1),
    yticks=[-1, 1],
    xlabel='Update Step',
    ylabel='State',
    title='Hopfield Network States'
)

ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()
