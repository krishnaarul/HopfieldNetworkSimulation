"""Associative memory with 0/1 neurons: store words with the Hebbian rule, start from a corrupted word and let the network recall."""
import binary_strings
import matplotlib.pyplot as plt
import numpy as np
from hopfield import Network, Neuron, hebbian, thresholds
from matplotlib.patches import Patch

plt.style.use('_mpl-gallery')

# ---------- setup ----------
memory_strings = ["hebbian", "krishna"]  #stored memories
start_string = "lxerbvn"                 #corrupted starting string
num_steps = 200                          #number of random single-neuron updates

if len(start_string) != len(memory_strings[0]):
    raise ValueError("Given memories and start string must match length")

memories = [binary_strings.string_to_pattern(s) for s in memory_strings]
str_length = len(memory_strings[0])
N = str_length * 8  #8 neurons per character

start_state = binary_strings.string_to_pattern(start_string)
T = hebbian(N, memories)  #weights from the stored memories
U = thresholds(T)         #threshold of each neuron
hnn = Network([Neuron(start_state[i], U[i]) for i in range(N)], T)

# ---------- run ----------
states = []
energies = []
for k in range(num_steps + 1):
    current_state = hnn.states_array()
    print(f'{k}: ' + binary_strings.pattern_to_string(current_state))
    states.append(current_state)
    energies.append(hnn.energy())
    hnn.update()

final_state = hnn.states_array()
print("\nFinal recovered string:", binary_strings.pattern_to_string(final_state))

# ---------- how many characters are correct at each step ----------
states = np.array(states)
target_pattern = np.array(memories[0])

correct_chars = []
for state in states:
    count = 0
    for c in range(str_length):
        if np.array_equal(state[c * 8:(c + 1) * 8], target_pattern[c * 8:(c + 1) * 8]):
            count += 1
    correct_chars.append(count)

steps = np.arange(num_steps + 1)

#first step where the whole string is recalled and the energy is at its minimum
min_energy = min(energies)
convergence_step = None
for k in range(len(steps)):
    if correct_chars[k] == str_length and energies[k] == min_energy:
        convergence_step = k
        break

# ---------- plots ----------
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 11), sharex=True)

#neuron states over time: rows are neurons, columns are steps
cmap = plt.get_cmap('coolwarm')
ax1.imshow(states.T, aspect='auto', cmap=cmap, vmin=0, vmax=1, extent=[0, num_steps, N, 0])
for c in range(1, str_length):
    ax1.axhline(c * 8, color='red', linewidth=0.5, alpha=0.5)  #character boundaries
if convergence_step is not None:
    ax1.axvline(convergence_step, color='orange', linewidth=1.5)
ax1.set_ylabel('Neuron index')
ax1.set_title(f'Neuron States Over Time (recalling "{memory_strings[0]}" from "{start_string}")')
ax1.legend(handles=[Patch(color=cmap(0.0), label='0'), Patch(color=cmap(1.0), label='1')],
           title='State', loc='upper left', bbox_to_anchor=(1.01, 1.0))

#characters correct over time
ax2.plot(steps, correct_chars, color='steelblue', linewidth=2)
ax2.axhline(str_length, color='green', linestyle='--', linewidth=1, label='Fully recalled')
if convergence_step is not None:
    ax2.axvline(convergence_step, color='orange', linewidth=1.5, label=f'Converged at step {convergence_step}')
ax2.set_ylabel('Characters correct')
ax2.set_ylim(-0.5, str_length + 0.5)
ax2.set_yticks(range(str_length + 1))
ax2.grid(True, alpha=0.3)
ax2.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0))

#energy over time
ax3.plot(steps, energies, color='purple', linewidth=2)
if convergence_step is not None:
    ax3.axvline(convergence_step, color='orange', linewidth=1.5)
ax3.set_xlabel('Update Step')
ax3.set_ylabel('Energy')
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
