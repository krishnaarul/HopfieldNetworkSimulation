import binary_strings
import matplotlib.pyplot as plt
import numpy as np
from hopfield import Network, Neuron, hebbian

#'memories' to choose connection weights from via Hebbian Learning
#starting string
memory_strings = ["visual", "levels"]
start_string = "inaddd"

if len(start_string) != len(memory_strings[0]):
    raise ValueError("Given memories and start string must match length")

memories = []
for string in memory_strings:
    memories.append(binary_strings.string_to_pattern(string))

#N number of neurons
str_length = len(memory_strings[0])
N = str_length * 8

start_state = binary_strings.string_to_pattern(start_string)
target_memory = memories[0]

#connectivity generator for full connectivity
def make_full_mask(N):
    return np.ones((N, N)) - np.eye(N)

adjacency = make_full_mask(N)

def run_trial(target_memory, start_state, weights, max_steps=1000):
    target_memory = np.array(target_memory)

    neurons = [Neuron(s) for s in start_state]
    net = Network(neurons, weights)

    target = target_memory
    inv_target = -target_memory

    for step in range(1, max_steps + 1):
        net.update()
        current = np.array(net.states_array())
        if np.array_equal(current, target) or np.array_equal(current, inv_target):
            return step, True, net.energy()

    return max_steps, False, net.energy()


num_trials = 300
max_steps = 1000

T_full = hebbian(N, memories)
T_masked = T_full * adjacency

steps_list = []
energy_list = []
fail_count = 0

for _ in range(num_trials):
    steps, converged, final_energy = run_trial(target_memory, start_state, T_masked, max_steps)
    steps_list.append(steps)
    energy_list.append(final_energy)
    if not converged:
        fail_count += 1

avg_steps = np.mean(steps_list)
std_steps = np.std(steps_list, ddof=1)
se_steps = std_steps / np.sqrt(num_trials)
ci95_steps = 1.96 * se_steps

avg_energy = np.mean(energy_list)
std_energy = np.std(energy_list, ddof=1)
se_energy = std_energy / np.sqrt(num_trials)
ci95_energy = 1.96 * se_energy

print(f"Full: avg steps = {avg_steps:.1f} +/- {ci95_steps:.2f} (95% CI)  "
      f"(failed to converge in {fail_count}/{num_trials} trials)")
print(f"Full: avg final energy = {avg_energy:.2f} +/- {ci95_energy:.2f} (95% CI)")


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

bars1 = ax1.bar(["Full"], [avg_steps], yerr=[ci95_steps], capsize=6, color='steelblue')
ax1.bar_label(bars1, fmt='%.1f')
ax1.set_ylabel('Average steps to recall memory')
ax1.set_title(f'Recall Speed ({num_trials} trials, 95% CI)')

bars2 = ax2.bar(["Full"], [avg_energy], yerr=[ci95_energy], capsize=6, color='purple')
ax2.bar_label(bars2, fmt='%.2f')
ax2.set_ylabel('Average final energy')
ax2.set_title(f'Final Energy ({num_trials} trials, 95% CI)')

plt.tight_layout()
plt.show()