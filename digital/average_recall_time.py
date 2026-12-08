import matplotlib.pyplot as plt
import numpy as np
from hopfield import Network, Neuron, hebbian

N = 4

connectivities = {
    "Full": "full",
    "Loose1": [(1, 2), (1, 3), (2, 4), (3, 4)],
    "Loose2": [(1, 2), (2, 3), (3, 4)]
}

#make_mask to create different connectivities still using hebbian learning
def make_mask(N, config):
    if config == "full":
        return np.ones((N, N)) - np.eye(N)
    
    A = np.zeros((N, N))
    for (a, b) in config:
        i, j = a - 1, b - 1
        A[i][j] = 1
        A[j][i] = 1
        
    return A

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
            return step, True  
 
    return max_steps, False  

 
memories = [
    [1.0, -1.0, -1.0, 1.0],
    #[-1.0, -1.0, 1.0, -1.0]
    #[-1.0, 1.0, 1.0, 1.0]
]

target_memory = memories[0]

start_state = [-1.0, -1.0, -1.0, -1.0]
 
num_trials = 100000
max_steps = 100
 
results = {}
 
for name, config in connectivities.items():
    adjacency = make_mask(N, config)
 
    T_full = hebbian(N, memories)
    T_masked = T_full * adjacency
 
    steps_list = []
    fail_count = 0
 
    for _ in range(num_trials):
        steps, converged = run_trial(target_memory, start_state, T_masked, max_steps)
        steps_list.append(steps)
        if not converged:
            fail_count += 1

    #for error bars claude helped
    avg_steps = np.mean(steps_list)
    std_steps = np.std(steps_list, ddof=1)
    se_steps = std_steps / np.sqrt(num_trials)
    ci95 = 1.96 * se_steps
    results[name] = (avg_steps, fail_count, ci95)
 
    print(f"{name}: avg steps = {avg_steps:.1f} +/- {ci95:.2f} (95% CI)  "
          f"(failed to converge in {fail_count}/{num_trials} trials)")

 
names = list(results.keys())
avg_steps_vals = [results[n][0] for n in names]
ci_vals = [results[n][2] for n in names]
 
fig, ax = plt.subplots()
bars = ax.bar(names, avg_steps_vals, yerr=ci_vals, capsize=6, color=['steelblue', 'darkorange', 'seagreen'])
ax.bar_label(bars, fmt='%.1f')
ax.set_ylabel('Average steps to recall memory')
ax.set_title(f'Connectivity vs. Recall Speed ({num_trials} trials each, 95% CI)')
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()