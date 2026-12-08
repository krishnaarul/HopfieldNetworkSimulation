"""Digital Hopfield network with 0/1 neurons: neurons, network, energy and Hebbian learning."""
import random as rand

import numpy as np


class Neuron:
    """One neuron with a state of 0 (LOW) or 1 (HIGH) and a threshold."""

    def __init__(self, state, threshold=0.0):
        self.state = state
        self.threshold = threshold

    def update(self, i, neurons, weights):
        """Set the state from the input signal S_i (sum of W_ij x_j) compared with the threshold T_i (Eq. 1 and 2)."""
        input_signal = 0
        for j in range(len(neurons)):
            if j != i:
                input_signal += weights[i][j] * neurons[j].state

        if input_signal >= self.threshold:
            self.state = 1
        else:
            self.state = 0


class Network:
    """A list of neurons and their weight matrix."""

    def __init__(self, neurons, weights):
        self.neurons = neurons
        self.N = len(neurons)
        self.weights = weights

    def update(self):
        """Asynchronous update: one randomly chosen neuron updates."""
        i = rand.randrange(self.N)
        self.neurons[i].update(i, self.neurons, self.weights)

    def energy(self):
        """Energy of the current state (Eq. 3): -1/2 sum W_ij x_i x_j + sum T_i x_i."""
        total = 0
        for i in range(self.N):
            for j in range(self.N):
                if j != i:
                    total += self.weights[i][j] * self.neurons[i].state * self.neurons[j].state
        thresholds = sum(n.threshold * n.state for n in self.neurons)
        return -0.5 * total + thresholds

    def states_string(self):
        """All neuron states as text, for printing."""
        return ", ".join(str(neuron.state) for neuron in self.neurons)

    def states_array(self):
        """All neuron states as a list."""
        return [neuron.state for neuron in self.neurons]


def hebbian(N, memories):
    """Weight matrix from 0/1 memories with the Hebbian rule (Eq. 5): W_ij = sum (2x_i - 1)(2x_j - 1). No self-connections."""
    T = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                total = 0
                for pattern in memories:
                    total += (2 * pattern[i] - 1) * (2 * pattern[j] - 1)
                T[i][j] = total
    return T


def thresholds(T):
    """Threshold of each neuron: T_i = 1/2 sum_j W_ij."""
    return [0.5 * sum(T[i]) for i in range(len(T))]
