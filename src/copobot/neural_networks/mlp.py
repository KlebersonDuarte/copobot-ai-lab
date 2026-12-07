"""A small multilayer perceptron trained with explicit backpropagation.

This implementation intentionally uses plain Python lists and loops so the
forward pass, loss, gradients, and parameter updates remain easy to inspect.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from copobot.neural_networks.neuron import sigmoid


class MultilayerPerceptron:
    """Binary classifier with one or more sigmoid hidden layers and one output.

    Args:
        input_size: Number of numeric features in each input sample.
        hidden_sizes: Number of neurons in each hidden layer, from left to right.
        seed: Optional seed for reproducible weight initialization.

    The output is a probability-like value between zero and one. Targets for
    training must therefore also be between zero and one.
    """

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int] = (4,),
        *,
        seed: int | None = 42,
    ) -> None:
        if input_size < 1:
            raise ValueError("input_size must be at least 1.")
        if not hidden_sizes or any(size < 1 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive layer sizes.")

        self.layer_sizes = [int(input_size), *(int(size) for size in hidden_sizes), 1]
        rng = random.Random(seed)
        self.weights: list[list[list[float]]] = []
        self.biases: list[list[float]] = []

        # Xavier-style initialization helps keep activations in a useful range.
        for fan_in, fan_out in zip(self.layer_sizes, self.layer_sizes[1:]):
            limit = math.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(
                [[rng.uniform(-limit, limit) for _ in range(fan_in)] for _ in range(fan_out)]
            )
            self.biases.append([0.0] * fan_out)

    def _forward(self, inputs: Sequence[float]) -> list[list[float]]:
        """Return activations for the input and every subsequent layer."""
        if len(inputs) != self.layer_sizes[0]:
            raise ValueError("The number of inputs must match input_size.")

        activations = [[float(value) for value in inputs]]
        for layer_weights, layer_biases in zip(self.weights, self.biases):
            previous = activations[-1]
            current = [
                sigmoid(
                    sum(weight * value for weight, value in zip(neuron_weights, previous)) + bias
                )
                for neuron_weights, bias in zip(layer_weights, layer_biases)
            ]
            activations.append(current)
        return activations

    def predict(self, inputs: Sequence[float]) -> float:
        """Return the network's single sigmoid output."""
        return self._forward(inputs)[-1][0]

    def _validate_training_data(
        self,
        samples: Sequence[Sequence[float]],
        targets: Sequence[float],
        learning_rate: float,
        epochs: int,
    ) -> None:
        if not samples or len(samples) != len(targets):
            raise ValueError("Provide non-empty samples and targets of the same length.")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a finite number greater than zero.")
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
            raise ValueError("epochs must be a positive integer.")
        for sample in samples:
            if len(sample) != self.layer_sizes[0]:
                raise ValueError("Each sample must contain exactly input_size values.")
            if not all(math.isfinite(float(value)) for value in sample):
                raise ValueError("Input values must be finite numbers.")
        for target in targets:
            if not math.isfinite(float(target)) or not 0.0 <= target <= 1.0:
                raise ValueError("Targets must be finite numbers between 0 and 1.")

    def train_binary_cross_entropy(
        self,
        samples: Sequence[Sequence[float]],
        targets: Sequence[float],
        *,
        learning_rate: float = 0.8,
        epochs: int = 10_000,
    ) -> list[float]:
        """Train with full-batch gradient descent and binary cross-entropy.

        Returns the mean loss measured before each epoch's parameter update.
        For sigmoid output + binary cross-entropy, the output-layer delta is
        simply ``prediction - target``. Hidden-layer deltas use the chain rule.
        """
        self._validate_training_data(samples, targets, learning_rate, epochs)
        losses: list[float] = []
        sample_count = len(samples)
        epsilon = 1e-12

        for _ in range(epochs):
            weight_gradients = [
                [[0.0 for _ in neuron] for neuron in layer] for layer in self.weights
            ]
            bias_gradients = [[0.0 for _ in layer] for layer in self.biases]
            total_loss = 0.0

            for inputs, target in zip(samples, targets):
                activations = self._forward(inputs)
                prediction = activations[-1][0]
                clipped = min(max(prediction, epsilon), 1.0 - epsilon)
                total_loss += -(
                    float(target) * math.log(clipped)
                    + (1.0 - float(target)) * math.log(1.0 - clipped)
                )

                # Backpropagate deltas from the output layer toward the input.
                deltas: list[list[float]] = [[] for _ in self.weights]
                deltas[-1] = [prediction - float(target)]
                for layer_index in range(len(self.weights) - 2, -1, -1):
                    next_weights = self.weights[layer_index + 1]
                    next_deltas = deltas[layer_index + 1]
                    layer_activations = activations[layer_index + 1]
                    deltas[layer_index] = [
                        sum(
                            next_weights[next_neuron][neuron_index] * next_deltas[next_neuron]
                            for next_neuron in range(len(next_deltas))
                        )
                        * activation
                        * (1.0 - activation)
                        for neuron_index, activation in enumerate(layer_activations)
                    ]

                # Accumulate each neuron's gradient for this training sample.
                for layer_index, layer_deltas in enumerate(deltas):
                    previous_activations = activations[layer_index]
                    for neuron_index, delta in enumerate(layer_deltas):
                        bias_gradients[layer_index][neuron_index] += delta
                        for input_index, activation in enumerate(previous_activations):
                            weight_gradients[layer_index][neuron_index][input_index] += (
                                delta * activation
                            )

            scale = 1.0 / sample_count
            for layer_index in range(len(self.weights)):
                for neuron_index in range(len(self.weights[layer_index])):
                    self.biases[layer_index][neuron_index] -= (
                        learning_rate * bias_gradients[layer_index][neuron_index] * scale
                    )
                    for input_index in range(len(self.weights[layer_index][neuron_index])):
                        self.weights[layer_index][neuron_index][input_index] -= (
                            learning_rate
                            * weight_gradients[layer_index][neuron_index][input_index]
                            * scale
                        )
            losses.append(total_loss * scale)

        return losses
