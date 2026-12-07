"""A sigmoid neuron and a minimal trainer, without an AI framework."""

from __future__ import annotations

import math
from collections.abc import Sequence


def sigmoid(value: float) -> float:
    """Return the sigmoid of `value`, protected against numeric overflow."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


class SigmoidNeuron:
    """Binary neuron: output = sigmoid(sum(input * weight) + bias)."""

    def __init__(self, weights: Sequence[float], bias: float = 0.0) -> None:
        if not weights:
            raise ValueError("The neuron must have at least one weight.")
        self.weights = [float(weight) for weight in weights]
        self.bias = float(bias)

    def predict(self, inputs: Sequence[float]) -> float:
        """Calculate a continuous output between 0 and 1."""
        if len(inputs) != len(self.weights):
            raise ValueError("The number of inputs must match the number of weights.")
        weighted_sum = sum(float(x) * weight for x, weight in zip(inputs, self.weights))
        return sigmoid(weighted_sum + self.bias)

    def train_binary_cross_entropy(
        self,
        samples: Sequence[Sequence[float]],
        targets: Sequence[float],
        *,
        learning_rate: float = 0.8,
        epochs: int = 5_000,
    ) -> list[float]:
        """Train using batch gradient descent and return the loss for each epoch.

        For sigmoid + binary cross-entropy, the gradient with respect to the
        logit is (prediction - target), which simplifies the derivative.
        """
        if not samples or len(samples) != len(targets):
            raise ValueError("Provide non-empty samples and targets of the same length.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero.")
        if epochs < 1:
            raise ValueError("epochs must be at least 1.")
        for sample in samples:
            if len(sample) != len(self.weights):
                raise ValueError("Each sample must have one input per weight.")
        for target in targets:
            if not 0.0 <= target <= 1.0:
                raise ValueError("Targets must be between 0 and 1.")

        losses: list[float] = []
        sample_count = len(samples)
        epsilon = 1e-12
        for _ in range(epochs):
            weight_gradients = [0.0] * len(self.weights)
            bias_gradient = 0.0
            total_loss = 0.0
            for inputs, target in zip(samples, targets):
                prediction = self.predict(inputs)
                clipped = min(max(prediction, epsilon), 1.0 - epsilon)
                total_loss += -(
                    target * math.log(clipped) + (1.0 - target) * math.log(1.0 - clipped)
                )
                error = prediction - target
                for index, value in enumerate(inputs):
                    weight_gradients[index] += error * value
                bias_gradient += error

            scale = 1.0 / sample_count
            self.weights = [
                weight - learning_rate * gradient * scale
                for weight, gradient in zip(self.weights, weight_gradients)
            ]
            self.bias -= learning_rate * bias_gradient * scale
            losses.append(total_loss * scale)
        return losses
