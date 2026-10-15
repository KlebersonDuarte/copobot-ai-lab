"""Um neurônio sigmoide e um treinador mínimo, sem framework de IA."""

from __future__ import annotations

import math
from collections.abc import Sequence


def sigmoid(value: float) -> float:
    """Retorna a sigmoide de `value` com proteção contra overflow numérico."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


class SigmoidNeuron:
    """Neurônio binário: saída = sigmoid(soma(entrada * peso) + viés)."""

    def __init__(self, weights: Sequence[float], bias: float = 0.0) -> None:
        if not weights:
            raise ValueError("O neurônio precisa de pelo menos um peso.")
        self.weights = [float(weight) for weight in weights]
        self.bias = float(bias)

    def predict(self, inputs: Sequence[float]) -> float:
        """Calcula uma saída contínua entre 0 e 1."""
        if len(inputs) != len(self.weights):
            raise ValueError("A quantidade de entradas deve ser igual à de pesos.")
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
        """Treina por gradiente descendente em lote e retorna a perda por época.

        Para sigmoide + entropia cruzada binária, o gradiente em relação ao
        logit é (prediction - target), simplificando a derivada.
        """
        if not samples or len(samples) != len(targets):
            raise ValueError("Forneça amostras e alvos não vazios com o mesmo tamanho.")
        if learning_rate <= 0:
            raise ValueError("learning_rate precisa ser maior que zero.")
        if epochs < 1:
            raise ValueError("epochs precisa ser pelo menos 1.")
        for sample in samples:
            if len(sample) != len(self.weights):
                raise ValueError("Cada amostra precisa ter uma entrada por peso.")
        for target in targets:
            if not 0.0 <= target <= 1.0:
                raise ValueError("Os alvos devem estar entre 0 e 1.")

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
                total_loss += -(target * math.log(clipped) + (1.0 - target) * math.log(1.0 - clipped))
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
