"""Treina um neurônio simples para aprender a operação lógica AND."""

from copobot.neural_networks.neuron import SigmoidNeuron


def main() -> None:
    samples = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
    expected = [0.0, 0.0, 0.0, 1.0]
    neuron = SigmoidNeuron(weights=[0.0, 0.0], bias=0.0)
    losses = neuron.train_binary_cross_entropy(
        samples, expected, learning_rate=0.8, epochs=5_000
    )

    print("CopoBot AI Lab | Etapa 1: porta lógica AND")
    print(f"Perda inicial: {losses[0]:.4f} | perda final: {losses[-1]:.4f}")
    print(f"Pesos aprendidos: {[round(weight, 3) for weight in neuron.weights]}")
    print(f"Viés aprendido: {neuron.bias:.3f}\n")
    for inputs, target in zip(samples, expected):
        prediction = neuron.predict(inputs)
        print(f"entrada={tuple(int(x) for x in inputs)} esperado={int(target)} previsão={prediction:.4f}")


if __name__ == "__main__":
    main()
