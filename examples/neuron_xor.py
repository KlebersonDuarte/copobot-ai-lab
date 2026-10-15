"""Train a multilayer neural network to learn the XOR logic gate."""

from copobot.neural_networks.mlp import MultilayerPerceptron


def main() -> None:
    samples = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
    targets = [0.0, 1.0, 1.0, 0.0]

    network = MultilayerPerceptron(input_size=2, hidden_sizes=(4,), seed=7)
    losses = network.train_binary_cross_entropy(
        samples,
        targets,
        learning_rate=1.0,
        epochs=10_000,
    )

    print(f"Initial loss: {losses[0]:.4f}")
    print(f"Final loss:   {losses[-1]:.4f}")
    print("\nXOR predictions:")
    for sample, target in zip(samples, targets):
        prediction = network.predict(sample)
        predicted_class = int(prediction >= 0.5)
        print(
            f"{int(sample[0])} XOR {int(sample[1])} = {predicted_class} "
            f"(output={prediction:.4f}, target={int(target)})"
        )


if __name__ == "__main__":
    main()
