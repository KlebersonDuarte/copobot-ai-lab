"""Train a simple neuron to learn the AND logic operation."""

from pathlib import Path
import sys

# Allow this example to run directly from a source checkout, even before installation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from copobot.neural_networks.neuron import SigmoidNeuron  # noqa: E402


def main() -> None:
    samples = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
    expected = [0.0, 0.0, 0.0, 1.0]
    neuron = SigmoidNeuron(weights=[0.0, 0.0], bias=0.0)
    losses = neuron.train_binary_cross_entropy(
        samples, expected, learning_rate=0.8, epochs=5_000
    )

    print("CopoBot AI Lab | Stage 1: AND logic gate")
    print(f"Initial loss: {losses[0]:.4f} | final loss: {losses[-1]:.4f}")
    print(f"Learned weights: {[round(weight, 3) for weight in neuron.weights]}")
    print(f"Learned bias: {neuron.bias:.3f}\n")
    for inputs, target in zip(samples, expected):
        prediction = neuron.predict(inputs)
        print(f"input={tuple(int(x) for x in inputs)} target={int(target)} prediction={prediction:.4f}")


if __name__ == "__main__":
    main()
