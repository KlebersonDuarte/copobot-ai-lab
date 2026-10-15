"""Tests for the educational multilayer perceptron."""

import unittest

from copobot.neural_networks.mlp import MultilayerPerceptron


class MultilayerPerceptronTests(unittest.TestCase):
    def setUp(self):
        self.samples = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
        self.targets = [0.0, 1.0, 1.0, 0.0]

    def test_network_learns_xor_with_hidden_layer(self):
        network = MultilayerPerceptron(input_size=2, hidden_sizes=(4,), seed=7)
        losses = network.train_binary_cross_entropy(
            self.samples,
            self.targets,
            learning_rate=1.0,
            epochs=10_000,
        )

        predictions = [network.predict(sample) for sample in self.samples]
        predicted_classes = [int(prediction >= 0.5) for prediction in predictions]
        self.assertLess(losses[-1], losses[0] * 0.1)
        self.assertEqual(predicted_classes, [0, 1, 1, 0], predictions)

    def test_seed_makes_initial_predictions_reproducible(self):
        first = MultilayerPerceptron(2, (3, 2), seed=123)
        second = MultilayerPerceptron(2, (3, 2), seed=123)
        self.assertEqual(
            [first.predict(sample) for sample in self.samples],
            [second.predict(sample) for sample in self.samples],
        )

    def test_supports_multiple_hidden_layers(self):
        network = MultilayerPerceptron(2, (3, 2), seed=1)
        self.assertGreaterEqual(network.predict((0.0, 1.0)), 0.0)
        self.assertLessEqual(network.predict((0.0, 1.0)), 1.0)

    def test_rejects_invalid_architecture(self):
        with self.assertRaises(ValueError):
            MultilayerPerceptron(0)
        with self.assertRaises(ValueError):
            MultilayerPerceptron(2, ())
        with self.assertRaises(ValueError):
            MultilayerPerceptron(2, (3, 0))

    def test_rejects_invalid_inputs_and_training_data(self):
        network = MultilayerPerceptron(2, (4,), seed=7)
        with self.assertRaises(ValueError):
            network.predict((1.0,))
        with self.assertRaises(ValueError):
            network.train_binary_cross_entropy([], [])
        with self.assertRaises(ValueError):
            network.train_binary_cross_entropy([(0.0, 1.0)], [])
        with self.assertRaises(ValueError):
            network.train_binary_cross_entropy([(0.0,)], [1.0])
        with self.assertRaises(ValueError):
            network.train_binary_cross_entropy([(0.0, 1.0)], [2.0])
        with self.assertRaises(ValueError):
            network.train_binary_cross_entropy(
                [(0.0, 1.0)], [1.0], learning_rate=float("inf")
            )
        with self.assertRaises(ValueError):
            network.train_binary_cross_entropy([(0.0, 1.0)], [1.0], epochs=0)


if __name__ == "__main__":
    unittest.main()
