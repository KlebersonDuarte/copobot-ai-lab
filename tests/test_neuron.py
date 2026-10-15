import math
import unittest

from copobot.neural_networks.neuron import SigmoidNeuron, sigmoid


class SigmoidTests(unittest.TestCase):
    def test_sigmoid_zero_is_half(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5)

    def test_sigmoid_large_values_do_not_overflow(self):
        self.assertGreater(sigmoid(1000.0), 0.999)
        self.assertLess(sigmoid(-1000.0), 0.001)

    def test_sigmoid_output_is_between_zero_and_one(self):
        for value in (-20, -2, 0, 2, 20):
            self.assertGreater(sigmoid(value), 0.0)
            self.assertLess(sigmoid(value), 1.0)


class NeuronTests(unittest.TestCase):
    def test_prediction_uses_weights_and_bias(self):
        neuron = SigmoidNeuron([1.0, 1.0], bias=0.0)
        self.assertAlmostEqual(neuron.predict([0.0, 0.0]), 0.5)
        self.assertAlmostEqual(neuron.predict([1.0, 1.0]), sigmoid(2.0))

    def test_rejects_wrong_number_of_inputs(self):
        neuron = SigmoidNeuron([0.1, 0.2])
        with self.assertRaises(ValueError):
            neuron.predict([1.0])

    def test_rejects_empty_weights(self):
        with self.assertRaises(ValueError):
            SigmoidNeuron([])

    def test_training_learns_and(self):
        samples = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
        targets = [0.0, 0.0, 0.0, 1.0]
        neuron = SigmoidNeuron([0.0, 0.0])
        losses = neuron.train_binary_cross_entropy(samples, targets, epochs=5_000)
        self.assertLess(losses[-1], losses[0])
        predictions = [neuron.predict(sample) for sample in samples]
        self.assertTrue(all(value < 0.1 for value in predictions[:3]), predictions)
        self.assertGreater(predictions[3], 0.9, predictions)

    def test_training_rejects_invalid_parameters(self):
        neuron = SigmoidNeuron([0.0])
        with self.assertRaises(ValueError):
            neuron.train_binary_cross_entropy([[0.0]], [0.0], learning_rate=0)
        with self.assertRaises(ValueError):
            neuron.train_binary_cross_entropy([[0.0]], [0.0], epochs=0)
        with self.assertRaises(ValueError):
            neuron.train_binary_cross_entropy([[0.0]], [2.0])
        with self.assertRaises(ValueError):
            neuron.train_binary_cross_entropy([[0.0]], [])


if __name__ == "__main__":
    unittest.main()
