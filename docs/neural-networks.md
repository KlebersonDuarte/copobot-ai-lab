# Neural networks: from one neuron to backpropagation

This document covers Stage 1 (a single neuron) and Stage 2 (a multilayer perceptron). The code uses plain Python so the calculations are visible rather than hidden inside an AI framework.

## Stage 1: one sigmoid neuron

A neuron calculates a weighted sum, adds a bias, and applies an activation function:

`z = x1*w1 + x2*w2 + ... + b`

`prediction = sigmoid(z) = 1 / (1 + exp(-z))`

- **Input (`x`)** is a feature supplied to the model.
- **Weight (`w`)** controls how strongly an input affects the result.
- **Bias (`b`)** shifts the result independently of the inputs.
- **Activation** adds non-linearity. Sigmoid maps a real number to the interval `(0, 1)`.

The `SigmoidNeuron` learns the AND truth table. AND can be separated by a single straight decision boundary, so one neuron is sufficient.

## Stage 2: a multilayer perceptron (MLP)

A multilayer perceptron connects multiple layers of neurons. In this implementation, the input layer is followed by one or more hidden layers and a single sigmoid output neuron.

For an architecture with two inputs and one hidden layer of four neurons, the layer sizes are `[2, 4, 1]`:

```text
input: x1, x2
   ↓
hidden layer: h1, h2, h3, h4
   ↓
output: prediction
```

Each neuron in a layer receives every activation from the previous layer. Each layer has its own weights and biases.

### Forward propagation

For each neuron `j` in a layer:

`z_j = sum(w_ji * a_i) + b_j`

`a_j = sigmoid(z_j)`

The activations of one layer become the inputs of the next. The final activation is the prediction. The implementation's `_forward` method stores the activations for every layer because backpropagation needs them later.

### Loss function

For a binary target `y` and prediction `p`, binary cross-entropy is:

`L = -(y * ln(p) + (1 - y) * ln(1 - p))`

The trainer averages the loss across all training examples. Predictions are clipped only when taking logarithms to avoid `log(0)`; this clipping is not used to calculate the gradient.

### Backpropagation, step by step

Backpropagation applies the chain rule to calculate how each weight and bias contributed to the loss:

1. Run forward propagation and save each layer's activations.
2. Calculate the loss for the output.
3. Calculate the output delta. For sigmoid + binary cross-entropy, it simplifies to `delta_output = prediction - target`.
4. Move backward through the hidden layers. Each hidden delta is the weighted sum of the next layer's deltas multiplied by the sigmoid derivative: `sigmoid(a) * (1 - sigmoid(a))` when written in terms of the pre-activation, or `a * (1 - a)` when `a` is already the sigmoid output.
5. Calculate gradients: `weight_gradient = delta * previous_activation` and `bias_gradient = delta`.
6. Average gradients across the batch and update parameters: `parameter = parameter - learning_rate * gradient`.
7. Repeat for the requested number of epochs.

The gradients for a full batch are accumulated before any parameters are changed. This makes each update use one consistent version of the network's weights.

### Why XOR needs a hidden layer

XOR returns `1` when its inputs differ and `0` when they are equal:

| Input A | Input B | XOR target |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

No single straight decision boundary can separate these outputs. A hidden layer lets the network learn intermediate representations that can be combined at the output.

## Run the experiments

Install the project from the repository root:

```powershell
python -m pip install -e ".[dev]"
```

Run the single-neuron AND experiment:

```powershell
python examples/neuron_and.py
```

Run the multilayer XOR experiment:

```powershell
python examples/neuron_xor.py
```

Run the full test suite:

```powershell
python -m unittest discover -s tests -v
```

The XOR example uses a fixed random seed so the experiment is reproducible. The expected classes are `0, 1, 1, 0`; the raw sigmoid outputs should be close to zero or one, but will not normally equal them exactly.

## Experiments to try

1. Change `hidden_sizes=(4,)` to `hidden_sizes=(3, 3)` and compare the result.
2. Change the seed and record whether training still reaches the expected XOR classes.
3. Reduce the learning rate to `0.1`; compare the final loss after the same number of epochs.
4. Reduce the number of epochs and observe when predictions stop matching XOR.
5. Temporarily remove the hidden layer only after implementing a controlled baseline. Explain why a single neuron cannot represent XOR.

Record the seed, architecture, learning rate, epoch count, initial loss, final loss, and predictions for each experiment. A lower training loss alone is not enough to prove that a model generalizes; this tiny truth-table exercise is a concept demonstration, not a benchmark for real-world AI.

## Current limitations

- One scalar output for binary classification.
- Sigmoid activation in hidden and output layers.
- Full-batch gradient descent; no mini-batches, momentum, or adaptive optimizer.
- Pure Python lists and loops, prioritizing transparency over speed.
- No model serialization or dataset loader yet.
