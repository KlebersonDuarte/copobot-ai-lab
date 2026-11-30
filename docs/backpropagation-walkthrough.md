# Backpropagation walkthrough

This walkthrough follows one training example through the multilayer perceptron. It complements the implementation in `src/copobot/neural_networks/mlp.py`.

## The idea

A forward pass answers: **what did the network predict?** Backpropagation answers: **how should each parameter change to reduce the error?**

The process is repeated for each training example. In this project, gradients are accumulated over the whole batch, then applied once per epoch.

## Symbols

- `a`: activation/output of a neuron.
- `z`: weighted sum before activation.
- `w`: connection weight.
- `b`: bias.
- `y`: expected target.
- `p`: predicted output.
- `delta`: loss sensitivity for a neuron's pre-activation.
- `eta`: learning rate.

## 1. Forward pass

For every layer, calculate each neuron's weighted sum and apply sigmoid. Keep the input and every layer's activations. The final output is `p`.

## 2. Output delta

The output uses sigmoid with binary cross-entropy. Their derivatives simplify to:

`delta_output = p - y`

This is why the code does not multiply the output error by an additional sigmoid derivative. That derivative has already canceled during the combined loss calculation.

## 3. Hidden deltas

For a hidden neuron `j`, sum the next layer's deltas weighted by the connections leading out of neuron `j`, then multiply by the sigmoid derivative:

`delta_j = (sum(w_kj * delta_k)) * a_j * (1 - a_j)`

The sum uses the next layer's weights. The sigmoid derivative is expressed using the already-computed activation `a_j`.

## 4. Parameter gradients

The gradient for a weight is the neuron's delta multiplied by the activation feeding into that weight:

`dL/dw_ji = delta_j * a_i`

The gradient for the bias is:

`dL/db_j = delta_j`

The trainer adds these values for each sample, averages them by the sample count, and then applies the update.

## 5. Gradient descent

`w = w - eta * average_gradient`

`b = b - eta * average_gradient`

Subtracting the gradient moves the parameter in the direction that locally reduces the loss. If the learning rate is too small, learning can be slow; if it is too large, training can become unstable.

## Code map

- `MultilayerPerceptron.__init__`: validates the architecture and initializes weights reproducibly when a seed is supplied.
- `MultilayerPerceptron._forward`: calculates and stores activations.
- `MultilayerPerceptron.predict`: returns the final output.
- `MultilayerPerceptron._validate_training_data`: rejects incompatible or invalid inputs before training.
- `MultilayerPerceptron.train_binary_cross_entropy`: calculates loss, backpropagates deltas, accumulates gradients, and updates the parameters.
- `tests/test_mlp.py`: checks XOR learning, deterministic initialization, multi-hidden-layer support, and input validation.

## Exercises

1. Find the line that calculates `prediction - target`. Explain why it is the output delta.
2. Find the hidden-layer formula. Identify the weighted sum and sigmoid derivative separately.
3. Change one weight initialization seed. Why might the initial loss change?
4. Change `learning_rate` from `1.0` to `0.1` and keep the epoch count fixed. Compare the loss curves' first and last values.
5. Explain why the gradients are accumulated before any weights are updated.
