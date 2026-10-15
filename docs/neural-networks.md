# Foundations: the first neuron

## Model

A simple artificial neuron calculates a weighted sum of its inputs, adds a bias, and applies an activation function:

`z = x1*w1 + x2*w2 + b`

`prediction = sigmoid(z) = 1 / (1 + exp(-z))`

- **Input (`x`):** information received by the neuron.
- **Weight (`w`):** learned influence of each input.
- **Bias (`b`):** shifts the sum and allows the decision threshold to move.
- **Activation:** converts the sum into a nonlinear output between 0 and 1.

## How training works

1. Initialize the weights and bias.
2. Make a prediction for each example.
3. Calculate the error between the prediction and the expected answer.
4. Calculate loss gradients with respect to the parameters.
5. Update the parameters in the direction that reduces the loss.
6. Repeat and evaluate examples that were not used in each update.

This stage uses binary cross-entropy and batch gradient descent. The operations remain explicit for learning purposes.

## Why AND instead of XOR?

AND is linearly separable, so a single neuron can learn a suitable decision boundary. XOR is not linearly separable; it requires a hidden layer or another representation. This will be demonstrated in the multilayer-network stage.

## Experiments

- Change the learning rate from `0.8` to `0.1` and `1.5`. Compare speed and stability.
- Change the number of epochs and observe the loss.
- Reverse the order of the examples and compare the results.
- Try adapting the training function for XOR; write down your hypothesis before running it.
