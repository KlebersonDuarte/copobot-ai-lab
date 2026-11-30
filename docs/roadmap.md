# Learning roadmap

## Stage 1 — Artificial neuron (`feat/neuron-from-scratch`)

**Goal:** understand how inputs, weights, bias, and activation produce a prediction.

- [x] Implement sigmoid and a neuron without an AI framework.
- [x] Train the neuron on the AND truth table using gradient descent.
- [x] Test the math, validation, and convergence.
- [ ] Exercise: change the learning rate and compare convergence.
- [ ] Challenge: try training XOR and observe why one neuron cannot solve it.

**Complete when:** tests pass and you can explain `z = Σ(xᵢwᵢ) + b` and `ŷ = sigmoid(z)`.

## Stage 2 — Multilayer neural network (`feat/multilayer-backpropagation`)

- [x] Implement configurable sigmoid hidden layers and one binary output.
- [x] Implement forward propagation, binary cross-entropy, backpropagation, and full-batch gradient descent.
- [x] Train on XOR with a reproducible example.
- [x] Add tests for XOR convergence, reproducible initialization, architecture, and invalid data.
- [ ] Exercise: change the hidden-layer architecture, learning rate, and seed; record the final loss and predictions.

**Complete when:** tests pass and you can explain the output delta, hidden-layer delta, and gradient-descent update.

## Stage 3 — Genetic algorithms (`feat/genetic-algorithm`)

Create a population, fitness evaluation, selection, crossover, and mutation. Compare multiple random seeds and measure the best fitness per generation.

## Stage 4 — Environment and Q-learning (`feat/rl-environment`)

Build a small environment with states, actions, rewards, transitions, and episode termination. Implement a random baseline before the learning agent.

## Stage 5 — PPO (`feat/ppo-agent`)

Introduce PyTorch and PPO only after understanding agent/environment interaction and reward design. Measure success on episodes not used during training.

## Stage 6 — C++ simulator and protocol (`feat/cpp-simulator`)

Implement simplified physics and versioned messages between Python and C++ (first JSON in-process, then local UDP). Handle timeouts, malformed messages, and shutdown.

## Stage 7 — CopoBot (`feat/copobot-grasping`)

Break the task into stages: locate the cup → approach → align → grasp → lift. Define metrics and safety limits; do not jump directly to the full task.

## Quality criteria for every stage

- Automated tests and a runnable example.
- A baseline for comparison.
- Configuration and random seeds recorded when randomness is involved.
- Documentation of what worked, what failed, and what to try next.
