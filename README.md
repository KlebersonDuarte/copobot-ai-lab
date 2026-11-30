# CopoBot AI Lab 🤖

An educational project for learning how AI systems learn, evolve, and control a simulated robot — starting with the mathematics and building each layer step by step.

> **Current status:** Stage 2 — a multilayer perceptron trained with backpropagation to learn XOR, alongside the Stage 1 single-neuron AND example. Evolution, reinforcement learning, and the C++ simulator remain future stages.

## What you will build

1. **Foundations:** neurons, activation functions, weights, bias, and loss functions.
2. **Neural networks:** implemented multilayer perceptron, forward propagation, gradients, backpropagation, and an XOR experiment.
3. **Evolution:** populations, selection, mutation, and genetic algorithms.
4. **Reinforcement learning:** environments, observations, actions, rewards, and policies.
5. **PPO agent:** training and evaluation in a controlled environment.
6. **C++ simulator:** simplified physics and message exchange with Python.
7. **CopoBot:** an agent that progressively learns to approach, grasp, and lift a cup.

## Requirements

- Python 3.11 or newer
- Git
- A terminal (PowerShell, Git Bash, or the VS Code terminal)

The initial stage does not require NumPy, PyTorch, a GPU, or an internet connection after the package dependencies are available.

## Quick start on Windows

Run these commands from the repository root — the directory containing `pyproject.toml`:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python examples/neuron_and.py
python examples/neuron_xor.py
```

You do **not** need to upgrade `pip` first. If installation fails, fix that error before running the example: the example imports `copobot` from the installed project package, so it will not run until the installation succeeds.

If PowerShell blocks environment activation, use the environment's Python executable directly:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe examples/neuron_and.py
.venv\Scripts\python.exe examples/neuron_xor.py
```

This avoids changing the Windows execution policy. If dependency installation is interrupted, run the install command again and wait for it to finish before running the tests or example.

## Run the experiments

```bash
python examples/neuron_and.py
python examples/neuron_xor.py
```

The `neuron_and.py` program trains one neuron to approximate the AND truth table. The `neuron_xor.py` program trains a multilayer network using backpropagation to learn XOR, which a single neuron cannot represent. Both examples use sigmoid outputs, so predictions are continuous values close to (rather than exactly) zero or one.

## Repository structure

```text
docs/                  Explanations and learning roadmap
examples/              Runnable examples
src/copobot/           Installable Python package
  neural_networks/     Neurons and neural networks
  evolution/           Evolutionary algorithms
  reinforcement_learning/  Environments and agents
  environments/        Simulated tasks
  robotics/            Robot control and integration
simulator/cpp/         Planned C++ simulator
tests/                 Automated tests
experiments/           Reproducible experiment settings and results
scripts/               Helper tools
.github/workflows/     Continuous integration
```

## How to study this project

For each stage: (1) read the objective; (2) attempt the exercise; (3) run the example; (4) run the tests; (5) explain in your own words why it worked; and (6) only then move on. See [`docs/roadmap.md`](docs/roadmap.md), [`docs/mental-map.md`](docs/mental-map.md), [`docs/neural-networks.md`](docs/neural-networks.md), and the [backpropagation walkthrough](docs/backpropagation-walkthrough.md).

## Status and limitations

CopoBot is an educational project. Early experiments are small and deterministic to make debugging easier. We will not treat a model as intelligent simply because it produces an output: performance will be measured on separate tests and compared against a simple baseline.

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE).
