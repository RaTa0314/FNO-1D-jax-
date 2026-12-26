# 1D FNO for Burgers Equation
An FNO toy case

## Overview
A pure JAX implementation of FNO, built from scratch,
that learns the solution operator u0 -> uT of the Burgers equation from t = 0 to t = 1.

In short, I generate initial conditions by Gaussian random field (GRF), and solve reference solutions numerically (IMEX Euler), to train FNO.

Then I evaluate the trained model at different resolutions. ([see result](EXPERIMENT.md))

## Changes in v2.1
v1 is my first version (tag [`v1-original`](https://github.com/RaTa0314/FNO-1D-jax-/tree/v1-original)). I compared it with the [2021 FNO code](https://github.com/Felix660/fourier_neural_operator/blob/fd7b0de/fourier_1d.py) and [neuraloperator](https://github.com/neuraloperator/neuraloperator/blob/a6648ee/neuralop/models/fno.py). Below, w is the width.

Missing in v1 (the 2021 code has it):
- Projection: a 2-layer MLP (w -> 2w -> 1) with GELU, instead of one linear layer.

Changed to follow neuraloperator:
- Lifting: a 2-layer MLP (1 -> 2w -> w) with GELU, instead of one linear layer.
- Spectral init: the scale is $1/\sqrt{w}$, instead of $1/w^2$.
- Channel MLP: a 2-layer MLP (w -> w/2 -> w) with GELU and a soft-gating skip, added to each Fourier layer. It can be turned off with `channel_mlp` and `channel_mlp_skip` in the config.

Added as an option:
- Positional embedding: I left it out of v1 on purpose, because this problem is periodic. It can be turned on with `positional_embedding` in the config, but it makes the error slightly worse here ([result](EXPERIMENT.md#positional-embedding)).

v2.1 is about 48% better than v1 for $\nu$ = 0.01 (see [EXPERIMENT.md](EXPERIMENT.md)).

v2 (tag [`v2`](https://github.com/RaTa0314/FNO-1D-jax-/tree/v2)) is the same without the channel MLP. `default.json` and `nu0.01_cos_lr_mlp.json` are v2.1, the other configs are v2.

## Repo Structure
Modules:
- `burgers.py` : GRF, numerical solver, make dataset
- `fno.py` : set initial weights, FNO forward
- `losses.py` : loss function
- `trainer.py` : integrated training function, results are saved in `runs/<run_name>/`
- `evaluate.py` : evaluate model using saved parameters and data

Scripts to run:
- `train.py` : entry script, calls `trainer.py` to start training
- `exp_discretization.py` : discretization experiment
- `plot_loss.py` : plot loss vs epoch
- `plot_result.py` : plot u_FNO vs u_solver
- `plot_compare.py` : plot error vs resolution of several models

Others:
- `configs/` : experiment configs (JSON), pass with `--config`
- `tests/` : pytest tests for the solver, the model and the training loop
- `requirements.txt` : pinned dependencies
- `pyproject.toml` : ruff and pytest settings

## How to use
Run all commands from the repo root: config paths (`configs/...`) and the output folder (`runs/`) are relative to the current directory.

### Setup
Requires Python 3.12.
```
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux / macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

### Tests
```
pytest
```

### Training
```
python train.py --config configs/default.json
```
Each run saves its config, parameters, data and losses in `runs/<run_name>/`, where `run_name` is set in the config file.

### Discretization experiment
Trains with the given config, then evaluates the model at resolutions 2048, 1024, ..., 32.
```
python exp_discretization.py --config configs/default.json
```

### Plot loss
```
python plot_loss.py --run default
```

### Plot result
```
python plot_result.py --run default --idx 0
```
Use `--data-run <run_name>` to load test data from another run, so that different models can be compared on the same initial condition.

### Plot comparison
```
python plot_compare.py --runs nu0.01_cos_lr nu0.01_cos_lr_grid --labels v2 "v2 + positional embedding"
```
Run the discretization experiment for each model first. Runs named `<run_name>_s0`, `<run_name>_s1`, ... are averaged as seeds of the same model.

## Result
see [experiment result](EXPERIMENT.md)

## TODO
- docstring

## References
- Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar. "Fourier Neural Operator for Parametric Partial Differential Equations." ICLR 2021. arXiv:2010.08895
- Jean Kossaifi, Nikola Kovachki, Zongyi Li, David Pitt, Miguel Liu-Schiaffini, Robert Joseph George, Boris Bonev, Kamyar Azizzadenesheli, Julius Berner, Valentin Duruisseaux, Anima Anandkumar. "A Library for Learning Neural Operators." 2025. arXiv:2412.10354
