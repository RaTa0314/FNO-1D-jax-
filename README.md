# 1D FNO for Burgers Equation
An FNO toy case

## Overview
A pure JAX implementation of FNO, built from scratch (no neural-operator library),
that learns the solution operator u0 -> uT of the Burgers equation from t = 0 to t = 1.

In short, I generate initial conditions by Gaussian random field (GRF), and solve reference solutions numerically (IMEX Euler), to train FNO.

Then I evaluate the trained model at different resolutions. ([see result](EXPERIMENT.md))

## Repo Structure
- `burgers.py` : GRF, numerical solver, make dataset
- `fno.py` : set initial weights, FNO forward
- `losses.py` : loss function
- `trainer.py` : integrated training function, results are saved in `runs/<run_name>/`
- `train.py` : entry script, calls `trainer.py` to start training
- `evaluate.py` : evaluate model using saved parameters and data
- `exp_discretization.py` : discretization experiment
- `plot_loss.py` : plot loss vs epoch
- `plot_result.py` : plot u_FNO vs u_solver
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

## Result
see [experiment result](EXPERIMENT.md)
(Discretization result will be discussed in the last section of EXPERIMENT.md)

## TODO
- docstring

## References
Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar. "Fourier Neural Operator for Parametric Partial Differential Equations." ICLR 2021. arXiv:2010.08895
