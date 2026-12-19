# 1D FNO for Burgers Equation
An FNO toy case

## Overview
It's a pure JAX FNO project. I code it from scratch to learn operator u0 -> uT of Burgers equation from t = 0 to t = 1.

In short, I generate initial conditions by Gaussian random field (GRF), and solve reference solutions numerically (IMEX Euler), to train FNO.

Then I try to evaluate the result in different resolution. ([see result](EXPERIMENT.md))

## Repo Structure
- `burgers.py` : GRF, numerical solver, make data set
- `fno.py` : set initial weights, FNO forward
- `losses.py` : loss function
- `trainer.py` : integrated training function, result will be saved in runs/
- `plot_loss.py` : plot loss vs epoch
- `plot_result.py` : plot u_FNO vs u_solver
- `evaluate.py` : evaluate model using saved parameters and data
- `train.py` : call `trainer.py` to start training
- `exp_discretization.py` : discretization experiment
- `configs/`
- `pyproject.toml`

## How to use
### Training
```
python train.py --config configs/default.json
```
### Discretization experiment
```
python exp_discretization.py --config configs/default.json
```

### Plot loss
```
python plot_loss.py
```

### Plot result
```
python plot_result.py
```


Requires : Python 3.12, jax, optax, numpy, matplotlib

## Result
see [experiment result](EXPERIMENT.md)
(Discretization result will be discussed in the last section of EXPERIMENT.md)

## TODO
- docstring
- requirements.txt

## References
Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar. "Fourier Neural Operator for Parametric Partial Differential Equations." ICLR 2021. arXiv:2010.08895
