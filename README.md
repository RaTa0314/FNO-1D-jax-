# FNO Toy Case
1D FNO for Burgers Equation

## Overview
It's a pure JAX FNO project. I code it from scratch to learn operator u0 -> uT of Burgers equation.

In short, I generate initial conditions by Gaussian random field (GRF), and solve reference solutions numerically (IMEX Euler), to train FNO.

## Repo Structure
- burgers.py : GRF, numerical solver, make data set
- fno.py : set initial weights, FNO forward, loss function
- train.py : integrated training function, result will be saved in runs/

## How to use
```
python train.py
```
Requires : Python 3.12, jax, optax, numpy

## Result
TBD

## TODO
- load data
- load & save config
- docstring
- requirements.txt
- evaluate.py

## References
Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar. "Fourier Neural Operator for Parametric Partial Differential Equations." ICLR 2021. arXiv:2010.08895