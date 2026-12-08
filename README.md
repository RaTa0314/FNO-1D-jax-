# 1D FNO for Burgers Equation
An FNO toy case

## Overview
It's a pure JAX FNO project. I code it from scratch to learn operator u0 -> uT of Burgers equation with $\nu$ = 0.1, from t = 0 to t = 1.

In short, I generate initial conditions by Gaussian random field (GRF), and solve reference solutions numerically (IMEX Euler), to train FNO.

Then I try to evaluate the result in different resolution. (see result)

## Repo Structure
- `burgers.py` : GRF, numerical solver, make data set
- `fno.py` : set initial weights, FNO forward, loss function
- `train.py` : integrated training function, result will be saved in runs/
- `plot_loss.py` : plot loss vs epoch
- `evaluate.py` : evaluate model using saved parameters and data
- `main.py` : call `train.py` to start training
- `exp_discretization.py` : discretization experiment

## How to use
### Training
```
python main.py
```
### Discretization experiment
```
python exp_discretization.py
```

Requires : Python 3.12, jax, optax, numpy, matplotlib

## Results
In short, the model is trained at resolution n_train = 64. Then it is evaluated at different resolutions.(Both are with relative L2 error ($\Vert pred − true\Vert  / \Vert true\Vert$ ) )

Training configurations are below (you can also find it in [exp_discretization.py](exp_discretization.py)): 

|Parameter|Value|
|---|---|
| training data | 1000 |
| test data | 200 |
| data resolution | 2048 |
| train resolution | 64 |
| Fourier mode | 16 |
| FNO width | 32 |
| FNO depth | 4 |
| batch_size | 20 |
| epoch | 300 |
| lr | 1e-3 |

### Loss curve
![loss_curve](images/train_loss.png)
### Error in different resolutions
| Resolution | Relative L2 |
|---|---|
| 2048 | 0.00736 |
| 1024 | 0.00736 |
| 512 | 0.00736 |
| 256 | 0.00736 |
| 128 | 0.00738 |
| 64 | 0.00739 |
| 32 | 0.00874 |

(I plotted it in [discretization error](images/exp_discretization.png) )
### Observation
Trained at 64 points, the error stays around 0.0074. From 64 to 2048 points without additional training, errors almost don't increase (except for 32).
## TODO
- docstring
- requirements.txt

## References
Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar. "Fourier Neural Operator for Parametric Partial Differential Equations." ICLR 2021. arXiv:2010.08895
