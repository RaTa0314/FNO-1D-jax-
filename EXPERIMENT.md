# Experiment Results
It's experiment result and records.
(Results below were produced at tag v1-original)

## Overview
A pure JAX implementation of FNO, built from scratch (no neural-operator library),
that learns the solution operator u0 -> uT of the Burgers equation from t = 0 to t = 1.

In short, I generate initial conditions by Gaussian random field (GRF), and solve reference solutions numerically (IMEX Euler), to train FNO.

(Discretization result will be discussed in the last paragraph)

## Try 1 : lr fix at 1e-3, $\nu$ = 0.1

### Setup
In short, the model is trained at resolution grid_train = 64. Then it is evaluated at different resolutions.(Both are with relative L2 error ($\Vert pred − true\Vert  / \Vert true\Vert$ ) )

- Models are trained with seeds (0, 1, 2)
- Config: [`configs/try1.json`](configs/try1.json) (change `seed` for seeds 1 and 2)

Training configurations are below: 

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

### Loss curve
<p>
  <img src="images/v01_fixlr_s0/train_loss.png" width="32%">
  <img src="images/v01_fixlr_s1/train_loss.png" width="32%">
  <img src="images/v01_fixlr_s2/train_loss.png" width="32%">
</p>
(Left to right : seed 0, 1, 2)

### Prediction vs solver 
Initial condition is generated in seed0 #99
<p>
  <img src="images/v01_fixlr_s0/pred_result_seed0_No99.png" width="32%">
  <img src="images/v01_fixlr_s1/pred_result_seed0_No99.png" width="32%">
  <img src="images/v01_fixlr_s2/pred_result_seed0_No99.png" width="32%">
</p>
(Left to right : seed 0, 1, 2)

### Error in different resolutions
<p>
  <img src="images/v01_fixlr_s0/exp_discretization.png" width="32%">
  <img src="images/v01_fixlr_s1/exp_discretization.png" width="32%">
  <img src="images/v01_fixlr_s2/exp_discretization.png" width="32%">
</p>
(Left to right : seed 0, 1, 2)

### Observation
- Loss curves are very unstable
- Results vary a lot in different seeds.
- In seed0, test error is significantly smaller than training loss (they share same formula). 

It's possible that we fix the lr at 1e-3, parameter keep bouncing around minimum. Then the training becomes very unstable. I try to fix this problem in try 2.

## Try 2 : decaying lr , $\nu$ = 0.1
I use cos decay to control lr with beginning 1e-3 and decay steps == total train step. 

### Setup
As try 1 (only lr different)

Config: [`configs/try2.json`](configs/try2.json)
### Loss curve
<p>
  <img src="images/v01_lrdecay_s0/train_loss.png" width="32%">
  <img src="images/v01_lrdecay_s1/train_loss.png" width="32%">
  <img src="images/v01_lrdecay_s2/train_loss.png" width="32%">
</p>
(Left to right : seed 0, 1, 2)

### Prediction vs solver 
Initial condition is generated in seed0 #99
<p>
  <img src="images/v01_lrdecay_s0/pred_result_seed0_No99.png" width="32%">
  <img src="images/v01_lrdecay_s1/pred_result_seed0_No99.png" width="32%">
  <img src="images/v01_lrdecay_s2/pred_result_seed0_No99.png" width="32%">
</p>
(Left to right : seed 0, 1, 2)

### Error in different resolutions
<p>
  <img src="images/v01_lrdecay_s0/exp_discretization.png" width="32%">
  <img src="images/v01_lrdecay_s1/exp_discretization.png" width="32%">
  <img src="images/v01_lrdecay_s2/exp_discretization.png" width="32%">
</p>
(Left to right : seed 0, 1, 2)

### Observation
- loss curves are smoother in the end of training.
- Results between seeds are close.
- Test error and final train loss are coherent. 

By decay lr during training, the train results are better. However, $\nu$ = 0.1 is too easy to train (one mode gains most of the energy). I would like to try $\nu$ = 0.01.

## Try 3 : decaying lr , $\nu$ = 0.01

### Setup
As try 2 (only $\nu$ different)

Config: [`configs/try3.json`](configs/try3.json)
### Loss curve
<p>
  <img src="images/v001_lrdecay_s0/train_loss.png" width="32%">
  <img src="images/v001_lrdecay_s1/train_loss.png" width="32%">
  <img src="images/v001_lrdecay_s2/train_loss.png" width="32%">
</p>
(Left to right : seed 0, 1, 2)

### Prediction vs solver 
Initial condition is generated in seed0 #67
<p>
  <img src="images/v001_lrdecay_s0/pred_result_seed0_No67.png" width="32%">
  <img src="images/v001_lrdecay_s1/pred_result_seed0_No67.png" width="32%">
  <img src="images/v001_lrdecay_s2/pred_result_seed0_No67.png" width="32%">
</p>
(Left to right : seed 0, 1, 2)

### Error in different resolutions
<p>
  <img src="images/v001_lrdecay_s0/exp_discretization.png" width="32%">
  <img src="images/v001_lrdecay_s1/exp_discretization.png" width="32%">
  <img src="images/v001_lrdecay_s2/exp_discretization.png" width="32%">
</p>
(Left to right : seed 0, 1, 2)

### Observation
With $\nu$ = 0.01 result curves are not only composed of single mode. FNO can still solve it and perform well in zero shot discretization.

## Observation of Discretization :
The models trained in 64 nodes perform well and consistent in resolution from 128 nodes to 2048 nodes. Even in try 1, train is very unstable, it still can perform well in 2048. Error only rises at 64 nodes and below.

Results are in the table below

||2048|256|64|32|
|---|---|---|---|---|
| Try 1 : lr fix at 1e-3, $\nu$ = 0.1 | 0.0074 - 0.19 | 0.0074 - 0.19 | 0.0074 - 0.19 | 0.0087 - 0.19 |
| Try 2 : decaying lr , $\nu$ = 0.1 | 0.00038 | 0.00038 | 0.00104 | 0.0037|
| Try 3 : decaying lr , $\nu$ = 0.01 |0.0040|0.0040|0.0043|0.0065 |