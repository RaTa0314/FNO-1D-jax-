# Experiment Results

FNO learns the map u0 -> uT of the Burgers equation, from t = 0 to t = 1. I train it at 64 points and test it at 32 to 2048 points.

This is v2.1, which fixes some problems in v1 (old result is in [v1 results](https://github.com/RaTa0314/FNO-1D-jax-/blob/v1-original/EXPERIMENT.md)). What I changed is in the [README](README.md#changes-in-v21). v2 is the same without the channel MLP.

The numbers below are relative L2 errors on 200 test samples, averaged over 3 seeds.

## v1 vs v2.1
The main changes between v1 and v2.1 are
 - a new weight initialization for spectral convolution
 - one more activation and linear layer for lifting and projection
 - a channel MLP in each Fourier layer.

I expected that the first two would make the model predict more precisely by a better initial setup and better decoding ability. I added the channel MLP to follow neuraloperator.

<p>
  <img src="images/error_vs_resolution.png" width="80%" alt="Error of v1, v2, v2 + positional embedding and v2.1 at different resolutions">
</p>

v2.1 is about 48% better than v1 at 2048 points. The error is almost the same from 256 to 2048 points, although I only train at 64.

## Ablation
To see which change helps, I added the changes to v1 step by step ($\nu$ = 0.01, error at 2048 points):

| Change | Error before | Error after | Effect |
|---|---|---|---|
| New lifting and projection | 0.00402 (v1) | 0.00242 | 40% better |
| New spectral init | 0.00242 | 0.00280 (v2) | 16% worse |
| Channel MLP | 0.00280 (v2) | 0.00208 (v2.1) | 26% better |

The new lifting and projection help the most. The channel MLP also helps, but it takes about 40% more training time on my CPU.

Unlike what I expected, the new spectral init is worse. It is also worse when I only add it to v1 (from 0.00402 to 0.00556). But I only tested one problem, so I keep it to follow neuraloperator.

## Positional embedding
With positional embedding, the input is (u0(x), x) instead of only u0(x). I tested it on v2, and it is about 12% worse (v2 + positional embedding in the figure above).

This problem is periodic, so a shifted u0 just gives a shifted uT. FNO without positional embedding already has this property.

## Appendix

Errors at different resolutions (I ran v2.1 only for $\nu$ = 0.01):

|| 2048 | 256 | 64 | 32 |
|---|---|---|---|---|
| $\nu$ = 0.1, v1 | 0.00038 | 0.00038 | 0.00104 | 0.00374 |
| $\nu$ = 0.1, v2 | 0.00038 | 0.00038 | 0.00103 | 0.00377 |
| $\nu$ = 0.01, v1 | 0.00402 | 0.00402 | 0.00427 | 0.00647 |
| $\nu$ = 0.01, v2 | 0.00280 | 0.00280 | 0.00311 | 0.00557 |
| $\nu$ = 0.01, v2 + positional embedding | 0.00313 | 0.00313 | 0.00340 | 0.00575 |
| $\nu$ = 0.01, v2.1 (channel MLP) | 0.00208 | 0.00209 | 0.00246 | 0.00505 |

Parameters:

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
| lr | 1e-3 with cosine decay (no decay in nu0.1_fixed_lr) |

The configs use seed 0. Change `seed` and `run_name` for seed 1 and 2.

The figures below are from v2 (nu0.01_cos_lr_mlp is v2.1). Left to right: seed 0, 1, 2.

### [nu0.1_fixed_lr](configs/nu0.1_fixed_lr.json)
Loss curves are very unstable, and the results vary a lot between seeds. It's possible that with a fixed lr the parameters keep bouncing around the minimum. The error at 2048 points is 0.0074 - 0.195 for v1 and 0.019 - 0.105 for v2, so I can't compare them here.

Loss
<p>
  <img src="images/v2_nu0.1_fixed_lr_s0/train_loss.png" width="32%">
  <img src="images/v2_nu0.1_fixed_lr_s1/train_loss.png" width="32%">
  <img src="images/v2_nu0.1_fixed_lr_s2/train_loss.png" width="32%">
</p>

Prediction vs solver (test sample #99 of seed 0)
<p>
  <img src="images/v2_nu0.1_fixed_lr_s0/pred_result_v2_nu0.1_fixed_lr_s0_No99.png" width="32%">
  <img src="images/v2_nu0.1_fixed_lr_s1/pred_result_v2_nu0.1_fixed_lr_s0_No99.png" width="32%">
  <img src="images/v2_nu0.1_fixed_lr_s2/pred_result_v2_nu0.1_fixed_lr_s0_No99.png" width="32%">
</p>

Error at different resolutions
<p>
  <img src="images/v2_nu0.1_fixed_lr_s0/exp_discretization.png" width="32%">
  <img src="images/v2_nu0.1_fixed_lr_s1/exp_discretization.png" width="32%">
  <img src="images/v2_nu0.1_fixed_lr_s2/exp_discretization.png" width="32%">
</p>

### [nu0.1_cos_lr](configs/nu0.1_cos_lr.json)
With lr decay, the loss curves are smoother at the end and the seeds are close. But this case is too easy, because one mode has almost all of the energy. v1 and v2 are almost the same here.

Loss
<p>
  <img src="images/v2_nu0.1_cos_lr_s0/train_loss.png" width="32%">
  <img src="images/v2_nu0.1_cos_lr_s1/train_loss.png" width="32%">
  <img src="images/v2_nu0.1_cos_lr_s2/train_loss.png" width="32%">
</p>

Prediction vs solver (test sample #99 of seed 0)
<p>
  <img src="images/v2_nu0.1_cos_lr_s0/pred_result_v2_nu0.1_cos_lr_s0_No99.png" width="32%">
  <img src="images/v2_nu0.1_cos_lr_s1/pred_result_v2_nu0.1_cos_lr_s0_No99.png" width="32%">
  <img src="images/v2_nu0.1_cos_lr_s2/pred_result_v2_nu0.1_cos_lr_s0_No99.png" width="32%">
</p>

Error at different resolutions
<p>
  <img src="images/v2_nu0.1_cos_lr_s0/exp_discretization.png" width="32%">
  <img src="images/v2_nu0.1_cos_lr_s1/exp_discretization.png" width="32%">
  <img src="images/v2_nu0.1_cos_lr_s2/exp_discretization.png" width="32%">
</p>

### [nu0.01_cos_lr](configs/nu0.01_cos_lr.json)
The solutions are not only a single mode anymore. It is harder, but FNO can still solve it.

Loss
<p>
  <img src="images/v2_nu0.01_cos_lr_s0/train_loss.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_s1/train_loss.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_s2/train_loss.png" width="32%">
</p>

Prediction vs solver (test sample #67 of seed 0)
<p>
  <img src="images/v2_nu0.01_cos_lr_s0/pred_result_v2_nu0.01_cos_lr_s0_No67.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_s1/pred_result_v2_nu0.01_cos_lr_s0_No67.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_s2/pred_result_v2_nu0.01_cos_lr_s0_No67.png" width="32%">
</p>

Error at different resolutions
<p>
  <img src="images/v2_nu0.01_cos_lr_s0/exp_discretization.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_s1/exp_discretization.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_s2/exp_discretization.png" width="32%">
</p>

### [nu0.01_cos_lr_grid](configs/nu0.01_cos_lr_grid.json)
Same as above, with positional embedding.

Loss
<p>
  <img src="images/v2_nu0.01_cos_lr_grid_s0/train_loss.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_grid_s1/train_loss.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_grid_s2/train_loss.png" width="32%">
</p>

Prediction vs solver (test sample #67 of seed 0)
<p>
  <img src="images/v2_nu0.01_cos_lr_grid_s0/pred_result_v2_nu0.01_cos_lr_grid_s0_No67.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_grid_s1/pred_result_v2_nu0.01_cos_lr_grid_s0_No67.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_grid_s2/pred_result_v2_nu0.01_cos_lr_grid_s0_No67.png" width="32%">
</p>

Error at different resolutions
<p>
  <img src="images/v2_nu0.01_cos_lr_grid_s0/exp_discretization.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_grid_s1/exp_discretization.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_grid_s2/exp_discretization.png" width="32%">
</p>

### [nu0.01_cos_lr_mlp](configs/nu0.01_cos_lr_mlp.json)
Same as nu0.01_cos_lr, with the channel MLP (no positional embedding).

Loss
<p>
  <img src="images/v2_nu0.01_cos_lr_mlp_s0/train_loss.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_mlp_s1/train_loss.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_mlp_s2/train_loss.png" width="32%">
</p>

Prediction vs solver (test sample #67 of seed 0)
<p>
  <img src="images/v2_nu0.01_cos_lr_mlp_s0/pred_result_v2_nu0.01_cos_lr_s0_No67.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_mlp_s1/pred_result_v2_nu0.01_cos_lr_s0_No67.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_mlp_s2/pred_result_v2_nu0.01_cos_lr_s0_No67.png" width="32%">
</p>

Error at different resolutions
<p>
  <img src="images/v2_nu0.01_cos_lr_mlp_s0/exp_discretization.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_mlp_s1/exp_discretization.png" width="32%">
  <img src="images/v2_nu0.01_cos_lr_mlp_s2/exp_discretization.png" width="32%">
</p>
