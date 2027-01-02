# Backpropagation and optimization

`BackpropagationTrainer` updates the supplied network in place. Use a rate
in `(0, 1]`. The defaults are SGD and a constant schedule. `Network::Create()`
starts ReLU networks with identity hidden layers and zero output weights.
`initializeWeights()` replaces the weights and zeros all biases.
ReLU uses the inward slope 1 at both zero and 255. For large inputs, adjust the
weights or use a suitable `shift` on each cell.

## Loss functions

For prediction `p`, target `t` and output count `n`, MSE returns
`round(sum((p − t)²) / n)`. Losses and epoch averages retain the full
range 0…65025. The derivative is `2 × (p − t) / n`. `derivative()` returns
integer numerators: `p − t` for even `n`, `2 × (p − t)` for odd `n`.
The common denominator is `MeanSquaredError::derivativeScale($n)` (`n/2`
or `n`, respectively). For 1000 outputs and an error of 100, the optimizer
receives 100 with denominator 500 and can accumulate the 0.2 step at rate 1.

```php
<?php
require 'src/autoload.php';
$loss = new MeanSquaredError();
echo $loss->calculate([16], [0]), PHP_EOL;
echo $loss->calculate([16, 0], [0, 0]), PHP_EOL;
echo json_encode($loss->derivative([16, 0], [0, 0])), PHP_EOL;
```

```text
256
128
[16,0]
```

CrossEntropy rounds the target-weighted mean of class costs
`round(16 × ln(255 / max(1, p)))`. For positive target mass `s = sum(t)`,
`derivative()` returns Q16 integers `round(−65536 × 16 × t / (s × max(1, p)))`.
The trainer multiplies by the activation slope before converting to the same
255-unit scale used by the fused gradient. Custom CrossEntropy subclasses
must return Q16 probability derivatives too.
With built-in CrossEntropy and an all-Softmax output the trainer instead
uses `p − round(255 × t / s)` directly as the output delta.
Zero target mass yields zero loss and gradient. See the [example](api.md#multiclass-training-and-bias).

### Custom losses and decorators

Forward `LossFunction::getInfo()` when wrapping an unchanged loss. The trainer
reads `derivative_scale` (a positive integer or a function of output width,
default 1) once at construction. Without `gradient_gain` it retains the scale
through backpropagation, clipping and averaging. With `gradient_gain` it
multiplies by that gain and divides by the scale after applying the output
activation. CrossEntropy uses 65536 and 255, respectively. Its optional
`softmax_gradient` callable returns logit gradients directly for all-Softmax
outputs. Remove that entry if you change the derivative in a decorator.

## Gradients and updates

The training pass caches sums and activations. For a manual update pass the
unchanged result of `forwardPass()` to `backwardPass()`. A fresh pass is
required after an update. `computeParameterGradients()` computes gradients
without updating parameters. For all gradient APIs, divide the reported
integers by `getGradientScale()` for interpretation. Pass the integers and
that denominator to `updateWithBias()` for manual updates. Built-in optimizers
account for the denominator before computing moments and regularization.
The weight gradient is `round(delta × input / 2^shift)`;
the bias gradient is `delta`. Hidden layers propagate `round(weight × delta / 2^shift)`
per edge. Sigmoid and Tanh slopes use 16 fractional bits internally. The grouped
Softmax Jacobian product rounds after summing cross terms.

Gradients are signed PHP integers. Per-cell
clipping includes bias, first by value and then by norm. Limits
below one are rejected. Norm clipping truncates individual components toward
zero, so use a limit large enough for the number of active coordinates.
Mini-batches accumulate signed values in wider integers and divide by the
actual batch size, including a short final batch. The trainer clips again
after averaging because rounding the mean can increase the norm. L1 and L2 regularize weights only. The penalty uses the
effective weight `w`: `L2 × w + L1 × sign(w)`. With regularization enabled,
the optimizer uses 16 fractional bits until it computes the step or moments.
For example, zero data gradient, `w = 100`, `L2 = 0.001` and rate `0.1`
give an SGD step of approximately `−0.01`, which accumulates across updates.

SGD, Adam and RMSprop validate a whole gradient row before changing their
state. Invalid gradients leave the cell, moments and step counter unchanged.
The trainer also checkpoints parameters and optimizer state for one update
(one example or one mini-batch). If a later cell fails, it restores earlier
cells and the failing cell, invalidates the trainer cache and rethrows the
error. The sparse first layer records only the touched coordinates and bias.
Earlier batches and epoch schedule changes remain in effect. Custom optimizer
state needs an `optimizer\CheckpointableOptimizer::optimizerRollback()` callback;
subclasses with additional state should also call the parent rollback.

Plain SGD computes `−rate × signed_gradient`. Momentum, Nesterov, Adam
and RMSprop change the step calculation. Each optimizer carries the signed
fractional remainder in units of 1/65536 across steps. Parameters saturate at
0 and 255. Resetting the optimizer clears the remainders. `update()` updates
only weights; `updateWithBias()` includes the bias. Only model parameters
and architecture persist. Check actual predictions when evaluating convergence.

## Epochs

`trainBatch()` and `trainSparseBatch()` take `[input, target]` pairs.
The trainer checks all input and target widths and values before the first
update. `targetLoss` must be finite and non-negative when supplied.
The schedule runs at the beginning of each epoch. Available schedules include
`ConstantSchedule`, `StepDecaySchedule`, `ExponentialSchedule` and
`PlateauSchedule` in `mc\nina\schedule`. `setLearningRate()` sets the base rate.
The return value contains rounded epoch means; `targetLoss` stops training
when this mean is at or below the threshold. A rounded zero can hide small
errors. `getLossHistory()` records single updates, including batches with
`batchSize: 1`.

[Sparse training restrictions](api.md#sparse-training)
