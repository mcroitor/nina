# Backpropagation and optimization

`BackpropagationTrainer` updates the supplied network in place. Use a rate
in `(0, 1]`. The defaults are SGD and a constant schedule. `Network::Create()`
starts with zero weights; ReLU's slope is zero at zero. Set weights explicitly
or use `initializeWeights()` before training. It also zeros all biases.

## Loss functions

For prediction `p`, target `t` and output count `n`, MSE returns
`min(255, round(sum((p − t)²) / n))`. The gradient approximates the slope
before saturation: `byte(round(2 × (p − t) / n))`. Saturation occurs once
after averaging, as shown by the second example below.

```php
<?php
require 'src/autoload.php';
$loss = new MeanSquaredError();
echo $loss->calculate([16], [0]), PHP_EOL;
echo $loss->calculate([16, 0], [0, 0]), PHP_EOL;
echo json_encode($loss->derivative([16, 0], [0, 0])), PHP_EOL;
```

```text
255
128
[16,0]
```

CrossEntropy rounds the target-weighted mean of class costs
`round(16 × ln(255 / max(1, p)))`. For positive target mass `s = sum(t)`,
`derivative()` uses `byte(round(−16 × t / (s × max(1, p))))`.
With built-in CrossEntropy and an all-Softmax output the trainer instead
uses `byte(p − round(255 × t / s))` directly as the output delta.
Zero target mass yields zero loss and gradient. See the [example](api.md#multiclass-training-and-bias).

## Gradients and updates

The training pass caches sums and activations. For a manual update pass the
unchanged result of `forwardPass()` to `backwardPass()`. A fresh pass is
required after an update. `computeParameterGradients()` computes gradients
without updating parameters. The weight gradient is `byte(delta × input)`;
the bias gradient is `byte(delta)`. Hidden layers use the transposed
weight matrix and integer slopes, including cross terms for grouped Softmax.

Clipping and averaging interpret gradient bytes as −128…127. Per-cell
clipping includes bias, first by value and then by norm. Limits
are converted to integers; a positive limit below one can zero a gradient.
Mini-batches accumulate signed values in wider integers and divide by the
actual batch size, including a short final batch. The trainer clips again
after averaging. L1 and L2 regularize weights only.

SGD, Adam and RMSprop validate a whole gradient row before changing their
state. Invalid gradients leave the cell, moments and step counter unchanged.

Plain SGD adds `round(−rate × signed_gradient)`. Momentum, Nesterov, Adam
and RMSprop change the step calculation. Every optimizer rounds its signed
correction and clamps the resulting parameter to 0…255. A correction smaller
than half a unit vanishes. A gradient byte of 255 means −1. Large positive
slopes can also wrap into the negative range. Check actual predictions when
evaluating convergence.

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

[Sparse training restrictions](api.md#sparse-training) · [Historical formulas](backpropagation-float.md)
