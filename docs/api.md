# NiNa 2.0.0 API

PHP 8.3+. Run each example separately from the repository root.
The public classes below are in `mc\nina` unless a subnamespace is shown.
The [quick start](../QUICKSTART.md) demonstrates a complete training step.

## Cell - Neuron

`Cell` takes a nonempty name, a nonempty DNA array, an optional activation
(default ReLU) and a trainable integer bias initialized to zero by default.
Use dense zero-based lists for computation. Bias cannot be disabled.
`Cell::fromSignedWeights('x', [-2, 3], bias: 8)` accepts effective weights
in −128…127. This is equivalent to `new Cell('x', [126, 131], bias: 8, signed: true)`.
The constructor and DNA accessors always use stored bytes. Subtract `zeroPoint()`
(128 for signed cells, otherwise 0) for the effective weight. Bias stays unsigned.
`GetDna()`, `GetValue()` and `getBias()` expose byte parameters.
`Cell::Create` clamps its integer `$value` and `$bias` to 0…255.

| Value | Rule |
|---|---|
| DNA and bias | Clamp integers to `[0, 255]`; reject out-of-range imports |
| `applyDeltas()` | Add a rounded signed amount, then clamp; `+255` adds 255 |
| `updateWeights()` | Multiply signed gradients by the negative learning rate, then apply deltas directly |
| Network inputs | Whole numbers in 0…255; strings and fractions are rejected |
| `CalculateRaw()` | `bias + round(dot / 2^shift)` using a wide integer sum; constructor `shift` defaults to 0 |
| `Calculate()` | Apply the activation to the scaled sum including bias |
| MSE | Rounded mean of squared errors, 0…65025 |

`ForwardPass()` caches the inputs, sum and output. Read them with
`getLastInputs()`, `getLastWeightedSum()` and `getLastActivation()`.
`clearCache()` and parameter updates invalidate the cache.

## Layer - Layer

`new Layer($name, $cells)` groups cells in insertion order. `GetSize()` counts
cells. `GetCell($index)` is zero-based. `Layer::Create($size)` builds a square
layer with zero weights and zero biases.

## Network - Neural Network

`new Network($name, $layers)` accepts ordered layers. Match every subsequent
cell's input width to the previous layer's output count. `Network::Create`
builds equal-width square layers. Hidden ReLU layers start as identities.
The output layer and other activations start with zero weights.
`RandomUniformInitializer()` defaults to effective weights 1…3. Explicit
bounds refer to stored bytes, including for signed cells.
`initializeWeights()` replaces DNA and
resets biases to zero. `Calculate()` requires an exact-width list of bytes.
`GetLayerSize()` counts first-layer cells;
`GetLayer(0)->GetCell(0)->GetSize()` gives the input width.

Initializers return stored bytes. For signed cells, `initializeWeights()` uses
`initializer\SignedInitializer::initializeSigned()` when available, otherwise
`initialize()`. He and Xavier center the distribution and still dispatch to
subclass overrides of `initialize()`. The signed factory copies coefficients
even when the input list contains PHP references.

## Activation functions

All built-ins implement `activation\ActivationFunction`. `activate(int $x)`
and `derivative(int $x)` return integers. `getRange()` returns `[0, 255]`.
For `z = (x − 128) / 16`, Sigmoid approximates `255 / (1 + exp(−z))` and
Tanh approximates `255 × (1 + tanh(z)) / 2`. ReLU clamps to 0…255.
Derivatives approximate continuous slopes before rounding.

Built-in Softmax cells in one layer form a group, even in mixed layers.
`activateVector()` distributes 255 units by largest remainder, breaking ties
in input order. A singleton returns 255 and has zero derivative.
`getActivationDerivative()` returns the diagonal term; `derivativeVector()`
returns the rounded signed Jacobian.
Custom `Cell` subclasses cannot supply built-in grouped Softmax logits.

## Multiclass training and bias

```php
<?php
require 'src/autoload.php';
use mc\nina\activation\Softmax;

$net = new Network('classes', [new Layer('out', [
    new Cell('A', [1, 0], new Softmax(), 0),
    new Cell('B', [0, 1], new Softmax(), 0),
])]);
$trainer = new BackpropagationTrainer($net, new CrossEntropy(), 0.1);
$p = $trainer->forwardPass([2, 1]);
echo json_encode($p), PHP_EOL;
echo $trainer->lossFromLastForward([0, 1]), PHP_EOL;
$trainer->backwardPass($p, [0, 1]);
```

```text
[131,124]
12
```

`BackpropagationTrainer` accepts a network, a loss, a learning rate in `(0, 1]`,
an optional optimizer (default SGD) and an optional schedule (default constant).
Supply targets as lists of whole numbers from 0 to 255 matching the output width.
Both batch methods validate every input and target before the first update.
Dense inputs must be exact-width lists of whole numbers from 0 to 255.
Scheduled rates must stay in `(0, 1]`. Both clipping limits accept `null` or
a finite value of at least 1. `CrossEntropy::derivative()` returns Q16 integers.
MSE returns integer numerators with denominator `MeanSquaredError::derivativeScale($n)`.
Decorators should forward [gradient metadata](backpropagation.md#custom-losses-and-decorators).
`targetLoss` must be `null` or a finite, non-negative number.
`trainSingle()` returns the loss before the update. `trainBatch()` accepts
`[input, target]` pairs and returns rounded epoch means. Only single-example
updates append to `getLossHistory()`. A partial batch uses its actual size.

`computeGradients()` returns weight gradients by layer, cell and input index.
All parameter gradients use `getGradientScale()` as their common denominator.
Custom optimizers must accept `int $gradientScale = 1` as the fifth argument
of `updateWithBias()` and divide both weight and bias gradients by it.
`computeParameterGradients()` returns `weights` and `biases` for every cell.
Neither method updates parameters. The optimizer
uses signed integer gradients and fixed-point residuals. Clipping applies per cell to weights and
bias together, first by value and then by norm. Mini-batches average signed
gradients before a second clipping pass. Learning rates and optimizer moments
retain floating-point precision. L1 and L2 apply only to weights.

If a trainer update fails, NiNa restores the weights and biases of the current
step. SGD, Adam and RMSprop also restore moments, counters and fractional
remainders. Earlier successful updates remain in effect. Custom optimizers
can implement `optimizer\CheckpointableOptimizer` to restore their own state.

With built-in Softmax across the output and `loss\CrossEntropy`, the fused
step uses cached byte probabilities and targets scaled by their total mass.
For any manual backward pass, supply the last prediction unchanged. Refresh
the forward pass after an update, a failed pass or a parameter change.
Another trainer using the same cells can replace their caches. Both
`backwardPass()` and `lossFromLastForward()` reject a replaced cache even
when the new prediction is identical.
See [backpropagation](backpropagation.md) for formulas and limitations.

## Text encoding

`text\HashingEncoder` uses overlapping byte windows, including NUL, case,
BOM and line endings. UTF-8 sequences may be split. Each window increments
`crc32($gram) & ($dimension - 1)`. `none` produces counts modulo 256;
`l2` rounds `255 × count / norm` after merging collisions. Short inputs yield
empty vectors. `fromArray()` requires exactly the fields shown here:

```json
{"type":"hashing","version":"byte-ngram-v2","unit":"byte","hash":"crc32-low-bits","n":3,"dimension":4096,"normalization":"l2"}
```

Choose `n` from 1 to 8 and a power-of-two dimension from 2 to 16777216.
Save the configuration alongside the model. Version `byte-ngram-v1` is rejected.

```php
<?php
require 'src/autoload.php';
use mc\nina\text\HashingEncoder;

foreach (['none', 'l2'] as $mode) {
    $encoder = new HashingEncoder(16, 3, $mode);
    echo json_encode($encoder->encode('ababa')->entries()), PHP_EOL;
}
```

```text
{"14":3}
{"14":255}
```

## Sparse prediction

`vector\SparseVector` requires a positive dimension and zero-based integer
indices in range. Input values must be whole numbers in 0…255; zeros are dropped.
`entries()` returns the sorted map, `nnz()` the number of entries, and
`toDense()` allocates the full width. `fromDense()` requires a nonempty list.
`Network::calculateSparse()` requires the exact input width and built-in
first-layer cells and layer. It preserves training caches. For H first-layer
cells and K entries, the first layer performs H × K products. Weights stay dense.

## Sparse training

```php
<?php
require 'src/autoload.php';
use mc\nina\vector\SparseVector;

$cell = new Cell('r', [1, 2, 3], new ReLU(), 1);
$net = new Network('demo', [new Layer('first', [$cell])]);
$trainer = new BackpropagationTrainer($net, new MeanSquaredError(), 0.25);
$x = new SparseVector(3, [1 => 2]);
echo $net->calculateSparse($x)[0], PHP_EOL;
$g = $trainer->computeSparseParameterGradients($x, [4]);
echo json_encode($g['weights'][0][0]->entries()), PHP_EOL;
echo $g['biases'][0][0], PHP_EOL;
echo $trainer->trainSparseSingle($x, [4]), PHP_EOL;
```

```text
5
{"1":4}
2
1
```

Signed sparse gradient vectors cannot be reused as external input.
`computeSparseParameterGradients()` accepts any optimizer; only first-layer
weight rows are sparse. Sparse updates require built-in SGD with zero momentum,
Nesterov off and zero L1/L2. Otherwise call `toDense()` and `trainBatch()`.
`trainSparseBatch()` validates all pairs before updating. Empty vectors still
contribute to bias updates. Sparse training invalidates the dense forward cache.

## Trainer - Trainer

`new Trainer($network, pull: 50, mutationRate: 10)` creates a genetic trainer.
`Train()` accepts strings or arrays. `TrainBatch()` accepts pairs or records
with `input` and `target`. Retrieve the selected network with `getBestNetwork()`.
See [genetic training](genetic_algorithm.md).

## Predictor - Predictor

`(new mc\nina\Predictor($network))->Predict($string)` converts a nonempty
string to raw bytes, calls `Calculate()` and returns a binary string.
`mc\string2array()` and `mc\array2string()` use byte codes.

### Migration from earlier experimental builds

Six standalone `mc` helpers were removed. For single bytes, replace
`char2float()` and `float2char()` with `ord()` and `chr()` when working on
the byte scale. To retain the old normalized scale, use `ord($c) / 255` and
`chr((int) (max(0, min(1, $x)) * 255))`. Replace `limit()` with
`max($min, min($max, $x))` for ordered bounds and `array_random($size)`
with `(new mc\nina\initializer\RandomUniformInitializer(0, 255))->initialize($size)`
for positive sizes. Move `print_array()` and `manhattan_distance()` into
application code if you need console formatting or L1 distance.

## Model serialization

As of NiNa 2.0.0, NINA 2.1 and 2.2 are frozen until further notice.
Keep the binary layout, field meanings, version selection and JSON format markers
unchanged. `php tests/test_serialization.php` checks that both reference models
can be read and written byte for byte.

`Cell`, `Layer` and `Network` expose `Json()`, `Load()`, `toArray()` and
`fromArray()`. Each JSON cell requires `format` (`nina-wide-2.1` for unsigned
or `nina-signed-2.2` for signed weights), `name`, `dna`,
`activation`, `bias` and `shift`. Unversioned models are rejected.
Call `save()` on a `serialization\BinaryModelSerializer` instance to write NINA 2.1 or 2.2, one byte per
weight and bias. It requires a local destination directory and defaults
to no overwrite. `load()` accepts only NINA 2.1 and 2.2. JSON weights and biases
must be integers from 0 to 255. Retrain floating-point models from scratch.
`loadWithDigest()` returns `[network, raw SHA-256, byte count]`. CRC32B checks
accidental corruption. The writer requires standard classes and built-in activations.

Default reader/writer limits: 16777216 bytes, 65536 bytes per name,
4096 layers, 32768 cells and 500000 weights. Invalid binary data can raise
`exception\SerializationException`. For the binary checks run
`php tests/test_byte_arithmetic.php`.

### NINA 2.1 layout

NINA 2.2 uses the same layout with minor version `02` and bit 7 of each
cell's flags indicating signed weights. Bits 2–6 encode `shift` in 0…30.
Version 2.2 requires at least one signed cell. Version 2.1 forbids bit 7.

Counts and byte lengths are unsigned 32-bit little-endian integers. A string
is a length followed by that many bytes. Fields occur in this order:

1. Eight bytes `4E 49 4E 41 02 01 00 00`, layer count and network name.
2. For each layer: name and cell count, then its cells in order.
3. For each cell: name, one activation byte (1 ReLU, 2 Sigmoid, 3 Tanh,
   4 Softmax), one flags byte and weight count. Bit 0 must be clear; bit 1
   must be set. Bits 2–6 encode `shift` and bit 7 indicates signed weights.
4. DNA is a dense list of one-byte weights. Keyed DNA is rejected.
   The required bias byte follows the last weight of that cell.
5. Four raw CRC32B bytes over the preceding data, followed by EOF.

The format stores network parameters. Keep encoder settings, optimizer state
and training history separately. See [the writer](../src/mc/nina/serialization/BinaryModelSerializer.php).

## Maintenance

Run `php tests/test_documentation.php` after changing the API or examples.
For each runnable PHP block in current guides, follow the closing fence with
a blank line and a `text` block containing the exact expected stdout.
Examples run in separate PHP processes from the repository root.
