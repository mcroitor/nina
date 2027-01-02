# Historical API notes: floating-point NiNa

> Archived for migration only. The examples, formats and signatures below predate
> `experiment/char`. Use the [current API reference](api.md) for this branch.

## Text encoding

Run from the project root with PHP 8.3 or later:

```php
<?php
require 'src/autoload.php';
use mc\nina\text\{HashingEncoder, NGramEncoder};

$encoder = new HashingEncoder(dimension: 16, n: 3, normalization: 'none');
echo implode(', ', iterator_to_array((new NGramEncoder(3))->grams('ababa'))), PHP_EOL;
// aba, bab, aba
$json = json_encode($encoder->toArray(), JSON_THROW_ON_ERROR);
$restored = HashingEncoder::fromArray(json_decode($json, true, flags: JSON_THROW_ON_ERROR));
$input = $restored->encode('ababa');
echo json_encode($input->entries(), JSON_THROW_ON_ERROR), PHP_EOL; // {"14":3}
```

`mc\nina\text\TextEncoder` exposes `encode(string $text): SparseVector` and `toArray(): array`.
Use `$network->calculateSparse($input)` with a first layer matching the dimension.
Save the encoder configuration alongside the model and reuse it for every prediction.
For `new HashingEncoder()` the complete configuration is:

```json
{"type":"hashing","version":"byte-ngram-v1","unit":"byte","hash":"crc32-low-bits","n":3,"dimension":4096,"normalization":"l2"}
```

`HashingEncoder::fromArray()` requires exactly these keys in any order. The first four
values are fixed. `n` is an integer from 1 to 8, `dimension` an integer power of two
from 2 to 16777216, and `normalization` either `none` or `l2`. Invalid configurations
throw `InvalidArgumentException`.

`NGramEncoder::grams()` yields overlapping byte windows at offsets 0 through L−n.
All bytes are significant, including case, BOM, NUL, spaces and line endings. A window
can split a UTF-8 character. For example, `я` occupies two UTF-8 bytes and yields one
window when n=2. Each window adds one to `crc32($gram) & ($dimension - 1)`.
Different windows can share a bucket. `none` returns counts; `l2` divides each count
by the Euclidean norm of the combined counts. A short or empty input stays all zero.

| Bytes | n | Dimension | Counts | L2 values |
|---|---:|---:|---|---|
| `abcde` | 3 | 16 | 2:1, 9:1, 15:1 | 1/√3 each |
| `ababa` | 3 | 16 | 14:3 | 14:1 |
| `aaaa` | 3 | 4096 | 813:2 | 813:1 |
| `ab` | 3 | 4096 | empty | empty |
| empty | 1 | 16 | empty | empty |

For fixed n, encoding takes O(L + K log K) time and O(K) extra space for K occupied
buckets. Hashing discards feature identities and cannot recover the original text.

## Sparse prediction

NiNa 1.4.0 requires PHP 8.3+. Run this example from the project root:

```php
<?php
require 'src/autoload.php';
use mc\nina\{Cell, Layer, Network};
use mc\nina\vector\SparseVector;

$cell = new Cell('relu', [3, 1, 0, 2, 4], null, 0.5);
$net = new Network('demo', [new Layer('first', [$cell])]);
$x = new SparseVector(5, [4 => -1, 0 => 2, 2 => 0]);
echo $net->calculateSparse($x)[0], PHP_EOL; // 2.5
```

`dimension()` is the positive input width. `entries()` returns a sorted map of zero-based
integer indices to nonzero floats; `nnz()` counts them. Supply finite integers or floats.
PHP may coerce duplicate keys before construction: accumulate repeated features yourself.
An empty map is valid. `SparseVector::fromDense($list)` requires a nonempty list;
`toDense()` explicitly allocates a list of the full width.

`calculateSparse()` requires standard first-layer `Layer` and `Cell` classes with list
weights of exactly the input width. It preserves training caches and uses normal dense
prediction after the first layer. There is no automatic padding, truncation or path selection.
Construction costs O(K log K) for K entries, and H cells perform H × K products.
Weights still occupy O(DH) space. For dense data, prefer `Calculate()` and measure
preparation costs separately.

## Sparse training

Run from the project root with PHP 8.3+:

```php
<?php
require 'src/autoload.php';
use mc\nina\{BackpropagationTrainer, Cell, Layer, Network};
use mc\nina\activation\ReLU;
use mc\nina\loss\MeanSquaredError;
use mc\nina\vector\SparseVector;

$cell = new Cell('r', [1, 2, 3], new ReLU(), 0.5);
$net = new Network('demo', [new Layer('first', [$cell])]);
$trainer = new BackpropagationTrainer($net, new MeanSquaredError(), 0.1);
$x = new SparseVector(3, [1 => 2]);
$g = $trainer->computeSparseParameterGradients($x, [4]);
// $g['weights'][0][0]->entries() === [1 => 2.0], $g['biases'][0][0] === 1.0
echo $trainer->trainSparseSingle($x, [4]), PHP_EOL; // 0.25 before updating
$losses = $trainer->trainSparseBatch([[$x, [4]], [new SparseVector(3, []), [0]]],
    epochs: 2, targetLoss: null, batchSize: 2);
```

Only built-in SGD with zero momentum, Nesterov off and zero L1/L2 can update sparse batches.
For other optimizers convert each input with `toDense()` and call `trainBatch()` explicitly.
`computeSparseParameterGradients()` works with any optimizer and leaves parameters and optimizer
state unchanged. Only first-layer weight rows are `SparseVector` objects. Bias entries are
floats or `null` for disabled biases. The trainer applies configured clipping.

Each pair consists of an exact-width vector and a finite numeric target list matching the
output width. The trainer checks all pairs before updating and processes them in iteration order.
An empty vector still contributes to enabled biases. `trainSparseBatch()` returns mean loss
per epoch, with the same schedule, stopping rule and defaults (`targetLoss: null`, `batchSize: 1`)
as `trainBatch()`. A partial batch uses its actual size, including examples with zero contribution.
Only single-example updates append to `getLossHistory()`.

Sparse training invalidates the dense forward cache. Call `forwardPass()` again before
`backwardPass()` or reading first-layer `getLastInputs()`. Sparse inference remains cache-neutral.
For H first-layer cells and a union U of batch indices, accumulation uses H × ΣK products
and up to H × |U| weight updates. PHP maps can exceed dense storage when U is large.

## Multiclass training and bias

```php
require_once __DIR__ . '/src/autoload.php'; // script in project root
use mc\nina\activation\Softmax;
use mc\nina\loss\CrossEntropy;
use mc\nina\optimizer\SGD;

$net = new Network('classes', [new Layer('output', [
    new Cell('A', [1, 0], new Softmax(), 0.0),
    new Cell('B', [0, 1], new Softmax(), 0.0),
])]);
$trainer = new BackpropagationTrainer($net, new CrossEntropy(), 0.1, new SGD());
$p = $trainer->forwardPass([2, 1]); // [0.731059, 0.268941] rounded
$loss = $trainer->lossFromLastForward([0, 1]); // 1.313262 rounded
$trainer->backwardPass($p, [0, 1]);
$updated = $net->Calculate([2, 1]);
```

All built-in Softmax cells in a layer share one normalization group, even when separated by other activations. A single member has output 1 and derivative 0. `getActivationDerivative()` gives the diagonal `p*(1-p)` for a member. Training uses the full Jacobian-vector product in linear time. `derivativeVector()` remains available for an explicit matrix. A custom Cell with built-in Softmax is rejected because the layer cannot safely bypass custom methods to collect logits. Custom activation derivatives still receive the pre-activation value.

For a complete built-in Softmax output and the exact `CrossEntropy` class, `lossFromLastForward()` evaluates the cached logits. Targets may sum to a value other than one. With logits `[1000,-1000]` and target `[0,1]`, the loss is 2000; direct `CrossEntropy::calculate()` on probabilities still clips at epsilon. A manual backward pass in this mode requires the same prediction and a target matching the output width. After a failed forward pass, parameter changes or an update, call `forwardPass()` again. Do not interleave trainers on the same network.

`Cell` accepts `?float $bias = null` after the activation. `getBias()` returns null when disabled. `setBias(float $bias)` changes only an enabled, finite value. `Cell::Create`, `Layer::Create` and `Network::Create` accept `withBias: true` for zero initialization. `initializeWeights()` zeros enabled biases; `Born()` preserves them. Neither DNA nor fan-in includes bias.

`computeParameterGradients($input, $expected)` returns `weights` (the same shape as `computeGradients`) and `biases[layer][cell]` (float or null). Neither API updates parameters or optimizer state. Clipping applies first by value and then by joint per-cell norm, per sample and again after mini-batch averaging. L1/L2 apply to weights only. State is per Cell instance. With bias, implement `mc\nina\optimizer\BiasAwareOptimizer::updateWithBias(Cell $cell, array $gradients, float $biasGradient, float $learningRate): void`. Subclasses overriding `update()` must also implement the joint step. Built-in weight-only `update()` rejects enabled bias. There is no full rollback of earlier cell updates on a later numerical failure.

## Model serialization

```php
require_once __DIR__ . '/src/autoload.php'; // script at repository root
$serializer = new \mc\nina\serialization\BinaryModelSerializer();
$model = $serializer->load('tests/fixtures/serialization/mixed.nina');
$serializer->save($model, 'copy.nina'); // overwrite defaults to false
$json = $model->Json();
$copy = \mc\nina\Network::Load($json);
```

`Network`, `Layer` and `Cell` expose `toArray(): array` and `static fromArray(array $data): self`.
`Network::layersInOrder()` and `Layer::cellsInOrder()` yield the original objects in insertion order with sequential indices.
External collection keys are discarded. DNA keys and order are preserved. `Json()` and `Load()` retain the legacy activation defaults.
Standard networks use one JSON call per direction. Custom Layer JSON overrides retain the legacy path and may incur additional conversions.
Subclasses defining any new method name need compatible signatures. The binary writer rejects subclasses and custom activations.

`BinaryModelSerializer::save(Network $network, string $path, bool $overwrite = false): void` stages a local file in the destination directory. The directory must exist. Exclusive publication requires filesystem hard-link support. `load(string $path): Network` validates NINA 1.0/1.1, CRC32B, EOF and architecture. `loadWithDigest(string $path): array` additionally returns the raw SHA-256 and byte count as `[network, digest, bytes]`. Format errors raise `mc\nina\exception\SerializationException`. CRC detects accidental corruption; it does not authenticate a file.

Any enabled bias selects NINA 1.1. Readers limited to 1.0 cannot load it. JSON omits disabled biases and accepts a missing key or null. A numeric zero enables a trainable parameter. Older JSON readers may discard this parameter.

Constructor limits (positive u32 within PHP integer range) are `maxBytes=16777216`, `maxNameBytes=65536` per name or DNA key, `maxLayers=4096`, `maxCells=32768` and `maxWeights=500000` per model. Adjust these to fit available memory; associative keys have higher overhead. Weight chunks contain at most 1024 doubles. Compare with the [NINA 2.1 layout](api.md#nina-21-layout).

`tools/convert_model.php --input=PATH --output=PATH --to=json|nina [--force]` rejects path aliases, unknown activations and unsupported metadata. JSON import accepts UTF-8, numeric weights, at most 16 MiB, nesting depth 16, 650000 commas and 80000 opening brackets/braces (including strings). Export checks weights after decoding with round-trip precision. Negative zero may lose its sign. Exit codes: 0 success, 2 usage, 1 failure. Diagnostics go to stderr. Use the [quick start](../QUICKSTART.md#model-files) for commands.

## 📚 Table of Contents

- [Core Classes](#core-classes)
  - [Cell](#cell---neuron)
  - [Layer](#layer---layer)
  - [Network](#network---neural-network)
  - [Trainer](#trainer---trainer)
  - [Predictor](#predictor---predictor)
- [Activation Functions](#activation-functions)
- [Exception System](#exception-system)
- [Utilities](#utilities)
- [Usage Examples](#usage-examples)

---

## Core Classes

### Cell - Neuron

Basic unit of neural network - individual neuron with weights and activation function.

#### Constructors

```php
public function __construct(
    string $name, 
    array $dna, 
    ?ActivationFunction $activationFunction = null
)
```

**Parameters:**

- `$name` (string) - Unique neuron name
- `$dna` (array) - Array of weights (float values)
- `$activationFunction` (ActivationFunction|null) - Activation function (default ReLU)

**Exceptions:**

- `ValidationException` - On invalid parameters
- `ComputationException` - On incorrect numerical values

**Example:**

```php
use mc\nina\Cell;
use mc\nina\activation\Sigmoid;

$cell = new Cell("neuron_1", [0.5, -0.3, 0.8], new Sigmoid());
```

```php
public static function Create(
    string $name, 
    int $size, 
    float $value = 0.0, 
    ?ActivationFunction $activationFunction = null
): Cell
```

**Parameters:**

- `$name` (string) - Neuron name
- `$size` (int) - Number of weights (input layer size)
- `$value` (float) - Initial value for all weights
- `$activationFunction` (ActivationFunction|null) - Activation function

**Returns:** `Cell` - New neuron object

**Exceptions:**

- `ValidationException` - When size <= 0 or invalid name
- `ComputationException` - On incorrect value

**Example:**

```php
$cell = Cell::Create("neuron_1", 5, 0.1, new ReLU());
```

#### Main Methods

```php
public function Calculate(array $values): float
```

Calculates neuron output (forward propagation with activation).

**Parameters:**

- `$values` (array) - Input values for the neuron

**Returns:** `float` - Activated neuron output

**Exceptions:**

- `ValidationException` - On input/weight size mismatch
- `ComputationException` - On numerical errors or invalid values

**Example:**

```php
$input = [1.0, 0.5, -0.3];
$output = $cell->Calculate($input);
echo "Output: {$output}"; // Output: 0.73105
```

```php
public function CalculateRaw(array $values): float
```

Calculates weighted sum without applying activation function.

**Parameters:**

- `$values` (array) - Input values

**Returns:** `float` - Raw output (before activation)

**Example:**

```php
$rawOutput = $cell->CalculateRaw($input);
echo "Raw output: {$rawOutput}"; // Raw output: 1.1
```

```php
public function Born(int $percent): Cell
```

Creates new neuron based on current with weight mutation.

**Parameters:**

- `$percent` (int) - Mutation percentage (0-100)

**Returns:** `Cell` - New mutated neuron

**Example:**

```php
$mutatedCell = $cell->Born(10); // 10% mutation
```

#### Access Methods

```php
public function GetName(): string
```

Returns neuron name.

```php
public function GetDna(): array
```

Returns neuron weights array.

```php
public function GetSize(): int
```

Returns number of weights (input size).

```php
public function GetValue(int $index): float
```

Returns specific weight by index.

```php
public function GetActivationFunction(): ActivationFunction
```

Returns neuron activation function.

```php
public function SetActivationFunction(ActivationFunction $activationFunction): void
```

Sets new activation function.

#### Serialization

```php
public function Json(): string
```

Serializes neuron to JSON format.

**Returns:** `string` - JSON representation of neuron

**Exceptions:**

- `SerializationException` - On JSON encoding errors

```php
public static function Load(string $json): Cell
```

Loads neuron from JSON.

**Parameters:**

- `$json` (string) - JSON string

**Returns:** `Cell` - Restored neuron

**Exceptions:**

- `SerializationException` - On JSON parsing errors

---

### Layer - Layer

Collection of neurons working in parallel.

#### Constructors

```php
public function __construct(string $name, array $cells)
```

**Parameters:**

- `$name` (string) - Layer name
- `$cells` (array) - Array of Cell objects

**Exceptions:**

- `ValidationException` - On invalid name or incorrect cell types
- `LayerException` - On empty cell array

```php
public static function Create(int $size): Layer
```

**Parameters:**

- `$size` (int) - Number of neurons in layer

**Returns:** `Layer` - New layer

**Exceptions:**

- `LayerException` - When size <= 0

#### Main Methods

```php
public function Calculate(array $values): array
```

Processes input data through all layer neurons.

**Parameters:**

- `$values` (array) - Input data

**Returns:** `array` - Array of outputs from all neurons

**Exceptions:**

- `ValidationException` - On empty input data
- `LayerException` - On neuron calculation errors

```php
public function Born(int $percent): Layer
```

Creates new layer with mutated neurons.

**Parameters:**

- `$percent` (int) - Mutation percentage

**Returns:** `Layer` - New mutated layer

#### Access Methods

```php
public function GetName(): string
```

Returns layer name.

```php
public function GetCell(int $index): Cell
```

Returns neuron by index.

**Exceptions:**

- `ValidationException` - On invalid index

```php
public function GetSize(): int
```

Returns number of neurons in layer.

#### Serialization

```php
public function Json(): string
public static function Load(string $json): Layer
```

Similar to Cell methods with array handling.

---

### Network - Neural Network

Complete neural network of sequentially connected layers.

#### Constructors

```php
public function __construct(string $name, array $layers)
```

**Parameters:**

- `$name` (string) - Network name
- `$layers` (array) - Array of Layer objects

**Exceptions:**

- `ValidationException` - On invalid name or layer types
- `NetworkException` - On empty layer array or incompatible sizes

```php
public static function Create(string $name, int $nrLayers, int $layerSize): Network
```

**Parameters:**

- `$name` (string) - Network name
- `$nrLayers` (int) - Number of layers
- `$layerSize` (int) - Size of each layer

**Returns:** `Network` - New network

**Exceptions:**

- `ValidationException` - On invalid name
- `NetworkException` - On non-positive parameter values

#### Main Methods

```php
public function Calculate(array $values): array
```

Performs forward propagation through entire network.

**Parameters:**

- `$values` (array) - Input data

**Returns:** `array` - Final network outputs

**Features:**

- Automatically adjusts input data size to first layer size
- If input data is smaller - pads with zeros
- If larger - truncates to required size

**Exceptions:**

- `ValidationException` - On empty input data
- `NetworkException` - On layer calculation errors

```php
public function Born(int $percent): Network
```

Creates new network with mutated layers.

**Parameters:**

- `$percent` (int) - Mutation percentage

**Returns:** `Network` - New mutated network

#### Access Methods

```php
public function GetName(): string
```

Returns network name.

```php
public function GetNrLayers(): int
```

Returns number of layers.

```php
public function GetLayerSize(): int
```

Returns layer size (all layers have same size).

```php
public function GetLayer(int $index): Layer
```

Returns layer by index.

**Exceptions:**

- `ValidationException` - On invalid index

#### Serialization

```php
public function Json(): string
public static function Load(string $json): Network
```

Complete serialization/deserialization of network structure.

---

### Trainer - Trainer

Implements genetic algorithm for neural network training.

#### Constructor

```php
public function __construct(Network $network, int $pull)
```

**Parameters:**

- `$network` (Network) - Base network for evolution
- `$pull` (int) - Population size (1-1000)

**Exceptions:**

- `ValidationException` - On incorrect network type
- `TrainingException` - On invalid population size

#### Main Methods

```php
public function Train(string $input, string $expected): void
```

Performs one training cycle with given data.

**Parameters:**

- `$input` (string) - Training input data
- `$expected` (string) - Expected result

**Algorithm:**

1. Tests all networks in population
2. Selects best by Manhattan distance
3. Creates new population based on best network

**Exceptions:**

- `TrainingException` - On empty data or calculation errors

```php
public function getBestNetwork(): Network
```

Returns best network from population.

```php
public function getNetworks(): array
```

Returns entire current population.

```php
public function getNetworkByIndex(int $index): Network
```

Returns network by index from population.

**Exceptions:**

- `ValidationException` - On invalid index

---

### Predictor - Predictor

Interface for getting predictions from trained network.

#### Constructor

```php
public function __construct(Network $network)
```

**Parameters:**

- `$network` (Network) - Trained network

**Exceptions:**

- `ValidationException` - On incorrect network type

#### Main Methods

```php
public function Predict(string $input): string
```

Gets prediction from network.

**Parameters:**

- `$input` (string) - Input data

**Returns:** `string` - Network prediction

**Process:**

1. Converts string to number array
2. Runs through network
3. Converts result back to string

**Exceptions:**

- `ValidationException` - On empty input data
- `ComputationException` - On calculation errors or incorrect results

---

## Activation Functions

### ActivationFunction Interface

```php
interface ActivationFunction
{
    public function activate(float $input): float;
    public function derivative(float $input): float;
    public function getName(): string;
}
```

### Available Functions

#### ReLU (Rectified Linear Unit)

```php
use mc\nina\activation\ReLU;

$relu = new ReLU();
$output = $relu->activate(-0.5); // 0.0
$output = $relu->activate(0.5);  // 0.5
```

**Characteristics:**

- Range: [0, ∞)
- Derivative: 1 if x > 0, else 0
- Application: Hidden layers, fast training

#### Sigmoid

```php
use mc\nina\activation\Sigmoid;

$sigmoid = new Sigmoid();
$output = $sigmoid->activate(0.0); // 0.5
$output = $sigmoid->activate(1.0); // 0.73105
```

**Characteristics:**

- Range: (0, 1)
- Derivative: σ(x)(1-σ(x))
- Application: Binary classification, output layers

#### Tanh (Hyperbolic Tangent)

```php
use mc\nina\activation\Tanh;

$tanh = new Tanh();
$output = $tanh->activate(0.0);  // 0.0
$output = $tanh->activate(1.0);  // 0.76159
```

**Characteristics:**

- Range: (-1, 1)
- Derivative: 1-tanh²(x)
- Application: Hidden layers, centered output

#### Softmax

```php
use mc\nina\activation\Softmax;

$softmax = new Softmax();
$output = $softmax->activateVector([2.0, 1.0]); // approximately [0.731059, 0.268941]
```

**Characteristics:**

- Range: (0, 1)
- Application: Multi-class classification
- Feature: Normalization across the Softmax group within a layer

---

## Exception System

### Base Class NinaException

```php
abstract class NinaException extends Exception
{
    public function getContext(): array;
    public function getSeverity(): string;
    public function getDetailedMessage(): string;
    public function toArray(): array;
}
```

### Exception Types

#### ValidationException (6001-6099)

```php
ValidationException::invalidValue(string $parameter, $value, string $expectedType, string $reason)
ValidationException::outOfRange(string $parameter, $value, $min, $max)
ValidationException::missingParameter(string $parameter, string $context)
ValidationException::invalidArraySize(string $parameter, int $actual, int $expected)
```

#### NetworkException (1001-1099)

```php
NetworkException::invalidArchitecture(string $reason, array $context)
NetworkException::configurationError(string $parameter, $value, string $reason)
NetworkException::incompatibleOperation(string $operation, string $reason)
```

#### LayerException (2001-2099)

```php
LayerException::invalidSize(int $size, string $reason)
LayerException::dimensionMismatch(int $expected, int $actual, string $context)
LayerException::invalidConnection(string $fromLayer, string $toLayer, string $reason)
LayerException::operationError(string $operation, string $reason)
```

#### TrainingException (3001-3099)

```php
TrainingException::invalidTrainingData(string $reason, array $context)
TrainingException::convergenceError(int $epoch, float $error, string $reason)
TrainingException::invalidParameters(string $parameter, $value, string $reason)
TrainingException::dataSizeMismatch(int $inputSize, int $expectedSize, string $dataType)
TrainingException::trainingTimeout(int $maxEpochs, float $timeElapsed)
```

#### SerializationException (4001-4099)

```php
SerializationException::fileError(string $operation, string $filename, string $reason)
SerializationException::invalidFormat(string $expectedFormat, string $actualFormat, string $context)
SerializationException::versionMismatch(string $modelVersion, string $libraryVersion)
SerializationException::corruptedData(string $dataType, string $reason)
SerializationException::jsonError(string $operation, int $jsonError)
```

#### ComputationException (5001-5099)

```php
ComputationException::domainError(string $operation, $value, string $reason)
ComputationException::divisionByZero(string $context)
ComputationException::matrixError(string $operation, array $dimensions, string $reason)
ComputationException::numericalOverflow(string $operation, $value, string $type)
ComputationException::invalidNumericalValue($value, string $context)
```

---

## Utilities

### lib.php Functions

```php
// Array creation
function array_create(int $size, float $value = 0.0): array

// Data conversion
function string2array(string $input): array
function array2string(array $input): string

// Genetic operations
function mutate(float $value, int $percent): float
function uuid(): string

// Mathematical functions
function manhattan_distance(array $a, array $b): float
```

---

## Usage Examples

### Basic Creation and Training

```php
<?php
use mc\nina\{Network, Trainer, Predictor};
use mc\nina\activation\ReLU;

// Create network
$network = Network::Create("MyNetwork", 3, 5);

// Create trainer
$trainer = new Trainer($network, 50);

// Training
$trainer->Train("input_data", "expected_output");

// Get best network
$bestNetwork = $trainer->getBestNetwork();

// Create predictor
$predictor = new Predictor($bestNetwork);

// Prediction
$result = $predictor->Predict("test_input");
echo "Prediction: {$result}";
```

### Custom Architecture

```php
<?php
use mc\nina\{Cell, Layer, Network};
use mc\nina\activation\{ReLU, Sigmoid};

// Create custom neurons
$cells = [
    new Cell("c1", [0.5, -0.3, 0.8], new ReLU()),
    new Cell("c2", [0.1, 0.7, -0.2], new Sigmoid())
];

// Create layer
$layer = new Layer("CustomLayer", $cells);

// Create network
$network = new Network("CustomNetwork", [$layer]);
```

### Error Handling

```php
<?php
use mc\nina\exception\{ValidationException, NetworkException, NinaException};

try {
    $network = Network::Create("", -1, 0); // Invalid parameters
} catch (ValidationException $e) {
    echo "Validation error: " . $e->getMessage();
    echo "Error code: " . $e->getCode();
    print_r($e->getContext());
} catch (NetworkException $e) {
    echo "Network error: " . $e->getDetailedMessage();
} catch (NinaException $e) {
    echo "General library error: " . $e->getMessage();
    
    // Debug logging
    error_log(json_encode($e->toArray()));
}
```

### Model Serialization

```php
<?php
// Save model
$networkJson = $network->Json();
file_put_contents('model.json', $networkJson);

// Load model
try {
    $savedJson = file_get_contents('model.json');
    $loadedNetwork = Network::Load($savedJson);
} catch (SerializationException $e) {
    echo "Failed to load model: " . $e->getMessage();
}
```

### Advanced Training

```php
<?php
function trainXORNetwork(): Network {
    $network = Network::Create("XOR", 3, 4);
    $trainer = new Trainer($network, 100);
    
    $trainingData = [
        ['00', '0'], ['01', '1'], 
        ['10', '1'], ['11', '0']
    ];
    
    // Multiple training epochs
    for ($epoch = 0; $epoch < 1000; $epoch++) {
        foreach ($trainingData as [$input, $expected]) {
            try {
                $trainer->Train($input, $expected);
            } catch (TrainingException $e) {
                echo "Training failed at epoch {$epoch}: " . $e->getMessage();
                break 2;
            }
        }
    }
    
    return $trainer->getBestNetwork();
}

$xorNetwork = trainXORNetwork();
```

---

## 📊 Return Codes and Status

### HTTP-like Error Codes

- **1xxx**: Network errors (NetworkException)
- **2xxx**: Layer errors (LayerException)  
- **3xxx**: Training errors (TrainingException)
- **4xxx**: Serialization errors (SerializationException)
- **5xxx**: Computation errors (ComputationException)
- **6xxx**: Validation errors (ValidationException)

### Severity Levels

- **error**: Critical errors requiring intervention
- **warning**: Warnings, work can continue
- **critical**: Catastrophic errors requiring shutdown

---

## 🔗 Additional Resources

- [Architecture Documentation](architecture.md)
- [Exception Guide](exceptions.md)
- [Examples and Tutorials](../examples/)
- [Tests](../tests/)

---

*Documentation is current for NiNa v0.2.0+*
