# NiNa - Neural Network Library for PHP

> **NiNa 2.0.0**: `Cell::fromSignedWeights()` supports weights
> from −128 to 127 stored as bytes. Bias and activations are bytes. MSE ranges from 0 to 65025.
> Inputs are bytes. Dot products and signed gradients use 64-bit PHP integers.
> See the [API](docs/api.md) and [правила арифметики](docs/byte-arithmetic.md).
> [Сравнение четырёх версий](benchmarks/char-signed.md): accuracy, convergence, time, memory and model size.

![PHP Version](https://img.shields.io/badge/PHP-8.3%2B-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**NiNa** is a lightweight, object-oriented neural network library written in pure PHP. It provides full support for both gradient-based **Backpropagation** (with SGD, Adam, and RMSprop optimizers) and evolutionary **Genetic Algorithm** training.

---

## Features

- **Dual Training Paradigms**: Backpropagation (gradient descent) and Genetic Algorithm (evolutionary optimization).
- **Modern Optimizers**: SGD (with momentum and Nesterov), Adam, and RMSprop.
- **Activation Functions**: Sigmoid, Tanh, ReLU, and grouped Softmax with integer slope approximations.
- **Loss Functions**: Mean Squared Error (MSE) and Cross-Entropy.
- **Learning Rate Scheduling**: Constant, Step Decay, Exponential, and Plateau schedules.
- **Numerical Stability**: Gradient clipping (by value and by Euclidean norm) and L1/L2 weight decay regularization.
- **Weight Initializers**: Xavier/Glorot (Sigmoid/Tanh), He/Kaiming (ReLU), and bounded Uniform.
- **Heterogeneous Architectures**: Arbitrary layer dimensions and inter-layer connectivity.
- **Structured Exceptions**: Typed exception system with dedicated numeric error codes and contextual data.
- **Model Persistence**: versioned JSON and NINA 2.1/2.2 (one byte per parameter). Retrain older models from scratch.

---

## Installation

### Recommended: Autoloader

Include the built-in autoloader in your project:

```php
<?php
require_once __DIR__ . '/src/autoload.php';

use mc\nina\Network;
use mc\nina\BackpropagationTrainer;
use mc\nina\loss\MeanSquaredError;
use mc\nina\initializer\RandomUniformInitializer;

$network = Network::Create('demo', 1, 4);
$network->initializeWeights(new RandomUniformInitializer());
$trainer = new BackpropagationTrainer($network, new MeanSquaredError(), 0.5);
$input = [1, 0, 0, 0];
$target = [20, 40, 60, 80];
$before = $trainer->trainSingle($input, $target);
$after = $trainer->getLossFunction()->calculate($network->Calculate($input), $target);
echo "MSE: $before -> $after\n";
```

The default uniform range is 1…3. The first step reduces MSE for every
initialization in this range. `Network::Create()` also works without the
initializer: hidden ReLU layers start as identities and the output starts
at zero. ReLU uses slope 1 at zero. For larger inputs choose `shift` and
weights to keep sums in range. ReLU blocks gradients outside 0…255.
Choose the weight range and `shift` for the input magnitude and layer width.

---

## Quick Start

### 1. Creating a network

Run the following snippets in order after loading `src/autoload.php`.

```php
$cell = new Cell('output', [2, 3], new ReLU(), 1);
$network = new Network('demo', [new Layer('last', [$cell])]);
```

### 2. Training with Backpropagation

```php
$trainer = new BackpropagationTrainer($network, new MeanSquaredError(), 0.25);
echo $trainer->trainSingle([1, 0], [5]), PHP_EOL; // 4 (loss before update)
echo $network->Calculate([1, 0])[0], PHP_EOL;      // 5
```

### 3. Training with Genetic Algorithm

```php
use mc\nina\Trainer;

// Population of 50 candidate networks
$trainer = new Trainer($network, pull: 50, mutationRate: 10);
$trainer->Train([1, 0], [5]);

$bestNetwork = $trainer->getBestNetwork();
```

### 4. Making Predictions

```php
use mc\nina\Predictor;

// Raw vector computation
$output = $network->Calculate([1, 0]);

// String/character prediction interface
$predictor = new Predictor($network);
$result = $predictor->Predict("\x01\x00"); // one byte: "\x05"
```

---

## Documentation

Comprehensive guides, specifications, and tutorials are located in the [`docs/`](docs/) directory:

| Guide | Description |
|---|---|
| **[Documentation Index](docs/README.md)** | Overview of all documentation resources |
| **[Backpropagation & Optimization](docs/backpropagation.md)** | Gradient descent, optimizers (Adam, SGD, RMSprop), schedules, and clipping |
| **[Genetic Algorithm](docs/genetic_algorithm.md)** | Evolutionary training, population mechanics, and mutations |
| **[API Reference](docs/api.md)** | Byte model contracts, training, text encoding and persistence |
| **[Architecture Guide](docs/architecture.md)** | System design, design patterns, and layer connectivity |
| **[Exception System](docs/exceptions.md)** | Error handling hierarchy and numeric error code reference |
| **[Byte model examples](docs/use_cases.md)** | Dense and sparse prediction, classification and training |
| **[Quick Start Guide](QUICKSTART.md)** | Detailed walkthrough tutorial for new users |
| **[Russian Documentation](docs/ru/)** | Русскоязычная версия документации |

---

## Testing

Run focused checks from the repository root with PHP 8.3+:

```bash
php tests/test_cell.php
php tests/test_layer.php
php tests/test_byte_arithmetic.php
php tests/test_documentation.php
php tests/test_activation_derivatives.php
php tests/test_loss_functions.php
php tests/test_cell_backpropagation.php
php tests/test_backpropagation_trainer.php
php tests/test_optimizers.php
php tests/test_parameter_gradients.php
php tests/test_sparse_training.php
```

Run `php tests/test_learning_progress.php` to verify the installation snippet,
loss curves and learning rate schedules. `php tests/sample.php` trains and
reloads a small JSON model in memory. The chess tests require `ext-gd`.

---

## Project Structure

**Example:** [Image compression with a block autoencoder](examples/image_compression/README.md) — generate grayscale images, train a model and compare reconstruction quality and file sizes.

```txt
nina/
├── docs/                   # Full documentation suite
├── examples/               # Working demonstrations and sample models
├── src/                    # Library source code
│   ├── autoload.php        # Class autoloader and convenience aliases
│   └── mc/
│       ├── lib.php         # Numerical, UUID, and vector utility functions
│       └── nina/
│           ├── cell.php    # Neuron implementation with forward caching
│           ├── layer.php   # Layer container
│           ├── network.php # Neural network pipeline
│           ├── trainer.php # Genetic algorithm trainer
│           ├── predictor.php # Prediction interface
│           ├── BackpropagationTrainer.php # Gradient descent training engine
│           ├── activation/ # Sigmoid, Tanh, ReLU, Softmax
│           ├── exception/  # Typed exceptions
│           ├── initializer/# Xavier, He, RandomUniform initializers
│           ├── loss/       # MSE and Cross-Entropy loss functions
│           ├── optimizer/  # SGD, Adam, RMSprop optimizers
│           ├── schedule/   # Learning rate decay schedules
│           ├── serialization/ # Binary models and file I/O
│           ├── text/       # Byte n-grams and feature hashing
│           └── vector/     # Sparse input vectors
└── tests/                  # Automated unit and integration test suites
```

---

## Last Changes

### 2.0.0

Byte parameters, signed weights and strict input widths.
The [NINA 2.1 and 2.2 model formats](docs/api.md#model-serialization) are frozen until further notice.
See the [migration notes](CHANGELOG.md) before upgrading from 1.x.

### 1.5.0

[Train with sparse inputs](docs/api.md#sparse-training) using plain SGD. The first layer updates
only coordinates present in each batch. Later layers and stored parameters remain dense.
Compare both paths in the [language classifier](examples/code_language_detection/README.md)
or inspect the [time and memory measurements](benchmarks/sparse-training.md).

### 1.4.1

Encode raw bytes as sparse features with [byte n-grams and feature hashing](docs/api.md#text-encoding). See the [encoding and prediction benchmarks](benchmarks/text-encoding.md).

Try the [code language detection example](examples/code_language_detection/README.md) with its bundled offline dataset. When upgrading from 1.2.0, check the [PHP 8.3 requirement and Softmax compatibility notes](CHANGELOG.md).

### 1.4.0

NiNa now requires PHP 8.3+. For inputs with many zero values, see the [sparse prediction example](docs/api.md#sparse-prediction) and [benchmark results](benchmarks/sparse-input.md). See the [changes and compatibility notes (Russian)](CHANGELOG.md).

### 1.3.0

See [multiclass training with grouped Softmax and trainable bias](docs/api.md#multiclass-training-and-bias) and [historical benchmark results](benchmarks/softmax-bias.md).

---

## Contributing

Contributions are welcome. Please ensure that all existing unit tests pass before submitting pull requests.

---

## License

This project is open-source software licensed under the [MIT License](LICENSE).
