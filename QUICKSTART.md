# 🚀 Quick Start Guide - NiNa Neural Network Library

Welcome to NiNa! This guide will help you get started with the library in just a few minutes.

## 📋 Prerequisites

- PHP 8.0 or higher
- Basic understanding of neural networks
- Text editor or IDE

## Model files

From the repository root, export the bundled model to a new file and convert it back:

```sh
php tools/convert_model.php --input=tests/fixtures/serialization/mixed.nina --output=mixed-export.json --to=json
php tools/convert_model.php --input=mixed-export.json --output=mixed-copy.nina --to=nina
```

The warning about negative zero is expected. JSON decoding can lose its sign. For bitwise fidelity use the original NINA model. Remove only the two newly created files after this exercise. Use `--help` for options. An existing destination requires `--force`. Model files do not include optimizer state.

## 🔧 Installation

1. **Clone or download the library:**

   ```bash
   git clone https://github.com/mcroitor/nina.git nina
   cd nina
   ```

2. **Run the [XOR example](examples/quickstart_example.php)** from the repository root:

   ```sh
   php examples/quickstart_example.php
   ```

   This trains a 2 → 4 → 1 network with Tanh, Sigmoid and trainable biases. The example uses seed 97, Adam and mean squared error. It checks the predictions after JSON serialization and writes `examples/demo_model.json`, replacing the bundled copy.

## 🎯 Your First Neural Network

Save this script at the repository root after running the example:

```php
<?php
require_once __DIR__ . '/src/autoload.php';

$network = Network::Load(file_get_contents(__DIR__ . '/examples/demo_model.json'));
foreach ([[0, 0], [0, 1], [1, 0], [1, 1]] as $input) {
    $score = $network->Calculate($input)[0];
    printf("%d XOR %d = %d\\n", $input[0], $input[1], (int)($score >= 0.5));
}
```

The four results should be `0, 1, 1, 0`. The first layer contains four cells with two input weights each. The second layer contains a single cell with four weights. Each bias is a separate parameter.

## 🎓 Train Your Network

For a minimal training step using that network:

```php
$trainer = new BackpropagationTrainer($network, new MeanSquaredError(), 0.01, new Adam());
$loss = $trainer->trainSingle([0, 1], [1]);
$score = $network->Calculate([0, 1])[0];
```

For a multiclass example see [Softmax with CrossEntropy](docs/api.md#multiclass-training-and-bias). For genetic training see [Tic-Tac-Toe](examples/simple/README.md).

## 🎛️ Activation Functions

NiNa supports multiple activation functions:

```php
use mc\nina\activation\Sigmoid;
use mc\nina\activation\ReLU;
use mc\nina\activation\Tanh;
use mc\nina\activation\Softmax;

// Create cells with different activation functions
$sigmoid_cell = new Cell("sigmoid", [0.5, 0.3], new Sigmoid());
$relu_cell = new Cell("relu", [0.4, 0.6], new ReLU());
$tanh_cell = new Cell("tanh", [0.2, 0.8], new Tanh());

// Change activation function on existing cell
$cell = Cell::Create("test", 3);
$cell->SetActivationFunction(new Sigmoid());
```

## 💾 Save and Load Models

```php
// Save your trained network
$json = $network->Json();
file_put_contents("my_model.json", $json);

// Load the network later
$loaded_json = file_get_contents("my_model.json");
$loaded_network = Network::Load($loaded_json);

// Use the loaded network
$result = $loaded_network->Calculate([1, 0]);
```

## 🛡️ Error Handling

NiNa has a robust exception system:

```php
use mc\nina\exception\ValidationException;
use mc\nina\exception\TrainingException;
use mc\nina\exception\ComputationException;

try {
    // Your neural network code
    $result = $network->Calculate([0, 1]);
    
} catch (ValidationException $e) {
    echo "Validation Error: " . $e->getMessage() . "\n";
    echo "Context: " . json_encode($e->getContext()) . "\n";
    
} catch (TrainingException $e) {
    echo "Training Error: " . $e->getMessage() . "\n";
    
} catch (ComputationException $e) {
    echo "Computation Error: " . $e->getMessage() . "\n";
    
} catch (Exception $e) {
    echo "General Error: " . $e->getMessage() . "\n";
}
```

## 📁 Project Structure

```
your_project/
├── nina/                    # NiNa library
│   ├── src/
│   │   └── mc/
│   │       ├── lib.php
│   │       └── nina/
│   │           ├── activation/
│   │           ├── exception/
│   │           ├── cell.php
│   │           ├── layer.php
│   │           ├── network.php
│   │           ├── trainer.php
│   │           └── predictor.php
│   └── examples/
├── my_neural_network.php    # Your main script
└── models/                  # Saved models
    └── my_model.json
```

## 🎯 Next Steps

1. **Explore Examples**: Check the `examples/` directory for more complex scenarios
2. **Read the Documentation**: See `README.md` and `API.md` for detailed information  
3. **Experiment**: Try different activation functions and network architectures
4. **Join the Community**: Contribute to the project or report issues

## 🔗 Useful Links

- [Full API Documentation](API.md)
- [Architecture Guide](ARCHITECTURE.md)
- [Exception Handling Guide](EXCEPTIONS.md)
- [Examples Directory](examples/)
- [Russian Documentation](README_RU.md)

## 🆘 Common Issues

**Problem**: "Class not found" errors  
**Solution**: Make sure all required files are included in the correct order

**Problem**: Training doesn't improve  
**Solution**: Try larger population size, more training epochs, or different network architecture

**Problem**: Memory issues with large networks  
**Solution**: Reduce population size or network complexity

**Problem**: Validation errors  
**Solution**: Check input data types and ranges - all inputs should be numeric

---

**Happy Neural Networking! 🧠✨**

For more help, check the full documentation or create an issue on GitHub.
