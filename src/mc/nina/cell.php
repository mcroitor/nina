<?php

namespace mc\nina;

use mc\nina\vector\SparseVector;

use mc\nina\activation\ActivationFunction;
use mc\nina\activation\ReLU;
use mc\nina\activation\Softmax;
use mc\nina\exception\ValidationException;
use mc\nina\exception\ComputationException;
use mc\nina\exception\SerializationException;
use mc\nina\exception\NetworkException;
use mc\nina\exception\LayerException;
use function mc\byte;
use function mc\adjust_weight;
use function mc\saturate;

/**
 * Neural cell (neuron) implementation with weights, activation function and forward propagation.
 * 
 * The Cell class represents a single neuron in a neural network with configurable weights (DNA)
 * and an activation function. It performs forward propagation calculations and supports
 * genetic algorithm operations like mutation.
 * 
 * @package mc\nina
 * @author Mihail Croitor
 * @version 0.3.0
 * @since 0.1.0
 */
class Cell
{
    /**
     * Unique name identifier for this cell
     * @var string
     */
    private string $name;

    /**
     * Neural weights (DNA) - values between 0 and 255 representing synaptic strengths
     * @var array<int>
     */
    private array $dna;

    /**
     * Activation function for this cell
     * @var ActivationFunction
     */
    private ActivationFunction $activationFunction;
    private int $bias;

    /**
     * Cached weighted sum from last forward pass (needed for backpropagation)
     * @var int
     */
    private ?int $lastWeightedSum = null;

    /**
     * Cached activation output from last forward pass (needed for backpropagation)
     * @var int
     */
    private ?int $lastActivation = null;

    /**
     * Cached input values from last forward pass (needed for weight gradients)
     * @var array<int>|null
     */
    private ?array $lastInputs = null;
    private int $cacheRevision = 0;

    /** @internal Detect cache replacement, even for identical predictions. */
    public function cacheRevision(): int
    {
        return $this->cacheRevision;
    }

    /**
     * Constructs a new neural cell with specified weights and activation function.
     * 
     * Creates a neural cell with the given name, weight array (DNA), and activation function.
     * The weights determine the strength of connections from input signals to this neuron.
     * 
     * @param string $name Unique identifier for this cell (must be non-empty)
     * @param array<int> $dna Non-empty array of integer weights
     * @param ActivationFunction|null $activationFunction Activation function (defaults to ReLU if null)
     * @param int $bias Trainable bias, initially zero by default
     * 
     * @throws ValidationException When name is empty or DNA array is invalid
     * 
     * @example
     * ```php
     * use mc\nina\Cell;
     * use mc\nina\activation\Sigmoid;
     * 
     * $cell = new Cell("neuron1", [5, 252, 8], new Sigmoid());
     * ```
     */
    public function __construct(string $name, array $dna, ?ActivationFunction $activationFunction = null, int $bias = 0, public readonly int $shift = 0)
    {
        if ($shift < 0 || $shift > 30) {
            throw ValidationException::outOfRange('shift', $shift, 0, 30);
        }
        // Validate name
        if (empty(trim($name))) {
            throw ValidationException::invalidValue('name', $name, 'non-empty string');
        }

        // Validate DNA array
        if (empty($dna)) {
            throw ValidationException::invalidValue('dna', 'empty array', 'non-empty array');
        }

        $this->name = trim($name);
        $this->bias = saturate($bias);
        $this->dna = self::validateInputs($dna, 'dna');
        $this->activationFunction = $activationFunction ?? new ReLU();
    }

    /**
     * Factory method to create a cell with uniform weight initialization.
     * 
     * Creates a new neural cell with all weights initialized to the same value.
     * This is useful for creating cells with predictable initial states or
     * for testing purposes.
     * 
     * @param string $name Unique identifier for the cell (must be non-empty)
     * @param int $size Number of weights/inputs for this cell (must be positive)
     * @param int $value Initial weight, clamped to [0, 255]
     * @param ActivationFunction|null $activationFunction Activation function (defaults to ReLU if null)
     * @param int $bias Initial trainable bias
     * 
     * @return Cell New cell instance with uniform weights
     * 
     * @throws ValidationException When name is empty or size is not positive
     * 
     * @example
     * ```php
     * // Create cell with 5 weights all set to 1
     * $cell = Cell::Create("input_neuron", 5, 1);
     * 
     * // Create cell with ReLU activation
     * $cell = Cell::Create("hidden_neuron", 3, 1, new ReLU());
     * ```
     */
    public static function Create(string $name, int $size, int $value = 0, ?ActivationFunction $activationFunction = null, int $bias = 0): Cell
    {
        // Validate parameters
        if (empty(trim($name))) {
            throw ValidationException::invalidValue('name', $name, 'non-empty string');
        }

        if ($size <= 0) {
            throw ValidationException::outOfRange('size', $size, 1);
        }

        $dna = array_fill(0, $size, $value);
        return new Cell($name, $dna, $activationFunction, $bias);
    }

    public function getBias(): int
    {
        return $this->bias;
    }

    public function setBias(int $bias): void
    {
        $this->bias = saturate($bias);
        $this->invalidateForward();
    }

    /**
     * Gets the unique name identifier of this cell.
     * 
     * @return string The cell's name/identifier
     */
    public function GetName(): string
    {
        return $this->name;
    }

    /**
     * Gets the complete DNA (weights) array of this cell.
     * 
     * Returns a copy of the internal weights array representing the synaptic
     * strengths of this neuron. These weights are used in forward propagation
     * calculations.
     * 
     * @return array<int> Array of weights/DNA values
     */
    public function GetDna(): array
    {
        return $this->dna;
    }

    /**
     * Gets the number of weights (input connections) in this cell.
     * 
     * Returns the size of the DNA array, which represents how many
     * input connections this neuron can accept.
     * 
     * @return int Number of weights/inputs
     */
    public function GetSize(): int
    {
        return \count($this->dna);
    }

    /**
     * Gets a specific weight value by index.
     * 
     * Retrieves the weight at the specified index from the DNA array.
     * Used for accessing individual synaptic strengths.
     * 
     * @param int $index Index of the weight to retrieve (0-based)
     * 
     * @return int The weight value at the specified index
     * 
     * @throws ValidationException When index is out of bounds
     */
    public function GetValue(int $index): int
    {
        if ($index < 0 || $index >= \count($this->dna) || !isset($this->dna[$index])) {
            throw ValidationException::outOfRange('index', $index, 0, \count($this->dna) - 1);
        }
        return $this->dna[$index];
    }

    /**
     * Gets the current activation function of this cell.
     * 
     * Returns the activation function instance currently used by this cell
     * for output computation. This can be any implementation of ActivationFunction
     * interface (ReLU, Sigmoid, Tanh, Softmax, etc.).
     * 
     * @return ActivationFunction The current activation function instance
     */
    public function GetActivationFunction(): ActivationFunction
    {
        return $this->activationFunction;
    }

    /**
     * Sets a new activation function for this cell.
     * 
     * Changes the activation function used by this cell. This affects
     * all future calculations performed by the Calculate() method.
     * Allows dynamic switching between different activation functions.
     * 
     * @param ActivationFunction $activationFunction The new activation function to use
     * 
     * @return void
     * 
     * @example
     * ```php
     * $cell = new Cell("neuron1", [5, 252]);
     * $cell->SetActivationFunction(new Sigmoid()); // Switch to Sigmoid
     * ```
     */
    public function SetActivationFunction(ActivationFunction $activationFunction): void
    {
        $this->activationFunction = $activationFunction;
        $this->invalidateForward();
    }

    /**
     * Creates a mutated offspring cell based on current cell (genetic algorithm operation).
     * 
     * Generates a new cell with randomly mutated weights while preserving the activation function.
     * Each selected weight and bias attempts a ±1 step with saturation.
     * The new cell gets a unique UUID name to distinguish it from the parent.
     * 
     * This method is essential for genetic algorithm training where the population
     * evolves through mutation and selection.
     * 
     * @param int $percent Mutation percentage (0-100) determining how much weights can change
     * 
     * @return Cell New cell with mutated weights and same activation function
     * 
     * 
     * @example
     * ```php
     * $parent = new Cell("parent", [5, 252, 8]);
     * $child = $parent->Born(10); // 10% mutation rate
     * // Child will have similar but slightly different weights
     * ```
     */
    public function Born(int $percent): Cell
    {
        $name = \mc\uuid();
        $dna = [];
        foreach ($this->dna as $value) {
            $dna[] = \mc\mutate($value, $percent);
        }
        $bias = \mc\mutate($this->bias, $percent);
        return new Cell($name, $dna, $this->activationFunction, $bias, $this->shift);
    }

    /**
     * Performs forward propagation through this neural cell.
     * 
     * Calculates the weighted sum of inputs and applies the activation function.
     * This is the core computation of a neural cell: sum(input[i] * weight[i]) -> activation_function.
     * Input array size must match the number of weights (DNA size).
     * 
     * @param array<int> $values Input values to process (must be non-empty)
     * 
     * @return int Activated output value after applying activation function
     * 
     * @throws ValidationException When input array is empty or size doesn't match DNA size
     * @throws ComputationException When input contains non-finite values or computation fails
     * 
     * @example
     * ```php
     * $cell = new Cell("neuron1", [5, 252, 8]);
     * $input = [1, 5, 253];
     * $output = $cell->Calculate($input); // Returns activated result
     * ```
     */
    public function Calculate(array $values): int
    {
        return $this->activateSum($this->CalculateRaw($values));
    }

    private function activateSum(int $weightedSum): int
    {
        try {
            return saturate($this->activationFunction->activate($weightedSum));
        } catch (\Exception $e) {
            throw ComputationException::domainError(
                'activation function',
                $weightedSum,
                $e->getMessage()
            );
        }
    }

    /**
     * Calculates raw weighted sum without applying activation function.
     * 
     * Computes the dot product of input values and weights (DNA) without activation.
     * This is useful for debugging, analysis, or when you need the pre-activation value.
     * Formula: bias + round(sum(input[i] * weight[i]) / 2^shift)
     * 
     * @param array<int> $values Input values to multiply with weights (must match DNA size)
     * 
     * @return int Raw weighted sum before activation function
     * 
     * @throws ValidationException When input array is empty or size doesn't match DNA size
     * @throws ComputationException When input contains non-finite values
     * 
     * @example
     * ```php
     * $cell = new Cell("neuron1", [5, 252, 8]);
     * $input = [1, 5, 253];
     * $raw = $cell->CalculateRaw($input); // 3289
     * ```
     */
    public function CalculateRaw(array $values): int
    {
        $this->checkInputSize(count($values));
        return $this->dotProduct(self::validateInputs($values));
    }

    private function checkInputSize(int $inputSize): void
    {
        $dnaSize = \count($this->dna);
        if ($inputSize === 0) {
            throw ValidationException::invalidValue('input_values', 'empty array', 'non-empty array');
        }

        if ($inputSize !== $dnaSize) {
            throw ValidationException::invalidArraySize(
                'input_values',
                $inputSize,
                $dnaSize
            );
        }
    }

    private static function validateInputs(array $values, string $field = 'input_values'): array
    {
        if ($field !== 'dna' && !array_is_list($values)) {
            throw ValidationException::invalidValue($field, 'non-list', 'dense list');
        }
        $normalized = [];
        foreach ($values as $i => $value) {
            if ($field === 'dna') {
                if (!is_int($value)) {
                    throw ValidationException::invalidValue("dna[$i]", $value, 'int', 'got ' . gettype($value));
                }
                $normalized[$i] = saturate($value);
                continue;
            }
            if (!is_numeric($value)) {
                $shown = is_scalar($value) ? $value : get_debug_type($value);
                throw ValidationException::invalidValue("{$field}[{$i}]", $shown, 'numeric', 'got ' . gettype($value));
            }
            $normalized[$i] = $field === 'gradients' ? \mc\gradient(+$value) : byte($value);
        }
        return $normalized;
    }

    /** Sparse entries and dense lists share the same coordinate arithmetic. */
    private function dotProduct(array $numeric): int
    {
        if (!array_is_list($this->dna)) {
            throw NetworkException::incompatibleOperation('dot product', 'Expected a dense weight list');
        }
        $result = 0;
        foreach ($numeric as $i => $value) {
            $result += $value * $this->dna[$i];
        }
        return \mc\wide_int($this->bias + \mc\rounded_div(\mc\wide_int($result), 1 << $this->shift));
    }

    /**
     * @internal Evaluate a layer with one checked vector. A training pass
     * supplies its layer index so that failures retain the network context.
     * @param Cell[] $cells
     */
    public static function evaluateCells(array $cells, array $values, string $layerName, ?int $layerIndex = null): array
    {
        return self::evaluateLayer($cells, $values, $layerName, $layerIndex, null);
    }

    /** @internal Sparse inference never writes training state. */
    public static function evaluateSparseCells(array $cells, SparseVector $input, string $layerName): array
    {
        return self::evaluateLayer($cells, $input->inputEntries(), $layerName, null, $input->dimension());
    }

    /** @internal Keep logits and activations only; the trainer owns the input. */
    public static function forwardSparseForTraining(Layer $layer, SparseVector $input): array
    {
        if ($layer::class !== Layer::class) {
            throw NetworkException::incompatibleOperation('sparse training', 'Custom first Layer');
        }
        return self::evaluateLayer(
            iterator_to_array($layer->cellsInOrder(), false),
            $input->inputEntries(),
            $layer->GetName(),
            0,
            $input->dimension()
        );
    }
    private static function evaluateLayer(
        array $cells,
        array $values,
        string $layerName,
        ?int $layerIndex,
        ?int $sparseDimension
    ): array {
        $cache = $layerIndex !== null;
        $numeric = null;
        $size = $sparseDimension ?? count($values);
        $result = [];
        $group = $logits = [];
        try {
            foreach ($cells as $index => $cell) {
                if ($cell::class !== self::class) {
                    if ($sparseDimension !== null) {
                        throw NetworkException::incompatibleOperation('calculateSparse', 'Custom first-layer Cell');
                    }
                    if ($cell->GetActivationFunction()::class === Softmax::class) {
                        throw NetworkException::incompatibleOperation('Softmax', 'Custom Cell cannot supply group logits');
                    }
                    // Preserve overridden Calculate, CalculateRaw and ForwardPass.
                    $result[] = $cache ? $cell->ForwardPass($values) : $cell->Calculate($values);
                    continue;
                }
                $cell->checkInputSize($size);
                $softmax = $cell->activationFunction::class === Softmax::class;
                $numeric ??= $sparseDimension === null ? self::validateInputs($values) : $values;
                $sum = $cell->dotProduct($numeric);
                if ($softmax) {
                    $group[count($result)] = $cell;
                    $logits[] = $sum;
                    $result[] = null;
                    continue;
                }
                if (!$cache) {
                    $result[] = $cell->activateSum($sum);
                    continue;
                }
                ++$cell->cacheRevision;
                $cell->lastInputs = $sparseDimension === null ? $numeric : null;
                $cell->lastWeightedSum = $sum;
                $cell->lastActivation = $cell->activateSum($sum);
                $result[] = $cell->lastActivation;
            }
            if ($group) {
                $probabilities = reset($group)->activationFunction->activateVector($logits);
                $i = 0;
                foreach ($group as $position => $member) {
                    $result[$position] = $probabilities[$i];
                    if ($cache) {
                        ++$member->cacheRevision;
                        $member->lastInputs = $sparseDimension === null ? $numeric : null;
                        $member->lastWeightedSum = $logits[$i];
                        $member->lastActivation = $probabilities[$i];
                    }
                    ++$i;
                }
            }
        } catch (\Exception $e) {
            if ($cache) {
                throw NetworkException::incompatibleOperation(
                    'cell forward pass',
                    "Failed forward pass for cell {$index} in layer {$layerIndex}: " . $e->getMessage()
                );
            }
            throw LayerException::operationError(
                'calculate',
                "Failed to calculate cell {$index} in layer '{$layerName}': " . $e->getMessage()
            );
        }
        return $result;
    }

    /**
     * Prints cell information to console for debugging purposes.
     * 
     * Outputs the cell's name, activation function, and all weight values
     * in a human-readable format. Useful for debugging and inspection
     * of neural network state during development.
     * 
     * @return void
     * 
     * @example
     * ```php
     * $cell = new Cell("neuron1", [5, 252, 8]);
     * $cell->Print();
     * // Output: neuron1 (ReLU): 5 252 8
     * ```
     */
    public function Print(): void
    {
        echo "{$this->name} ({$this->activationFunction->getName()}): ";
        foreach ($this->dna as $value) {
            echo "{$value} ";
        }
        echo PHP_EOL;
    }

    /**
     * Creates a Cell instance from JSON data (deserialization).
     * 
     * Reconstructs a cell from its JSON representation, restoring the name,
     * weights, and activation function. The activation function is determined
     * by the stored name and mapped to the appropriate class. If no activation
     * function is specified, defaults to ReLU.
     * 
     * @param string $json JSON string containing cell data (must be non-empty)
     * 
     * @return Cell Reconstructed cell instance
     * 
     * @throws SerializationException When JSON is invalid or activation function is unknown
     * @throws ValidationException When loaded data is invalid
     * 
     * @example
     * ```php
     * $json = '{"format":"nina-wide-2.1","name":"neuron1","dna":[5,252,8],"activation":"relu","bias":0,"shift":0}';
     * $cell = Cell::Load($json);
     * ```
     */
    public static function Load(string $json): Cell
    {
        if (empty(trim($json))) {
            throw SerializationException::invalidFormat('JSON string', 'empty string');
        }

        $data = json_decode($json, true);

        if ($data === null) {
            throw SerializationException::jsonError('decode', json_last_error());
        }

        return self::fromArray(\is_array($data) ? $data : []);
    }

    public static function fromArray(array $data): self
    {
        if (!isset($data['name']) || !isset($data['dna'])) {
            throw SerializationException::invalidFormat(
                'Cell JSON with name and dna fields',
                'JSON missing required fields'
            );
        }

        if (($data['format'] ?? null) !== \mc\MODEL_FORMAT || !is_string($data['activation'] ?? null)) {
            throw SerializationException::invalidFormat(\mc\MODEL_FORMAT, 'missing format or activation');
        }
        $activationFunction = self::CreateActivationFromName($data['activation']);

        $bias = $data['bias'] ?? null;
        if (!is_int($bias) || $bias < 0 || $bias > \mc\MAX_WEIGHT) {
            throw SerializationException::invalidFormat('byte', 'invalid bias');
        }
        if (!is_array($data['dna']) || !$data['dna']) {
            throw SerializationException::invalidFormat('non-empty byte array', 'invalid DNA');
        }
        foreach ($data['dna'] as $weight) {
            if (!is_int($weight) || $weight < 0 || $weight > \mc\MAX_WEIGHT) {
                throw SerializationException::invalidFormat('integer weights in [0, 255]', 'invalid DNA');
            }
        }
        if (!is_int($data['shift'] ?? null) || $data['shift'] < 0 || $data['shift'] > 30) {
            throw SerializationException::invalidFormat('integer shift in [0,30]', 'invalid shift');
        }
        return new Cell($data["name"], $data["dna"], $activationFunction, $bias, $data['shift']);
    }

    /**
     * Create activation function instance from name
     * 
     * @param string $name Name of the activation function
     * @return ActivationFunction The activation function instance
     */
    private static function CreateActivationFromName(string $name): ActivationFunction
    {
        switch (strtolower($name)) {
            case 'sigmoid':
                return new \mc\nina\activation\Sigmoid();
            case 'tanh':
                return new \mc\nina\activation\Tanh();
            case 'relu':
                return new \mc\nina\activation\ReLU();
            case 'softmax':
                return new \mc\nina\activation\Softmax();
            default:
                throw SerializationException::invalidFormat('known activation', $name);
        }
    }

    /**
     * Calculate cell output and cache intermediate values for backpropagation.
     * 
     * Enhanced version of Calculate() that stores intermediate results needed
     * for the backward pass in backpropagation algorithm.
     * 
     * @param array<int> $values Input bytes to multiply with weights
     * 
     * @return int Activated output of the cell
     * 
     * @throws ValidationException When input array is invalid
     * @throws ComputationException When computation fails
     * 
     * @example
     * ```php
     * $cell = new Cell("neuron", [120, 4], new Sigmoid());
     * $output = $cell->ForwardPass([1, 2]); // Computes and caches for backprop
     * ```
     */
    public function ForwardPass(array $values): int
    {
        $this->invalidateForward();
        if ($this::class === self::class) {
            $this->checkInputSize(count($values));
            $inputs = self::validateInputs($values);
            $z = $this->dotProduct($inputs);
        } else {
            // Preserve custom CalculateRaw implementations.
            $z = $this->CalculateRaw($values);
            $inputs = self::validateInputs($values);
        }
        $this->lastActivation = $this->activateSum($z);
        $this->lastWeightedSum = $z;
        $this->lastInputs = $inputs;

        return $this->lastActivation;
    }

    /**
     * Get the cached weighted sum from the last forward pass.
     * 
     * Returns the weighted sum (before activation) that was computed during
     * the last call to ForwardPass(). This is needed for backpropagation.
     * 
     * @return int The cached weighted sum
     * 
     * @throws ComputationException When no forward pass has been performed
     * 
     * @example
     * ```php
     * $cell->ForwardPass([1, 2]);
     * $weightedSum = $cell->getLastWeightedSum(); // Gets cached value
     * ```
     */
    public function getLastWeightedSum(): int
    {
        if ($this->lastWeightedSum === null) {
            throw NetworkException::incompatibleOperation(
                'getLastWeightedSum',
                'No forward pass has been performed. Call ForwardPass() first.'
            );
        }

        return $this->lastWeightedSum;
    }

    /**
     * Get the cached activation output from the last forward pass.
     * 
     * Returns the activation output that was computed during the last call
     * to ForwardPass(). This is needed for some backpropagation computations.
     * 
     * @return int The cached activation output
     * 
     * @throws ComputationException When no forward pass has been performed
     * 
     * @example
     * ```php
     * $cell->ForwardPass([1, 2]);
     * $activation = $cell->getLastActivation(); // Gets cached value
     * ```
     */
    public function getLastActivation(): int
    {
        if ($this->lastActivation === null) {
            throw NetworkException::incompatibleOperation(
                'getLastActivation',
                'No forward pass has been performed. Call ForwardPass() first.'
            );
        }

        return $this->lastActivation;
    }

    /**
     * Get the cached input values from the last forward pass.
     * 
     * Returns the input values that were used during the last call to ForwardPass().
     * This is needed for calculating weight gradients during backpropagation.
     * 
     * @return array<int> The cached input values
     * 
     * @throws ComputationException When no forward pass has been performed
     * 
     * @example
     * ```php
     * $cell->ForwardPass([1, 2]);
     * $inputs = $cell->getLastInputs(); // Gets [1, 2]
     * ```
     */
    public function getLastInputs(): array
    {
        if ($this->lastInputs === null) {
            throw NetworkException::incompatibleOperation(
                'getLastInputs',
                'No forward pass has been performed. Call ForwardPass() first.'
            );
        }

        return $this->lastInputs;
    }

    /**
     * Calculate the derivative of the activation function at the last weighted sum.
     * 
     * Computes the derivative of the activation function at the weighted sum
     * from the last forward pass. This is a key component in backpropagation.
     * 
     * @return int The activation function derivative
     * 
     * @throws ComputationException When no forward pass has been performed
     * 
     * @example
     * ```php
     * $cell->ForwardPass([1, 2]);
     * $derivative = $cell->getActivationDerivative(); // f'(weighted_sum)
     * ```
     */
    public function getActivationDerivative(): int
    {
        if ($this->lastWeightedSum === null) {
            throw NetworkException::incompatibleOperation(
                'getActivationDerivative',
                'No forward pass has been performed. Call ForwardPass() first.'
            );
        }

        if ($this->activationFunction::class === Softmax::class) {
            return Softmax::coefficient($this->getLastActivation(), $this->getLastActivation(), true);
        }
        return $this->activationFunction->derivative($this->lastWeightedSum);
    }

    /**
     * Update weights using calculated gradients.
     * 
     * Applies weight updates based on gradients computed during backpropagation.
     * The signed integer gradient is scaled by the negative rate and rounded.
     * Adding the step saturates each weight in [0, 255].
     * 
     * @param array<int> $gradients Array of gradients for each weight (must match DNA size)
     * @param float $learningRate Learning rate for weight updates (typically 0.001 to 0.1)
     * 
     * @throws ValidationException When gradients array size doesn't match DNA size
     * @throws ComputationException When learning rate or gradients are invalid
     * 
     * @example
     * ```php
     * $cell = new Cell("neuron", [5, 253]);
     * $gradients = [4, -4];
     * $cell->updateWeights($gradients, 0.25); // [4, 254]
     * ```
     */
    public function updateWeights(array $gradients, float $learningRate): void
    {
        // Validate learning rate
        if (!is_finite($learningRate) || $learningRate <= 0) {
            throw ComputationException::invalidNumericalValue(
                $learningRate,
                'learning rate (must be positive and finite)'
            );
        }

        // Validate gradients array size
        if (count($gradients) !== count($this->dna)) {
            throw ValidationException::invalidArraySize(
                'gradients',
                count($gradients),
                count($this->dna)
            );
        }

        $deltas = [];
        foreach (self::validateInputs($gradients, 'gradients') as $gradient) {
            $deltas[] = -$learningRate * $gradient;
        }
        $this->applyDeltas($deltas);
    }

    /**
     * Updates cell weights directly with new DNA values.
     * 
     * @param array<int> $dna New weight values (must match current DNA size)
     * 
     * @throws ValidationException When DNA size does not match
     * @throws ComputationException When values are non-finite
     */
    public function setDna(array $dna): void
    {
        if (count($dna) !== count($this->dna)) {
            throw ValidationException::invalidArraySize('dna', count($dna), count($this->dna));
        }
        $this->dna = self::validateInputs($dna, 'dna');
        $this->invalidateForward();
    }

    /** @internal Validate the entire sparse row before committing any coordinate. */
    public function applySparseSgd(array $row, int $db, float $rate): void
    {
        if (
            !is_finite($rate) || $rate <= 0
        ) {
            throw NetworkException::incompatibleOperation('sparse SGD', 'Invalid weights, rate or bias');
        }
        $bias = adjust_weight($this->bias, -$rate * $db);
        foreach ($row as $i => $g) {
            if (!is_int($i) || !isset($this->dna[$i]) || !is_int($g)) {
                throw NetworkException::incompatibleOperation('sparse SGD', "Invalid gradient at $i");
            }
            $row[$i] = adjust_weight($this->dna[$i], -$rate * $g);
        }
        $this->invalidateForward();
        foreach ($row as $i => $weight) {
            $this->dna[$i] = $weight;
        }
        $this->bias = $bias;
    }

    /**
     * Add signed steps, saturating at zero and MAX_WEIGHT after rounding each step.
     * 
     * @param list<int|float> $deltas Signed amounts; +255 is a positive step.
     * 
     * @throws ValidationException When deltas size does not match DNA size
     * @throws ComputationException When deltas or results are non-finite
     */
    public function applyDeltas(array $deltas): void
    {
        if (count($deltas) !== count($this->dna)) {
            throw ValidationException::invalidArraySize('deltas', count($deltas), count($this->dna));
        }
        // Validate the whole row before the first write, without copying unshared DNA.
        if (!array_is_list($deltas) || !array_is_list($this->dna)) {
            throw ValidationException::invalidValue('deltas', 'invalid entry', 'dense numeric list');
        }
        foreach ($deltas as $delta) {
            if (!is_numeric($delta)) {
                throw ValidationException::invalidValue('deltas', 'invalid entry', 'dense numeric list');
            }
            if (!is_int($delta) && !is_finite((float) $delta)) {
                throw ComputationException::invalidNumericalValue((float) $delta, 'parameter delta');
            }
        }
        foreach ($deltas as $i => $delta) {
            $this->dna[$i] = adjust_weight($this->dna[$i], +$delta);
        }
        $this->invalidateForward();
    }

    /**
     * Clear cached forward pass data.
     * 
     * Clears all cached intermediate values from forward pass.
     * This can be useful for memory management or debugging.
     * 
     * @example
     * ```php
     * $cell->ForwardPass([1, 2]);
     * $cell->clearCache(); // Clears all cached values
     * ```
     */
    public function clearCache(): void
    {
        $this->invalidateForward();
    }

    // Parameter writes invalidate internal values without dispatching a user cleanup hook.
    private function invalidateForward(): void
    {
        ++$this->cacheRevision;
        $this->lastWeightedSum = null;
        $this->lastActivation = null;
        $this->lastInputs = null;
    }

    /**
     * Serializes the cell to JSON format for persistence or transmission.
     * 
     * Converts the cell's state (name, weights, activation function) into a JSON string.
     * The activation function is stored by name and can be reconstructed during loading.
     * This enables saving trained models and restoring them later.
     * 
     * @return string JSON representation of the cell
     * 
     * @throws SerializationException When JSON encoding fails
     * 
     * @example
     * ```php
     * $cell = new Cell("neuron1", [5, 253, 8]);
     * $json = $cell->Json();
     * // Returns: {"name":"neuron1","dna":[5,253,8],"activation":"relu"}
     * ```
     */
    public function Json(): string
    {
        $json = json_encode($this->toArray());

        if ($json === false) {
            throw SerializationException::jsonError('encode', json_last_error());
        }

        return $json;
    }

    public function toArray(): array
    {
        $data = ['format' => \mc\MODEL_FORMAT, 'name' => $this->name, 'dna' => $this->dna, 'activation' => $this->activationFunction->getName()];
        $data['bias'] = $this->bias;
        $data['shift'] = $this->shift;
        return $data;
    }
}
