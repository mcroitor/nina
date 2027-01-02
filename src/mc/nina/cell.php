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
 * One neuron with byte-encoded weights, a byte bias and an integer activation.
 *
 * @author Mihail Croitor
 */
class Cell
{
    private string $name;

    /** @var array<int> Stored bytes, including the zero point for signed weights. */
    private array $dna;
    private ActivationFunction $activationFunction;
    private int $bias;
    private ?int $lastWeightedSum = null;
    private ?int $lastActivation = null;

    /** @var list<int>|null */
    private ?array $lastInputs = null;
    private int $cacheRevision = 0;

    /** @internal Detect cache replacement, even for identical predictions. */
    public function cacheRevision(): int
    {
        return $this->cacheRevision;
    }

    /**
     * Weights and bias saturate to the byte range. The default activation is ReLU.
     *
     * @param non-empty-array<int> $dna Stored weights. Use fromSignedWeights() for effective coefficients.
     * @param int $shift Divide the dot product by 2^shift (0–30) and round before adding bias.
     * @param bool $signed Subtract SIGNED_ZERO from each stored weight during computation.
     * @throws ValidationException For invalid names, weights or shifts.
     */
    public function __construct(string $name, array $dna, ?ActivationFunction $activationFunction = null,
        int $bias = 0, public readonly int $shift = 0, public readonly bool $signed = false)
    {
        if ($shift < 0 || $shift > 30) {
            throw ValidationException::outOfRange('shift', $shift, 0, 30);
        }
        if (empty(trim($name))) {
            throw ValidationException::invalidValue('name', $name, 'non-empty string');
        }

        if (empty($dna)) {
            throw ValidationException::invalidValue('dna', 'empty array', 'non-empty array');
        }

        $this->name = trim($name);
        $this->bias = saturate($bias);
        $this->dna = self::validateInputs($dna, 'dna');
        $this->activationFunction = $activationFunction ?? new ReLU();
    }

    /**
     * Create a cell with identical unsigned weights.
     *
     * @throws ValidationException For an empty name or nonpositive size.
     */
    public static function Create(string $name, int $size, int $value = 0, ?ActivationFunction $activationFunction = null, int $bias = 0): Cell
    {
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

    public function GetName(): string
    {
        return $this->name;
    }

    /** @return array<int> Stored bytes. Subtract zeroPoint() for effective weights. */
    public function GetDna(): array
    {
        return $this->dna;
    }

    public function GetSize(): int
    {
        return \count($this->dna);
    }

    /**
     * Return the stored byte at a zero-based index.
     *
     * @throws ValidationException For an invalid index.
     */
    public function GetValue(int $index): int
    {
        if ($index < 0 || $index >= \count($this->dna) || !isset($this->dna[$index])) {
            throw ValidationException::outOfRange('index', $index, 0, \count($this->dna) - 1);
        }
        return $this->dna[$index];
    }

    public function GetActivationFunction(): ActivationFunction
    {
        return $this->activationFunction;
    }

    public function SetActivationFunction(ActivationFunction $activationFunction): void
    {
        $this->activationFunction = $activationFunction;
        $this->invalidateForward();
    }

    /**
     * Mutate each weight and the bias with probability $percent, preserving activation, shift and signedness.
     */
    public function Born(int $percent): Cell
    {
        $name = \mc\uuid();
        $dna = [];
        foreach ($this->dna as $value) {
            $dna[] = \mc\mutate($value, $percent);
        }
        $bias = \mc\mutate($this->bias, $percent);
        return new Cell($name, $dna, $this->activationFunction, $bias, $this->shift, $this->signed);
    }

    /**
     * @param list<int> $values One input per weight.
     * @throws ValidationException For an invalid input vector.
     * @throws ComputationException If arithmetic or activation fails.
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
     * Return bias + round(sum(input × effective weight) / 2^shift) before activation.
     *
     * @param list<int> $values One input per weight.
     * @throws ValidationException For an invalid input vector.
     * @throws ComputationException For non-finite inputs or integer overflow.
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

    /** Construct from effective coefficients, while GetDna and setDna always use bytes. */
    public static function fromSignedWeights(string $name, array $weights, ?ActivationFunction $activationFunction = null,
        int $bias = 0, int $shift = 0): self
    {
        $dna = [];
        foreach ($weights as $i => $weight) {
            if (!is_int($weight) || $weight < -\mc\SIGNED_ZERO || $weight >= \mc\SIGNED_ZERO) {
                throw ValidationException::invalidValue("weights[$i]", $weight, 'integer in [-128,127]');
            }
            $dna[$i] = $weight + \mc\SIGNED_ZERO;
        }
        return new self($name, $dna, $activationFunction, $bias, $shift, true);
    }

    public function zeroPoint(): int
    {
        return $this->signed ? \mc\SIGNED_ZERO : 0;
    }

    /** Sparse entries and dense lists share the same coordinate arithmetic. */
    private function dotProduct(array $numeric): int
    {
        if (!array_is_list($this->dna)) {
            throw NetworkException::incompatibleOperation('dot product', 'Expected a dense weight list');
        }
        $result = 0;
        $zero = $this->zeroPoint();
        foreach ($numeric as $i => $value) {
            $result += $value * ($this->dna[$i] - $zero);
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

    /** Write the cell name, activation and stored weights to stdout. */
    public function Print(): void
    {
        echo "{$this->name} ({$this->activationFunction->getName()}): ";
        foreach ($this->dna as $value) {
            echo "{$value} ";
        }
        echo PHP_EOL;
    }

    /**
     * Restore a versioned JSON model.
     *
     * @throws SerializationException For malformed JSON or unsupported cell data.
     * @throws ValidationException For invalid constructor arguments.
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

        $signed = ($data['format'] ?? null) === \mc\SIGNED_MODEL_FORMAT;
        if ((!$signed && ($data['format'] ?? null) !== \mc\MODEL_FORMAT) || !is_string($data['activation'] ?? null)) {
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
        return new Cell($data["name"], $data["dna"], $activationFunction, $bias, $data['shift'], $signed);
    }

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
     * Cache inputs, the raw sum and the activation for backpropagation.
     *
     * @param list<int> $values One input per weight.
     * @throws ValidationException For an invalid input vector.
     * @throws ComputationException If arithmetic or activation fails.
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

    /** @throws NetworkException If the cached sum is unavailable. */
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

    /** @throws NetworkException If the cached activation is unavailable. */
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
     * @return list<int> Cached dense inputs.
     * @throws NetworkException If no dense inputs are cached.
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
     * For Softmax, return the diagonal Jacobian entry.
     *
     * @throws NetworkException If no forward pass is cached.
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
     * Apply one gradient step to weights only, without optimizer state.
     *
     * @param list<int> $gradients One signed gradient per weight.
     * @throws ValidationException For an invalid gradient vector.
     * @throws ComputationException For an invalid learning rate or non-finite gradient.
     */
    public function updateWeights(array $gradients, float $learningRate): void
    {
        if (!is_finite($learningRate) || $learningRate <= 0) {
            throw ComputationException::invalidNumericalValue(
                $learningRate,
                'learning rate (must be positive and finite)'
            );
        }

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
     * @param array<int> $dna Replacement stored bytes, with the same length as the original.
     * @throws ValidationException For an invalid size or non-integer weights.
     */
    public function setDna(array $dna): void
    {
        if (count($dna) !== count($this->dna)) {
            throw ValidationException::invalidArraySize('dna', count($dna), count($this->dna));
        }
        $this->dna = self::validateInputs($dna, 'dna');
        $this->invalidateForward();
    }

    /** @internal Restore parameters without calling potentially failing subclass setters. */
    final public function parameterRollback(?array $sparseRow = null): \Closure
    {
        $bias = $this->bias;
        if ($sparseRow !== null) {
            $before = [];
            foreach ($sparseRow as $i => $_) {
                $before[$i] = $this->dna[$i];
            }
            return function () use ($before, $bias): void {
                foreach ($before as $i => $weight) {
                    $this->dna[$i] = $weight;
                }
                $this->bias = $bias;
                $this->invalidateForward();
            };
        }

        // Keep a byte per weight without retaining the PHP array across an in-place write.
        if (array_is_list($this->dna)) {
            $before = '';
            for ($i = 0, $n = count($this->dna); $i < $n; $i += 4096) {
                $before .= pack('C*', ...($n <= 4096 ? $this->dna : array_slice($this->dna, $i, 4096)));
            }
        } else {
            $before = $this->dna;
        }
        return function () use ($before, $bias): void {
            $this->dna = is_string($before) ? array_values(unpack('C*', $before)) : $before;
            $this->bias = $bias;
            $this->invalidateForward();
        };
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

    /** @throws SerializationException If encoding fails. */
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
        $data = ['format' => $this->signed ? \mc\SIGNED_MODEL_FORMAT : \mc\MODEL_FORMAT,
            'name' => $this->name, 'dna' => $this->dna, 'activation' => $this->activationFunction->getName()];
        $data['bias'] = $this->bias;
        $data['shift'] = $this->shift;
        return $data;
    }
}
