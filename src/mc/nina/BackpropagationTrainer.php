<?php

namespace mc\nina;

include_once __DIR__ . '/optimizer/Optimizer.php';
include_once __DIR__ . '/optimizer/AbstractOptimizer.php';
include_once __DIR__ . '/optimizer/SGD.php';
include_once __DIR__ . '/optimizer/Adam.php';
include_once __DIR__ . '/optimizer/RMSprop.php';
include_once __DIR__ . '/schedule/LearningRateSchedule.php';
include_once __DIR__ . '/schedule/ConstantSchedule.php';
include_once __DIR__ . '/schedule/StepDecaySchedule.php';
include_once __DIR__ . '/schedule/ExponentialSchedule.php';
include_once __DIR__ . '/schedule/PlateauSchedule.php';

use mc\nina\exception\ValidationException;
use mc\nina\exception\TrainingException;
use mc\nina\exception\ComputationException;
use mc\nina\exception\NetworkException;
use mc\nina\loss\LossFunction;
use mc\nina\activation\Softmax;
use mc\nina\loss\CrossEntropy;
use mc\nina\vector\SparseVector;
use mc\nina\optimizer\Optimizer;
use mc\nina\optimizer\BiasAwareOptimizer;
use mc\nina\optimizer\CheckpointableOptimizer;
use mc\nina\optimizer\SGD;
use function mc\byte;
use function mc\rounded_div;
use function mc\wide_int;
use mc\nina\schedule\LearningRateSchedule;
use mc\nina\schedule\ConstantSchedule;

/**
 * Backpropagation with signed integer gradients and per-cell weight and bias updates.
 *
 * @author Mihail Croitor
 */
class BackpropagationTrainer
{
    private Network $network;

    /** Only a complete forward pass can supply inputs for a weight update. */
    private bool $forwardCacheValid = false;
    private array $cacheRevisions = [];
    private array $lastPrediction = [];
    private bool $fusedOutput = false;

    private LossFunction $lossFunction;
    private float $learningRate;
    private float $initialLearningRate;
    private Optimizer $optimizer;
    private LearningRateSchedule $lrSchedule;

    /** @var list<int> */
    private array $lossHistory = [];
    private int $currentEpoch = 0;
    private ?float $clipValue = null;
    private ?float $clipNorm = null;

    /**
     * Defaults to plain SGD and a constant learning rate.
     *
     * @throws ValidationException For a non-finite rate.
     * @throws ComputationException For a rate outside (0, 1].
     */
    public function __construct(
        Network $network,
        LossFunction $lossFunction,
        float $learningRate,
        ?Optimizer $optimizer = null,
        ?LearningRateSchedule $lrSchedule = null
    ) {
        $this->network = $network;
        $this->lossFunction = $lossFunction;
        $this->assignLearningRate($learningRate);
        $this->optimizer = $optimizer ?? new SGD();
        $this->lrSchedule = $lrSchedule ?? new ConstantSchedule();
    }

    public function getNetwork(): Network
    {
        return $this->network;
    }

    /** Alias of getNetwork(). */
    public function getTrainedNetwork(): Network
    {
        return $this->network;
    }

    public function getLossFunction(): LossFunction
    {
        return $this->lossFunction;
    }

    public function getLearningRate(): float
    {
        return $this->learningRate;
    }

    /**
     * Set both the current rate and the base rate for the schedule.
     *
     * @throws ValidationException For a non-finite rate.
     * @throws ComputationException For a rate outside (0, 1].
     */
    public function setLearningRate(float $learningRate): void
    {
        $this->assignLearningRate($learningRate);
    }

    private function assignLearningRate(float $learningRate): void
    {
        if (!is_finite($learningRate)) {
            throw ValidationException::invalidValue(
                'learningRate',
                $learningRate,
                'finite numeric value',
                "got " . gettype($learningRate)
            );
        }

        if ($learningRate <= 0.0) {
            throw ComputationException::invalidNumericalValue(
                $learningRate,
                'learning rate must be positive'
            );
        }

        if ($learningRate > 1.0) {
            throw ComputationException::invalidNumericalValue(
                $learningRate,
                'learning rate too large (should be ≤ 1.0)'
            );
        }

        $this->learningRate = $learningRate;
        $this->initialLearningRate = $learningRate;
    }

    public function getOptimizer(): Optimizer
    {
        return $this->optimizer;
    }

    public function setOptimizer(Optimizer $optimizer): void
    {
        $this->optimizer = $optimizer;
    }

    public function getLearningRateSchedule(): LearningRateSchedule
    {
        return $this->lrSchedule;
    }

    public function setLearningRateSchedule(LearningRateSchedule $lrSchedule): void
    {
        $this->lrSchedule = $lrSchedule;
    }

    /** Set L2 regularization on the current optimizer. */
    public function setWeightDecay(float $weightDecay): void
    {
        $this->optimizer->setWeightDecay($weightDecay);
    }

    public function getWeightDecay(): float
    {
        return $this->optimizer->getWeightDecay();
    }

    public function setL1Regularization(float $l1): void
    {
        $this->optimizer->setL1($l1);
    }

    public function getL1Regularization(): float
    {
        return $this->optimizer->getL1();
    }

    /** Reset the optimizer and learning rate schedule. */
    public function resetOptimizer(): void
    {
        $this->optimizer->reset();
        $this->lrSchedule->reset();
    }

    /** Positive absolute gradient limit, or null to disable. */
    public function setClipValue(?float $clipValue): void
    {
        if ($clipValue !== null && ($clipValue <= 0.0 || !is_finite($clipValue))) {
            throw ValidationException::invalidValue('clipValue', $clipValue, 'positive finite float or null');
        }
        $this->clipValue = $clipValue;
    }

    public function getClipValue(): ?float
    {
        return $this->clipValue;
    }

    /** Positive Euclidean norm limit per cell, or null to disable. */
    public function setClipNorm(?float $clipNorm): void
    {
        if ($clipNorm !== null && ($clipNorm <= 0.0 || !is_finite($clipNorm))) {
            throw ValidationException::invalidValue('clipNorm', $clipNorm, 'positive finite float or null');
        }
        $this->clipNorm = $clipNorm;
    }

    public function getClipNorm(): ?float
    {
        return $this->clipNorm;
    }

    /**
     * Clip weights and bias together, first by value and then by norm.
     *
     * @param array<int, int> $gradients Dense or indexed weight gradients.
     */
    private function applyGradientClipping(array &$gradients, int &$db): void
    {
        if ($this->clipValue === null && $this->clipNorm === null) {
            return;
        }
        if ($this->clipValue !== null) {
            $limit = (int) min(PHP_INT_MAX, $this->clipValue);
            $db = max(-$limit, min($limit, $db));
            foreach ($gradients as $i => $g) {
                $gradients[$i] = max(-$limit, min($limit, $g));
            }
        }
        if ($this->clipNorm === null) return;
        $sumSq = $db ** 2;
        foreach ($gradients as $g) $sumSq += $g * $g;
        $norm = sqrt($sumSq);
        if ($norm <= $this->clipNorm) return;
        $factor = $this->clipNorm / $norm;
        foreach ($gradients as $i => $g) $gradients[$i] = (int) ($g * $factor);
        $db = (int) ($db * $factor);
    }

    /** @return list<int> Losses recorded by single-example updates. */
    public function getLossHistory(): array
    {
        return $this->lossHistory;
    }

    /** Zero-based epoch index. */
    public function getCurrentEpoch(): int
    {
        return $this->currentEpoch;
    }

    /** Clear loss history and reset the epoch counter. */
    public function clearHistory(): void
    {
        $this->lossHistory = [];
        $this->currentEpoch = 0;
    }

    /**
     * Cache a dense pass for backwardPass().
     *
     * @return list<int> Final layer activations.
     * @throws NetworkException If the forward pass fails.
     * @throws ValidationException For empty input.
     */
    public function forwardPass(array $input): array
    {
        return $this->forwardForTraining($input);
    }

    private function forwardForTraining(array|SparseVector $input): array
    {
        $this->forwardCacheValid = false;
        $this->cacheRevisions = [];
        try {
            if (empty($input)) {
                throw ValidationException::invalidValue('input', 'empty array', 'non-empty array');
            }

            $numLayers = $this->network->GetNrLayers();
            if ($numLayers === 0) {
                throw NetworkException::invalidArchitecture('network has no layers');
            }

            $currentInput = $input;

            for ($layerIndex = 0; $layerIndex < $numLayers; $layerIndex++) {
                $layer = $this->network->GetLayer($layerIndex);
                $numCells = $layer->GetSize();

                if ($numCells === 0) {
                    throw NetworkException::invalidArchitecture("layer {$layerIndex} has no cells");
                }

                // Only external dense inputs need resizing. Network checks adjacent layers.
                if ($currentInput instanceof SparseVector) {
                    $currentInput = Cell::forwardSparseForTraining($layer, $currentInput);
                    continue;
                }
                if ($layerIndex === 0) {
                    $expectedSize = $layer->GetCell(0)->GetSize();
                    if (count($currentInput) < $expectedSize) {
                        $currentInput = array_pad($currentInput, $expectedSize, 0);
                    } elseif (count($currentInput) > $expectedSize) {
                        $currentInput = array_slice($currentInput, 0, $expectedSize);
                    }
                }

                $currentInput = $layer->forwardPassForTraining($currentInput, $layerIndex);
                if (is_array($input)) {
                    foreach ($layer->cellsInOrder() as $cell) {
                        $this->cacheRevisions[] = $cell->cacheRevision();
                    }
                }
            }

            $this->lastPrediction = $currentInput;
            $this->fusedOutput = $this->lossFunction::class === CrossEntropy::class;
            if ($this->fusedOutput) {
                for ($i = 0; $i < $numCells; ++$i) {
                    if ($layer->GetCell($i)->GetActivationFunction()::class !== Softmax::class) {
                        $this->fusedOutput = false;
                        break;
                    }
                }
            }
            $this->forwardCacheValid = is_array($input);
            return $currentInput;
        } catch (\Throwable $e) {
            // Only a failed pass can leave a mix of old and new cell caches.
            $this->clearNetworkCache();
            if (empty($input) || $e instanceof NetworkException || $e instanceof \Error) {
                throw $e;
            }
            throw NetworkException::incompatibleOperation(
                'forward pass',
                "Forward pass failed: " . $e->getMessage()
            );
        }
    }

    /**
     * Pass the unchanged prediction from the latest dense forwardPass(). An update consumes the cache.
     *
     * @throws NetworkException For a stale cache, incompatible optimizer or failed update.
     * @throws ComputationException If gradient computation fails.
     * @throws ValidationException For empty or mismatched vectors.
     */
    public function backwardPass(array $predicted, array $expected): void
    {
        if (empty($predicted)) {
            throw ValidationException::invalidValue('predicted', 'empty array', 'non-empty array');
        }

        if (empty($expected)) {
            throw ValidationException::invalidValue('expected', 'empty array', 'non-empty array');
        }

        if (count($predicted) !== count($expected)) {
            throw ValidationException::invalidArraySize(
                'predicted',
                count($predicted),
                count($expected)
            );
        }

        $this->requireFreshCache('backward pass');
        if ($predicted !== $this->lastPrediction) {
            throw NetworkException::incompatibleOperation('backward pass', 'Prediction differs from cache');
        }

        $this->checkOptimizer();
        try {
            $weights = $biases = [];
            $this->writeGradientsFromCache($predicted, $expected, $weights, $biases, false);
            $this->commitBatch($weights, $biases, 1, false, true);
        } catch (NetworkException|ComputationException $e) {
            throw $e;
        } catch (\Exception $e) {
            throw NetworkException::incompatibleOperation(
                'backward pass',
                "Backward pass failed: " . $e->getMessage()
            );
        }
    }

    /**
     * Compute weight gradients without updating the network.
     *
     * @return array<int, array<int, list<int>>> Indexed by layer, cell and weight.
     */
    public function computeGradients(array $input, array $expected): array
    {
        return $this->computeParameterGradients($input, $expected)['weights'];
    }

    public function computeParameterGradients(array $input, array $expected): array
    {
        $weights = $biases = [];
        $this->writeGradientsFromCache($this->forwardPass($input), $expected, $weights, $biases, false);
        return compact('weights', 'biases');
    }

    private function checkSparseOptimizer(): void
    {
        $o = $this->optimizer;
        $reason = match (true) {
            $o::class !== SGD::class => 'expected built-in SGD, got ' . $o::class,
            $o->getMomentum() !== 0.0 => 'momentum must be zero',
            $o->isNesterov() => 'Nesterov must be disabled',
            $o->getL1() !== 0.0 => 'L1 must be zero',
            $o->getWeightDecay() !== 0.0 => 'L2 weight decay must be zero',
            default => null,
        };
        if ($reason !== null) {
            throw TrainingException::invalidTrainingData(
                "Sparse training: $reason. Convert inputs with toDense() and use trainBatch()."
            );
        }
    }

    private function validateTrainingData(array $data, bool $sparse): void
    {
        if ($sparse) {
            $this->forwardCacheValid = false;
            $this->clearNetworkCache();
        }
        $dimension = $this->network->GetLayer(0)->GetCell(0)->GetSize();
        $width = $this->network->GetLayer($this->network->GetNrLayers() - 1)->GetSize();
        foreach ($data as $index => $pair) {
            if (!is_array($pair) || !array_is_list($pair) || count($pair) !== 2
                || !is_array($pair[1]) || !array_is_list($pair[1]) || count($pair[1]) !== $width) {
                throw TrainingException::invalidTrainingData("Expected [input, target] with $width outputs at $index");
            }
            [$input, $targets] = $pair;
            if ($sparse) {
                if (!$input instanceof SparseVector || $input->dimension() !== $dimension) {
                    throw TrainingException::invalidTrainingData("Expected sparse input of width $dimension at $index");
                }
                $input->inputEntries();
            } else {
                if (!is_array($input) || !array_is_list($input) || count($input) !== $dimension) {
                    throw TrainingException::invalidTrainingData("Expected dense input of width $dimension at $index");
                }
                foreach ($input as $i => $value) {
                    if (!is_numeric($value) || !is_finite((float) $value)) {
                        throw TrainingException::invalidTrainingData("Invalid input at example $index, index $i");
                    }
                }
            }
            foreach ($targets as $i => $target) {
                if (!\mc\is_byte($target)) {
                    throw TrainingException::invalidTrainingData("Invalid target at example $index, index $i");
                }
            }
        }
    }

    /** First-layer rows are SparseVector instances; all other rows are dense. */
    public function computeSparseParameterGradients(SparseVector $input, array $expected): array
    {
        $this->validateTrainingData([[$input, $expected]], true);
        $weights = $biases = [];
        try {
            $predicted = $this->forwardForTraining($input);
            $this->writeGradientsFromCache($predicted, $expected, $weights, $biases, false, $input);
            foreach ($weights[0] as $i => $row) {
                $weights[0][$i] = new SparseVector($input->dimension(), $row, gradient: true);
            }
            return compact('weights', 'biases');
        } catch (\Throwable $e) {
            $this->clearNetworkCache();
            throw $e;
        }
    }

    private function sparseSample(SparseVector $input, array $expected, array &$weights,
        array &$biases, bool $accumulate): int
    {
        try {
            $prediction = $this->forwardForTraining($input);
            $loss = $this->lossFunction->calculate($prediction, $expected);
            $this->writeGradientsFromCache($prediction, $expected, $weights, $biases, $accumulate, $input);
            return $loss;
        } catch (\Throwable $e) {
            $this->clearNetworkCache();
            throw $e;
        }
    }

    public function trainSparseSingle(SparseVector $input, array $expected): int
    {
        $this->checkSparseOptimizer();
        $this->validateTrainingData([[$input, $expected]], true);
        $weights = $biases = [];
        $loss = $this->sparseSample($input, $expected, $weights, $biases, false);
        $this->commitBatch($weights, $biases, 1, true, true);
        $this->lossHistory[] = $loss;
        return $loss;
    }

    private function checkOptimizer(): void
    {
        $optimizer = $this->optimizer;
        if ($optimizer instanceof BiasAwareOptimizer) {
            if (in_array($optimizer::class, [SGD::class, optimizer\Adam::class, optimizer\RMSprop::class], true)) {
                return;
            }
            $single = (new \ReflectionMethod($optimizer, 'update'))->getDeclaringClass()->getName();
            $joint = (new \ReflectionMethod($optimizer, 'updateWithBias'))->getDeclaringClass()->getName();
            if (!is_subclass_of($single, $joint)) {
                return;
            }
        }
        throw NetworkException::incompatibleOperation('bias', 'Optimizer must implement updateWithBias');
    }

    private function requireFreshCache(string $operation): void
    {
        if (!$this->forwardCacheValid) {
            throw NetworkException::incompatibleOperation($operation, 'A fresh forward pass is required');
        }
        $i = 0;
        foreach ($this->network->layersInOrder() as $layer) {
            foreach ($layer->cellsInOrder() as $cell) {
                if ($cell->cacheRevision() !== ($this->cacheRevisions[$i++] ?? null)) {
                    $this->forwardCacheValid = false;
                    throw NetworkException::incompatibleOperation($operation, 'Forward cache was replaced or cleared');
                }
                // An overridden ForwardPass may have returned without caching inputs.
                if ($cell::class !== Cell::class) {
                    $cell->getLastActivation();
                    $cell->getLastInputs();
                }
            }
        }
    }

    public function lossFromLastForward(array $expected): int
    {
        $this->requireFreshCache('loss');
        return $this->lossFunction->calculate($this->lastPrediction, $expected);
    }

    private function outputGradient(array $predicted, array $expected): array
    {
        return $this->fusedOutput ? $this->lossFunction->logitGradient($predicted, $expected)
            : $this->lossFunction->derivative($predicted, $expected);
    }

    /** Compute J^T g for all Softmax positions together, without allocating J. */
    private function layerDeltas(Layer $layer, array $gradient, bool $output): array
    {
        if ($output && $this->fusedOutput) {
            return $gradient;
        }
        $group = $deltas = [];
        for ($i = 0; $i < $layer->GetSize(); ++$i) {
            $cell = $layer->GetCell($i);
            if ($cell->GetActivationFunction()::class === Softmax::class) {
                $group[$i] = $cell->getLastActivation();
            } else {
                $activation = $cell->GetActivationFunction()::class;
                if ($activation === activation\Sigmoid::class || $activation === activation\Tanh::class) {
                    $y = $cell->getLastActivation();
                    $slope = rounded_div(\mc\FIXED_ONE * $y * (\mc\MAX_WEIGHT - $y)
                        * ($activation === activation\Tanh::class ? 2 : 1), \mc\MAX_WEIGHT * \mc\LOGIT_SCALE);
                    $deltas[$i] = rounded_div(wide_int($gradient[$i] * $slope), \mc\FIXED_ONE);
                } else {
                    $deltas[$i] = wide_int($gradient[$i] * $cell->getActivationDerivative());
                }
            }
        }
        // J^T g = p_i (255 g_i - dot(p, g)) / (255 * temperature).
        $dot = 0;
        foreach ($group as $j => $q) $dot = wide_int($dot + $q * $gradient[$j]);
        foreach ($group as $i => $p) {
            $deltas[$i] = rounded_div(wide_int($p * (\mc\MAX_WEIGHT * $gradient[$i] - $dot)),
                \mc\MAX_WEIGHT * \mc\LOGIT_SCALE);
        }
        return $deltas;
    }

    /** Write the first sample over the previous batch, then add subsequent samples. */
    private function writeGradientsFromCache(
        array $predicted,
        array $expected,
        array &$gradients,
        array &$biases,
        bool $accumulate,
        ?SparseVector $sparse = null
    ): void {
        $numLayers = $this->network->GetNrLayers();
        if ($numLayers === 0) {
            throw NetworkException::invalidArchitecture('network has no layers');
        }

        $currentGradient = $this->outputGradient($predicted, $expected);
        if (count($currentGradient) !== count($predicted)) {
            throw ComputationException::invalidNumericalValue(count($currentGradient), 'Loss gradient size mismatch');
        }
        $clip = $this->clipValue !== null || $this->clipNorm !== null;

        for ($layerIndex = $numLayers - 1; $layerIndex >= 0; $layerIndex--) {
            $layer = $this->network->GetLayer($layerIndex);
            $numCells = $layer->GetSize();
            $nextGradient = null;

            $deltas = $this->layerDeltas($layer, $currentGradient, $layerIndex === $numLayers - 1);
            for ($cellIndex = 0; $cellIndex < $numCells; $cellIndex++) {
                $cell = $layer->GetCell($cellIndex);
                $localGradient = $deltas[$cellIndex];
                $divisor = 1 << $cell->shift;
                $db = $localGradient;
                if ($layerIndex === 0 && $sparse !== null) {
                    $sample = [];
                    foreach ($sparse->entries() as $i => $x) {
                        $sample[$i] = rounded_div(wide_int($localGradient * $x), $divisor);
                    }
                    if ($clip) {
                        $this->applyGradientClipping($sample, $db);
                    }
                    if (!$accumulate) {
                        $gradients[0][$cellIndex] = $sample;
                        $biases[0][$cellIndex] = $db;
                    } else {
                        $row = &$gradients[0][$cellIndex];
                        foreach ($sample as $i => $g) {
                            $row[$i] = wide_int(($row[$i] ?? 0) + $g);
                        }
                        unset($row);
                        $biases[0][$cellIndex] = wide_int($biases[0][$cellIndex] + $db);
                    }
                    continue;
                }
                $cellInputs = $cell->getLastInputs();

                $gradients[$layerIndex][$cellIndex] ??= array_fill(0, count($cellInputs), 0);
                $row = &$gradients[$layerIndex][$cellIndex];
                $w = 0;
                if (!$accumulate) {
                    foreach ($cellInputs as $val) {
                        $product = wide_int($localGradient * $val);
                        $row[$w++] = $divisor === 1 ? $product : rounded_div($product, $divisor);
                    }
                    if ($clip) {
                        $this->applyGradientClipping($row, $db);
                    }
                } elseif (!$clip) {
                    foreach ($cellInputs as $val) {
                        $product = wide_int($localGradient * $val);
                        $row[$w] = wide_int($row[$w] + ($divisor === 1 ? $product : rounded_div($product, $divisor)));
                        ++$w;
                    }
                } else {
                    // Clipping applies to this cell's sample, never to the running sum.
                    $sample = [];
                    foreach ($cellInputs as $val) {
                        $sample[] = rounded_div(wide_int($localGradient * $val), $divisor);
                    }
                    $this->applyGradientClipping($sample, $db);
                    foreach ($sample as $value) {
                        $row[$w] = wide_int($row[$w] + $value);
                        ++$w;
                    }
                    unset($sample);
                }
                unset($row);
                if ($accumulate) {
                    $biases[$layerIndex][$cellIndex] = wide_int($biases[$layerIndex][$cellIndex] + $db);
                } else {
                    $biases[$layerIndex][$cellIndex] = $db;
                }

                if ($layerIndex > 0) {
                    $cellWeights = $cell->GetDna();
                    $zero = $cell->zeroPoint();
                    if ($nextGradient === null) {
                        $nextGradient = array_fill(0, count($cellWeights), 0);
                    }
                    for ($i = 0; $i < count($cellWeights); $i++) {
                        $product = wide_int(($cellWeights[$i] - $zero) * $localGradient);
                        $nextGradient[$i] = wide_int($nextGradient[$i]
                            + ($divisor === 1 ? $product : rounded_div($product, $divisor)));
                    }
                }
            }
            $currentGradient = $nextGradient;
        }
    }

    /**
     * Apply one update and record the loss computed before the update.
     *
     * @throws TrainingException If training fails.
     */
    public function trainSingle(array $input, array $expected): int
    {
        if (empty($input)) {
            throw TrainingException::invalidTrainingData('input array cannot be empty');
        }

        if (empty($expected)) {
            throw TrainingException::invalidTrainingData('expected array cannot be empty');
        }

        try {
            $predicted = $this->forwardPass($input);
            $loss = $this->fusedOutput ? $this->lossFromLastForward($expected)
                : $this->lossFunction->calculate($predicted, $expected);
            $this->backwardPass($predicted, $expected);
            $this->lossHistory[] = $loss;

            return $loss;
        } catch (NetworkException $e) {
            throw TrainingException::convergenceError(
                $this->currentEpoch,
                isset($loss) ? $loss : INF,
                "Training failed: " . $e->getMessage()
            );
        } catch (ComputationException $e) {
            throw TrainingException::convergenceError(
                $this->currentEpoch,
                isset($loss) ? $loss : INF,
                "Computation error during training: " . $e->getMessage()
            );
        } catch (\Exception $e) {
            throw TrainingException::invalidTrainingData(
                "Training step failed: " . $e->getMessage(),
                ['input' => $input, 'expected' => $expected]
            );
        }
    }

    /**
     * Validate the full dataset before training. Average the last partial batch by its actual size.
     *
     * @param array<array{list<int|float>, list<int|float>}> $trainingData Dense input and target pairs.
     * @param int $epochs Maximum epochs (1–10000).
     * @param float|null $targetLoss Stop when the mean epoch loss reaches this threshold.
     * @param int $batchSize Positive number of samples per update.
     * @return list<int> Mean loss per completed epoch.
     * @throws TrainingException For invalid data or failed training.
     * @throws ValidationException For invalid training parameters.
     */
    public function trainBatch(array $trainingData, int $epochs, ?float $targetLoss = null, int $batchSize = 1): array
    {
        return $this->runBatch($trainingData, $epochs, $targetLoss, $batchSize, false);
    }

    /** @param array<array{SparseVector, list<float|int>}> $trainingData */
    public function trainSparseBatch(array $trainingData, int $epochs, ?float $targetLoss = null, int $batchSize = 1): array
    {
        $this->checkSparseOptimizer();
        return $this->runBatch($trainingData, $epochs, $targetLoss, $batchSize, true);
    }

    private static function averageGradients(array &$row, int $count): void
    {
        if (array_is_list($row)) {
            for ($i = 0, $n = count($row); $i < $n; ++$i) {
                $row[$i] = rounded_div($row[$i], $count);
            }
            return;
        }
        foreach ($row as $i => $g) {
            $row[$i] = rounded_div($g, $count);
        }
    }

    private function commitBatch(array &$weights, array $biases, int $count, bool $sparse, bool $single): void
    {
        $this->forwardCacheValid = false;
        if ($sparse) {
            $this->checkSparseOptimizer();
        }
        $optimizer = $this->optimizer;
        $undo = [];
        if ($optimizer instanceof CheckpointableOptimizer) {
            $undo[] = $optimizer->optimizerRollback();
        }
        try {
            for ($l = 0; $l < $this->network->GetNrLayers(); ++$l) {
                $layer = $this->network->GetLayer($l);
                $indexed = $sparse && $l === 0;
                for ($c = 0; $c < $layer->GetSize(); ++$c) {
                    $row = &$weights[$l][$c];
                    $db = $biases[$l][$c];
                    if (!$single) {
                        self::averageGradients($row, $count);
                        $db = rounded_div($db, $count);
                        $this->applyGradientClipping($row, $db);
                    }
                    $cell = $layer->GetCell($c);
                    $undo[] = $cell->parameterRollback($indexed ? $row : null);
                    if ($indexed) {
                        $optimizer->updateSparse($cell, $row, $db, $this->learningRate);
                    } else {
                        $optimizer->updateWithBias($cell, $row, $db, $this->learningRate);
                    }
                    unset($row);
                }
            }
        } catch (\Throwable $error) {
            while ($restore = array_pop($undo)) {
                $restore();
            }
            throw $error;
        }
    }

    private function runBatch(array $trainingData, int $epochs, ?float $targetLoss, int $batchSize, bool $sparse): array
    {
        if (empty($trainingData)) {
            throw TrainingException::invalidTrainingData('training data cannot be empty');
        }

        if ($epochs <= 0 || $epochs > 10000) {
            throw ValidationException::outOfRange('epochs', $epochs, 1, 10000);
        }

        if ($batchSize <= 0) {
            throw ValidationException::invalidValue('batchSize', $batchSize, 'positive integer >= 1');
        }

        if ($targetLoss !== null && (!is_finite($targetLoss) || $targetLoss < 0)) {
            throw ValidationException::invalidValue(
                'targetLoss',
                $targetLoss,
                'finite non-negative number or null'
            );
        }

        $this->validateTrainingData($trainingData, $sparse);

        return $this->trainEpochs($trainingData, $epochs, $targetLoss, $batchSize, $sparse);
    }

    private function trainEpochs(array $trainingData, int $epochs, ?float $targetLoss, int $batchSize, bool $sparse): array
    {
        $epochLosses = [];
        $this->checkOptimizer();
        $accumulatedGradients = $accumulatedBiases = [];
        $dataSize = count($trainingData);

        try {
            for ($epoch = 0; $epoch < $epochs; $epoch++) {
                $this->currentEpoch = $epoch;

                // Adjust learning rate via schedule at the start of epoch
                $lastLoss = empty($epochLosses) ? null : end($epochLosses);
                $this->learningRate = $this->lrSchedule->getLearningRate($epoch, $this->initialLearningRate, $lastLoss);

                $epochTotalLoss = 0;
                $exampleCount = 0;

                if ($batchSize <= 1 && !$sparse) {
                    // Online stochastic gradient descent (update per example)
                    foreach ($trainingData as $index => $example) {
                        try {
                            $input = $example[0];
                            $expected = $example[1];

                            $loss = $this->trainSingle($input, $expected);
                            $epochTotalLoss += $loss;
                            $exampleCount++;

                        } catch (\Exception $e) {
                            throw TrainingException::convergenceError(
                                $epoch,
                                $epochTotalLoss / max(1, $exampleCount),
                                "Failed to train on example {$index}: " . $e->getMessage()
                            );
                        }
                    }
                } else {
                    $batchCount = 0;
                    foreach ($trainingData as [$input, $expected]) {
                        if ($sparse) {
                            $loss = $this->sparseSample($input, $expected, $accumulatedGradients,
                                $accumulatedBiases, $batchCount > 0);
                            $epochTotalLoss += $loss;
                        } else {
                            $predicted = $this->forwardPass($input);
                            $epochTotalLoss += $this->lossFromLastForward($expected);
                            $this->writeGradientsFromCache($predicted, $expected, $accumulatedGradients,
                                $accumulatedBiases, $batchCount > 0);
                        }
                        ++$exampleCount;
                        ++$batchCount;

                        // Flush a full batch or the final partial batch exactly once.
                        if ($batchCount < $batchSize && $exampleCount < $dataSize) {
                            continue;
                        }

                        // Apply averaged gradients for the mini-batch
                        $this->commitBatch($accumulatedGradients, $accumulatedBiases, $batchCount,
                            $sparse, $batchSize === 1);
                        if ($batchSize === 1) {
                            $this->lossHistory[] = $loss;
                        }
                        if ($sparse) {
                            unset($accumulatedGradients[0]);
                        }
                        $batchCount = 0;
                    }
                }

                $avgLoss = byte(rounded_div($epochTotalLoss, $exampleCount));
                $epochLosses[] = $avgLoss;

                if ($targetLoss !== null && $avgLoss <= $targetLoss) {
                    break;
                }

            }

            return $epochLosses;

        } catch (TrainingException $e) {
            throw $e;
        } catch (\Exception $e) {
            throw TrainingException::invalidTrainingData(
                "Batch training failed: " . $e->getMessage(),
                ['epochs' => $epochs, 'data_size' => count($trainingData)]
            );
        }
    }

    /** Best-effort cleanup after failure. Never mask the original exception. */
    private function clearNetworkCache(): void
    {
        try {
            $numLayers = $this->network->GetNrLayers();

            for ($layerIndex = 0; $layerIndex < $numLayers; $layerIndex++) {
                $layer = $this->network->GetLayer($layerIndex);
                $numCells = $layer->GetSize();

                for ($cellIndex = 0; $cellIndex < $numCells; $cellIndex++) {
                    try {
                        $layer->GetCell($cellIndex)->clearCache();
                    } catch (\Throwable) {
                        // A custom cell may fail to clear. Continue with the other cells.
                    }
                }
            }
        } catch (\Throwable) {
            // Even if the network cannot be traversed, backwardPass stays blocked.
        }
    }
}
