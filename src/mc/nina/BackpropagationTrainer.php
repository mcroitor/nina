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
use mc\nina\loss\MeanSquaredError;
use mc\nina\vector\SparseVector;
use mc\nina\optimizer\Optimizer;
use mc\nina\optimizer\BiasAwareOptimizer;
use mc\nina\optimizer\SGD;
use function mc\byte;
use function mc\rounded_div;
use function mc\signed_byte;
use mc\nina\schedule\LearningRateSchedule;
use mc\nina\schedule\ConstantSchedule;

/**
 * Neural network trainer using backpropagation algorithm
 * 
 * Implements the backpropagation algorithm for training neural networks through
 * gradient descent. Unlike the genetic algorithm trainer, this trainer uses
 * mathematical gradient computation to optimize network weights.
 * 
 * ## Algorithm Overview
 * 
 * ### Forward Pass
 * 1. Input propagates through network layer by layer
 * 2. Each layer's activations and weighted sums are cached
 * 3. Final output is computed and cached
 * 
 * ### Backward Pass
 * 1. Compute loss between predicted and expected outputs
 * 2. Calculate output layer gradients using loss derivative
 * 3. Propagate gradients backward through hidden layers
 * 4. Update weights using computed gradients and learning rate
 * 
 * ### Training Process
 * - Multiple epochs with forward and backward passes
 * - Learning rate controls step size of weight updates
 * - Loss tracking enables convergence monitoring
 * - Early stopping available based on loss threshold
 * 
 * ## Mathematical Foundation
 * 
 * ### Gradient Computation
 * For layer l with weights W, the gradient is:
 * ∇W[l] = δ[l] × a[l-1]^T
 * 
 * Where δ[l] is the error signal:
 * - Output layer: δ[L] = ∇loss × σ'(z[L])
 * - Hidden layers: δ[l] = (W[l+1]^T × δ[l+1]) ⊙ σ'(z[l])
 * 
 * ### Weight Update Rule
 * Plain SGD: clamp(W + round(-α × signed_byte(gradient)), 0, 255).
 * The chain rule uses integer slope approximations and byte gradients.
 * 
 * @package mc\nina
 * @author Mihail Croitor
 * @version 1.0
 * @since 0.3.0
 * 
 * @example Basic training setup:
 * ```php
 * $network = new Network('demo', [new Layer('output', [new Cell('x', [2, 3], null, 1)])]);
 * $lossFunction = new MeanSquaredError();
 * $trainer = new BackpropagationTrainer($network, $lossFunction, 0.25);
 * 
 * // Train on single example
 * $input = [1, 0];
 * $expected = [5];
 * $trainer->trainSingle($input, $expected);
 * 
 * // Get updated network
 * $trainedNetwork = $trainer->getNetwork();
 * ```
 * 
 * @example Batch training with monitoring:
 * ```php
 * $trainer = new BackpropagationTrainer($network, new MeanSquaredError(), 0.01);
 * 
 * $trainingData = [
 *     [[1, 2], [9]],
 *     [[8, 3], [1]],
 *     [[5, 7], [6]]
 * ];
 * 
 * $losses = $trainer->trainBatch($trainingData, 100); // 100 epochs
 * echo "Final loss: " . end($losses) . "\n";
 * ```
 */
class BackpropagationTrainer
{
    /**
     * Neural network being trained
     * @var Network
     */
    private Network $network;

    /** Only a complete forward pass can supply inputs for a weight update. */
    private bool $forwardCacheValid = false;
    private array $cacheRevisions = [];
    private array $lastPrediction = [];
    private bool $fusedOutput = false;
    
    /**
     * Loss function for computing gradients
     * @var LossFunction
     */
    private LossFunction $lossFunction;
    
    /**
     * Learning rate for gradient descent
     * @var float
     */
    private float $learningRate;

    /**
     * Initial base learning rate
     * @var float
     */
    private float $initialLearningRate;

    /**
     * Weight optimizer (SGD, Adam, RMSprop)
     * @var Optimizer
     */
    private Optimizer $optimizer;

    /**
     * Learning rate decay schedule
     * @var LearningRateSchedule
     */
    private LearningRateSchedule $lrSchedule;
    
    /**
     * Training loss history
     * @var array<int>
     */
    private array $lossHistory = [];
    
    /**
     * Current epoch number
     * @var int
     */
    private int $currentEpoch = 0;

    /**
     * Maximum absolute value for gradient clipping by value
     * @var float|null
     */
    private ?float $clipValue = null;

    /**
     * Maximum Euclidean norm for gradient clipping by norm
     * @var float|null
     */
    private ?float $clipNorm = null;

    /**
     * Creates a new backpropagation trainer
     * 
     * @param Network $network Neural network to train
     * @param LossFunction $lossFunction Loss function for computing gradients
     * @param float $learningRate Learning rate in (0, 1]
     * @param Optimizer|null $optimizer Weight optimizer (defaults to SGD)
     * @param LearningRateSchedule|null $lrSchedule Learning rate schedule (defaults to ConstantSchedule)
     * 
     * @throws ValidationException If the rate is non-finite
     * @throws ComputationException If the rate is outside (0, 1]
     * 
     * @example
     * ```php
     * $network = Network::Create("test", 2, 5);
     * $trainer = new BackpropagationTrainer(
     *     $network,
     *     new MeanSquaredError(),
     *     0.001 // Learning rate
     * );
     * ```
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
        $this->lossHistory = [];
        $this->currentEpoch = 0;
    }

    /**
     * Returns the neural network being trained
     * 
     * @return Network Current network with updated weights
     * 
     * @example
     * ```php
     * $trainer = new BackpropagationTrainer($network, $loss, 0.01);
     * $trainer->trainSingle($input, $target);
     * $updatedNetwork = $trainer->getNetwork();
     * ```
     */
    public function getNetwork(): Network
    {
        return $this->network;
    }

    /**
     * Returns the neural network being trained (alias for getNetwork)
     * 
     * @return Network The neural network
     */
    public function getTrainedNetwork(): Network
    {
        return $this->network;
    }

    /**
     * Returns the loss function used for training
     * 
     * @return LossFunction Current loss function
     * 
     * @example
     * ```php
     * $lossFunction = $trainer->getLossFunction();
     * echo "Using loss: " . $lossFunction->getName() . "\n";
     * ```
     */
    public function getLossFunction(): LossFunction
    {
        return $this->lossFunction;
    }

    /**
     * Returns the current learning rate
     * 
     * @return float Current learning rate value
     * 
     * @example
     * ```php
     * $currentLR = $trainer->getLearningRate();
     * echo "Learning rate: {$currentLR}\n";
     * ```
     */
    public function getLearningRate(): float
    {
        return $this->learningRate;
    }

    /**
     * Sets a new learning rate
     * 
     * @param float $learningRate New base rate in (0, 1] for updates and schedules
     * 
     * @throws ComputationException If learning rate is invalid
     * 
     * @example
     * ```php
     * $trainer->setLearningRate(0.001); // Reduce learning rate
     * ```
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

    /**
     * Returns the optimizer used for weight updates
     * 
     * @return Optimizer
     */
    public function getOptimizer(): Optimizer
    {
        return $this->optimizer;
    }

    /**
     * Sets a new optimizer for weight updates
     * 
     * @param Optimizer $optimizer
     */
    public function setOptimizer(Optimizer $optimizer): void
    {
        $this->optimizer = $optimizer;
    }

    /**
     * Returns the learning rate schedule
     * 
     * @return LearningRateSchedule
     */
    public function getLearningRateSchedule(): LearningRateSchedule
    {
        return $this->lrSchedule;
    }

    /**
     * Sets a learning rate schedule
     * 
     * @param LearningRateSchedule $lrSchedule
     */
    public function setLearningRateSchedule(LearningRateSchedule $lrSchedule): void
    {
        $this->lrSchedule = $lrSchedule;
    }

    /**
     * Sets L2 weight decay regularization factor on current optimizer
     * 
     * @param float $weightDecay
     */
    public function setWeightDecay(float $weightDecay): void
    {
        $this->optimizer->setWeightDecay($weightDecay);
    }

    /**
     * Gets L2 weight decay regularization factor from current optimizer
     * 
     * @return float
     */
    public function getWeightDecay(): float
    {
        return $this->optimizer->getWeightDecay();
    }

    /**
     * Sets L1 regularization factor on current optimizer
     * 
     * @param float $l1
     */
    public function setL1Regularization(float $l1): void
    {
        $this->optimizer->setL1($l1);
    }

    /**
     * Gets L1 regularization factor from current optimizer
     * 
     * @return float
     */
    public function getL1Regularization(): float
    {
        return $this->optimizer->getL1();
    }

    /**
     * Resets optimizer and schedule states
     */
    public function resetOptimizer(): void
    {
        $this->optimizer->reset();
        $this->lrSchedule->reset();
    }

    /**
     * Sets maximum absolute value for gradient clipping (by value)
     * 
     * @param float|null $clipValue Positive number or null to disable
     */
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

    /**
     * Sets maximum Euclidean norm for gradient clipping (by norm)
     * 
     * @param float|null $clipNorm Positive number or null to disable
     */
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
     * Applies gradient clipping to weight gradients array
     * 
     * @param array<int> &$gradients
     */
    private function applyGradientClipping(array &$gradients, int &$db): void
    {
        if ($this->clipValue === null && $this->clipNorm === null) {
            return;
        }
        $limit = (int) min(128, $this->clipValue ?? 128);
        $db = max(-$limit, min($limit, signed_byte($db)));
        $sumSq = $db ** 2;
        foreach ($gradients as $i => $g) {
            $g = max(-$limit, min($limit, signed_byte($g)));
            $gradients[$i] = $g;
            $sumSq += $g * $g;
        }
        $norm = max(1, (int) ceil(sqrt($sumSq)));
        $bound = (int) min($norm, $this->clipNorm ?? $norm);
        foreach ($gradients as $i => $g) {
            $gradients[$i] = byte(intdiv($g * $bound, $norm));
        }
        $db = byte(intdiv($db * $bound, $norm));
    }

    /**
     * Returns the training loss history
     * 
     * @return array<int> Array of loss values from each training step
     * 
     * @example
     * ```php
     * $trainer->trainBatch($data, 50);
     * $losses = $trainer->getLossHistory();
     * echo "Loss decreased from " . $losses[0] . " to " . end($losses) . "\n";
     * ```
     */
    public function getLossHistory(): array
    {
        return $this->lossHistory;
    }

    /**
     * Returns the current epoch number
     * 
     * @return int Current epoch (starts from 0)
     * 
     * @example
     * ```php
     * echo "Currently at epoch: " . $trainer->getCurrentEpoch() . "\n";
     * ```
     */
    public function getCurrentEpoch(): int
    {
        return $this->currentEpoch;
    }

    /**
     * Clears the training history and resets epoch counter
     * 
     * @example
     * ```php
     * $trainer->clearHistory();
     * // Fresh start for new training session
     * ```
     */
    public function clearHistory(): void
    {
        $this->lossHistory = [];
        $this->currentEpoch = 0;
    }

    /**
     * Performs forward pass through the network with caching
     * 
     * Propagates input through all layers while caching intermediate
     * results needed for backpropagation. This includes weighted sums,
     * activations, and inputs for each layer.
     * 
     * @param array $input Input vector for the network
     * 
     * @return array Output vector from the final layer
     * 
     * @throws NetworkException If forward pass fails
     * @throws ValidationException If input is invalid
     * 
     * @example
     * ```php
     * $input = [1, 5, 8];
     * $output = $trainer->forwardPass($input);
     * // Network state is now cached for backward pass
     * ```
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
            
            // Get network layers
            $numLayers = $this->network->GetNrLayers();
            if ($numLayers === 0) {
                throw NetworkException::invalidArchitecture('network has no layers');
            }

            $currentInput = $input;
            
            // Process each layer with caching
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
     * Performs backward pass to compute and apply gradients
     * 
     * Implements the backpropagation algorithm to compute gradients for all
     * network weights and applies them using gradient descent. This includes:
     * 1. Computing output layer gradients from loss derivative
     * 2. Propagating gradients backward through hidden layers
     * 3. Updating all weights using computed gradients
     * 
     * @param array $predicted Network output from forward pass
     * @param array $expected Target output values
     * 
     * @throws NetworkException If backward pass fails
     * @throws ComputationException If gradient computation fails
     * @throws ValidationException If inputs are invalid
     * 
     * @example
     * ```php
     * $predicted = $trainer->forwardPass($input);
     * $trainer->backwardPass($predicted, $expected);
     * // Network weights are now updated
     * ```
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
            // Get network layers (we'll process them in reverse order)
            $numLayers = $this->network->GetNrLayers();
            
            if ($numLayers === 0) {
                throw NetworkException::invalidArchitecture('network has no layers');
            }

            // Compute loss gradient (derivative of loss w.r.t. predicted output)
            $lossGradient = $this->outputGradient($predicted, $expected);
            $this->forwardCacheValid = false;
            
            if (count($lossGradient) !== count($predicted)) {
                throw ComputationException::invalidNumericalValue(
                    count($lossGradient),
                    "Loss gradient size mismatch: got " . count($lossGradient) . 
                    ", expected " . count($predicted)
                );
            }

            // Start backward propagation from output layer
            $currentGradient = $lossGradient;
            
            // Process layers in reverse order (output to input)
            for ($layerIndex = $numLayers - 1; $layerIndex >= 0; $layerIndex--) {
                $layer = $this->network->GetLayer($layerIndex);
                $numCells = $layer->GetSize();
                
                if ($numCells === 0) {
                    throw NetworkException::invalidArchitecture("layer {$layerIndex} has no cells");
                }
                
                // Ensure gradient size matches layer size
                if (count($currentGradient) !== $numCells) {
                    throw ComputationException::invalidNumericalValue(
                        count($currentGradient),
                        "Gradient size mismatch for layer {$layerIndex}: got " . 
                        count($currentGradient) . ", expected " . $numCells
                    );
                }
                
                $nextGradient = null;
                
                $deltas = $this->layerDeltas($layer, $currentGradient, $layerIndex === $numLayers - 1);
                // Process each cell in the current layer
                for ($cellIndex = 0; $cellIndex < $numCells; $cellIndex++) {
                    try {
                        $cell = $layer->GetCell($cellIndex);
                        
                        $localGradient = $deltas[$cellIndex];
                        
                        // Get cached inputs for weight gradient computation
                        $cellInputs = $cell->getLastInputs();
                        
                        // Compute weight gradients: gradient = local_gradient * input
                        $weightGradients = [];
                        foreach ($cellInputs as $input) {
                            $weightGradients[] = byte($localGradient * $input);
                        }
                        $db = $localGradient;
                        $this->applyGradientClipping($weightGradients, $db);
                        
                        // For hidden layers, compute gradients for previous layer BEFORE updating weights
                        if ($layerIndex > 0) {
                            $cellWeights = $cell->GetDna();
                            
                            // Initialize next gradient array if needed
                            if ($nextGradient === null) {
                                $nextGradient = array_fill(0, count($cellWeights), 0);
                            }
                            
                            // Accumulate gradients for previous layer
                            // gradient[i] += weight[i] * local_gradient
                            for ($i = 0; $i < count($cellWeights); $i++) {
                                $nextGradient[$i] = byte($nextGradient[$i] + $cellWeights[$i] * $localGradient);
                            }
                            unset($cellWeights); // The optimizer can now update the weights in place.
                        }
                        
                        // Apply weight updates via optimizer
                        $this->applyUpdate($cell, $weightGradients, $db);
                        
                    } catch (\Exception $e) {
                        throw NetworkException::incompatibleOperation(
                            'cell backward pass',
                            "Failed backward pass for cell {$cellIndex} in layer {$layerIndex}: " . $e->getMessage()
                        );
                    }
                }
                
                // Move to previous layer
                $currentGradient = $nextGradient;
            }
            
        } catch (NetworkException $e) {
            throw $e;
        } catch (ComputationException $e) {
            throw $e;
        } catch (\Exception $e) {
            throw NetworkException::incompatibleOperation(
                'backward pass',
                "Backward pass failed: " . $e->getMessage()
            );
        }
    }

    /**
     * Computes gradients for all weights in the network without updating them.
     * Useful for gradient inspection, mini-batch accumulation, and verification.
     * 
     * @param array $input Input vector
     * @param array $expected Expected output vector
     * 
     * @return array<int, array<int, array<int>>> Gradients indexed by [layerIndex][cellIndex]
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
                $weights[0][$i] = new SparseVector($input->dimension(), $row);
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
            $loss = $this->fusedOutput ? $this->logitLoss($prediction, $expected)[0]
                : $this->lossFunction->calculate($prediction, $expected);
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

    private function applyUpdate(Cell $cell, array $weights, int $bias): void
    {
        $this->optimizer->updateWithBias($cell, $weights, $bias, $this->learningRate);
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
        return $this->fusedOutput
            ? $this->logitLoss($this->lastPrediction, $expected)[0]
            : $this->lossFunction->calculate($this->lastPrediction, $expected);
    }

    private function logitLoss(array $predicted, array $expected): array
    {
        $layer = $this->network->GetLayer($this->network->GetNrLayers() - 1);
        $logits = [];
        for ($i = 0; $i < $layer->GetSize(); ++$i) {
            $cell = $layer->GetCell($i);
            if (($predicted[$i] ?? null) !== $this->lastPrediction[$i]
                || $cell->getLastActivation() !== $this->lastPrediction[$i]) {
                throw NetworkException::incompatibleOperation('Softmax', 'Prediction differs from cache');
            }
            $logits[] = $cell->getLastWeightedSum();
        }
        return $this->lossFunction->fromLogits($logits, $predicted, $expected);
    }

    private function outputGradient(array $predicted, array $expected): array
    {
        return $this->fusedOutput ? $this->logitLoss($predicted, $expected)[1]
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
                $deltas[$i] = byte($gradient[$i] * $cell->getActivationDerivative());
            }
        }
        foreach ($group as $i => $p) {
            $delta = 0;
            if ($p !== 0) {
                foreach ($group as $j => $q) {
                    $delta = byte($delta + Softmax::coefficient($p, $q, $i === $j) * $gradient[$j]);
                }
            }
            $deltas[$i] = $delta;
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
        $clip = $this->clipValue !== null || $this->clipNorm !== null;

        for ($layerIndex = $numLayers - 1; $layerIndex >= 0; $layerIndex--) {
            $layer = $this->network->GetLayer($layerIndex);
            $numCells = $layer->GetSize();
            $nextGradient = null;

            $deltas = $this->layerDeltas($layer, $currentGradient, $layerIndex === $numLayers - 1);
            for ($cellIndex = 0; $cellIndex < $numCells; $cellIndex++) {
                $cell = $layer->GetCell($cellIndex);
                $localGradient = $deltas[$cellIndex];
                $db = $localGradient;
                if ($layerIndex === 0 && $sparse !== null) {
                    $sample = [];
                    foreach ($sparse->entries() as $i => $x) {
                        $sample[$i] = byte($localGradient * $x);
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
                            $row[$i] = ($row[$i] ?? 0) + signed_byte($g);
                        }
                        unset($row);
                        $biases[0][$cellIndex] += signed_byte($db);
                    }
                    continue;
                }
                $cellInputs = $cell->getLastInputs();

                $gradients[$layerIndex][$cellIndex] ??= array_fill(0, count($cellInputs), 0);
                $row = &$gradients[$layerIndex][$cellIndex];
                $w = 0;
                if (!$accumulate) {
                    foreach ($cellInputs as $val) {
                        $row[$w++] = byte($localGradient * $val);
                    }
                    if ($clip) {
                        $this->applyGradientClipping($row, $db);
                    }
                } elseif (!$clip) {
                    foreach ($cellInputs as $val) {
                        $row[$w++] += signed_byte($localGradient * $val);
                    }
                } else {
                    // Clipping applies to this cell's sample, never to the running sum.
                    $sample = [];
                    foreach ($cellInputs as $val) {
                        $sample[] = byte($localGradient * $val);
                    }
                    $this->applyGradientClipping($sample, $db);
                    foreach ($sample as $value) {
                        $row[$w++] += signed_byte($value);
                    }
                    unset($sample);
                }
                unset($row);
                if ($accumulate) {
                    $biases[$layerIndex][$cellIndex] += signed_byte($db);
                } else {
                    $biases[$layerIndex][$cellIndex] = $db;
                }

                if ($layerIndex > 0) {
                    $cellWeights = $cell->GetDna();
                    if ($nextGradient === null) {
                        $nextGradient = array_fill(0, count($cellWeights), 0);
                    }
                    for ($i = 0; $i < count($cellWeights); $i++) {
                        $nextGradient[$i] = byte($nextGradient[$i] + $cellWeights[$i] * $localGradient);
                    }
                }
            }
            $currentGradient = $nextGradient;
        }
    }

    /**
     * Trains the network on a single input-output example
     * 
     * Performs one complete training step including forward pass,
     * loss computation, backward pass, and weight updates.
     * 
     * @param array $input Input vector
     * @param array $expected Expected output vector
     * 
     * @return int Computed loss for this training example
     * 
     * @throws TrainingException If training step fails
     * 
     * @example
     * ```php
     * $input = [2, 8];
     * $expected = [1, 9];
     * $loss = $trainer->trainSingle($input, $expected);
     * echo "Training loss: {$loss}\n";
     * ```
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
            // Forward pass
            $predicted = $this->forwardPass($input);
            
            // Compute loss
            $loss = $this->fusedOutput ? $this->lossFromLastForward($expected)
                : $this->lossFunction->calculate($predicted, $expected);
            
            // Backward pass and weight updates
            $this->backwardPass($predicted, $expected);
            
            // Record loss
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
     * Trains the network on a batch of training examples
     * 
     * Performs multiple epochs of training on the provided dataset.
     * Each epoch processes all training examples once.
     * 
     * @param array $trainingData Pairs of dense input and target lists matching network widths
     * @param int $epochs Number of training epochs (1-10000)
     * @param float|null $targetLoss Optional finite, non-negative early stopping threshold
     * @param int $batchSize Size of mini-batch for gradient updates (1 = online SGD)
     * 
     * @return list<int> Rounded mean byte loss for each epoch
     * 
     * @throws TrainingException If batch training fails
     * @throws ValidationException If parameters are invalid
     * 
     * @example
     * ```php
     * $data = [
     *     [[0, 0], [0]],  // XOR training data
     *     [[0, 1], [1]],
     *     [[1, 0], [1]],
     *     [[1, 1], [0]]
     * ];
     * 
     * $epochLosses = $trainer->trainBatch($data, 1000, 0.01);
     * echo "Training completed. Final loss: " . end($epochLosses) . "\n";
     * ```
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
                $row[$i] = byte(rounded_div($row[$i], $count));
            }
            return;
        }
        foreach ($row as $i => $g) {
            $row[$i] = byte(rounded_div($g, $count));
        }
    }

    private function commitBatch(array &$weights, array $biases, int $count, bool $sparse, bool $single): void
    {
        $this->forwardCacheValid = false;
        if ($sparse) {
            $this->checkSparseOptimizer();
        }
        for ($l = 0; $l < $this->network->GetNrLayers(); ++$l) {
            $layer = $this->network->GetLayer($l);
            for ($c = 0; $c < $layer->GetSize(); ++$c) {
                $row = &$weights[$l][$c];
                $db = $biases[$l][$c];
                $indexed = $sparse && $l === 0;
                if (!$single) {
                    self::averageGradients($row, $count);
                    $db = byte(rounded_div($db, $count));
                    $this->applyGradientClipping($row, $db);
                }
                $cell = $layer->GetCell($c);
                if ($indexed) {
                    $cell->applySparseSgd($row, $db, $this->learningRate);
                } else {
                    $this->applyUpdate($cell, $row, $db);
                }
                unset($row);
            }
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
                        // Accumulate in a wider signed integer until division, including sample one.
                        if ($batchCount === 0 && $batchSize > 1) {
                            foreach ($accumulatedGradients as $l => $rows) {
                                foreach ($rows as $c => $row) {
                                    foreach ($row as $index => $value) {
                                        $accumulatedGradients[$l][$c][$index] = signed_byte($value);
                                    }
                                    $accumulatedBiases[$l][$c] = signed_byte($accumulatedBiases[$l][$c]);
                                }
                            }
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
                
                // Compute average loss for this epoch
                $avgLoss = byte(rounded_div($epochTotalLoss, $exampleCount));
                $epochLosses[] = $avgLoss;
                
                // Check for early stopping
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
