<?php

namespace mc\nina\optimizer;

use mc\nina\Cell;
use mc\nina\exception\ValidationException;
use mc\nina\exception\ComputationException;

/**
 * Adam (Adaptive Moment Estimation) optimizer.
 * 
 * Computes individual adaptive learning rates for different parameters
 * from estimates of first and second moments of the gradients.
 * 
 * Reference: Kingma & Ba, 2014 - "Adam: A Method for Stochastic Optimization"
 * 
 * @package mc\nina\optimizer
 * @author Mihail Croitor
 * @version 1.0.0
 */
class Adam extends AbstractOptimizer implements BiasAwareOptimizer
{
    use ParameterUpdates;
    private float $beta1;
    private float $beta2;
    private float $epsilon;

    private \WeakMap $m;
    private \WeakMap $v;
    private \WeakMap $t;

    /**
     * @param float $beta1 Exponential decay rate for first moment (default 0.9)
     * @param float $beta2 Exponential decay rate for second moment (default 0.999)
     * @param float $epsilon Small constant for numerical stability (default 1e-8)
     * @param float $weightDecay L2 regularization factor (default 0.0)
     * @param float $l1 L1 regularization factor (default 0.0)
     */
    public function __construct(
        float $beta1 = 0.9,
        float $beta2 = 0.999,
        float $epsilon = 1e-8,
        float $weightDecay = 0.0,
        float $l1 = 0.0
    ) {
        parent::__construct($weightDecay, $l1);
        $this->m = new \WeakMap();
        $this->v = new \WeakMap();
        $this->t = new \WeakMap();
        $this->setBeta1($beta1);
        $this->setBeta2($beta2);
        $this->setEpsilon($epsilon);
    }

    public function getName(): string
    {
        return 'adam';
    }

    public function setBeta1(float $beta1): void
    {
        if ($beta1 <= 0.0 || $beta1 >= 1.0 || !is_finite($beta1)) {
            throw ValidationException::invalidValue('beta1', $beta1, 'float in (0, 1)');
        }
        $this->beta1 = $beta1;
    }

    public function getBeta1(): float
    {
        return $this->beta1;
    }

    public function setBeta2(float $beta2): void
    {
        if ($beta2 <= 0.0 || $beta2 >= 1.0 || !is_finite($beta2)) {
            throw ValidationException::invalidValue('beta2', $beta2, 'float in (0, 1)');
        }
        $this->beta2 = $beta2;
    }

    public function getBeta2(): float
    {
        return $this->beta2;
    }

    public function setEpsilon(float $epsilon): void
    {
        if ($epsilon <= 0.0 || !is_finite($epsilon)) {
            throw ValidationException::invalidValue('epsilon', $epsilon, 'positive float');
        }
        $this->epsilon = $epsilon;
    }

    public function getEpsilon(): float
    {
        return $this->epsilon;
    }

    private function stepParameters(Cell $cell, array $gradients, ?float $db, float $learningRate): void
    {
        $this->validateLearningRate($learningRate);

        $size = $cell->GetSize();

        if (count($gradients) !== $size) {
            throw ValidationException::invalidArraySize('gradients', count($gradients), $size);
        }

        $cellKey = $cell;
        $width = $size;
        $size += (int)($db !== null);

        // Initialize state for new cell
        if (!isset($this->t[$cellKey])) {
            $this->t[$cellKey] = 0;
            $this->m[$cellKey] = array_fill(0, $size, 0.0);
            $this->v[$cellKey] = array_fill(0, $size, 0.0);
        }

        $t = ++$this->t[$cellKey];
        $beta1 = $this->beta1;
        $beta2 = $this->beta2;
        $oneMinusBeta1 = 1.0 - $beta1;
        $oneMinusBeta2 = 1.0 - $beta2;
        $epsilon = $this->epsilon;
        $biasCorrection1 = 1.0 - pow($beta1, $t);
        $biasCorrection2 = 1.0 - pow($beta2, $t);
        $dna = ($this->weightDecay > 0.0 || $this->l1 > 0.0) ? $cell->GetDna() : null;

        // Keep the hash slots, but give the loop sole ownership of both rows.
        // PHP would retain a reference wrapper per row even after unset($m, $v).
        $m = $this->m[$cellKey];
        $v = $this->v[$cellKey];
        $this->m[$cellKey] = [];
        $this->v[$cellKey] = [];
        try {
            $deltas = [];
            for ($i = 0; $i < $size; $i++) {
                $gradient = $i === $width ? $db : $gradients[$i];
                if (!is_numeric($gradient)) {
                    throw ValidationException::invalidValue("gradients[{$i}]", $gradients[$i], 'numeric');
                }
                $g = (float)$gradient;
                if (!is_finite($g)) {
                    throw ComputationException::invalidNumericalValue($g, "gradient at index {$i}");
                }

                if ($dna !== null && $i < $width) {
                    $g = $this->applyRegularization($g, $dna[$i]);
                }

                $m[$i] = $beta1 * $m[$i] + $oneMinusBeta1 * $g;
                $v[$i] = $beta2 * $v[$i] + $oneMinusBeta2 * ($g * $g);
                $mHat = $m[$i] / $biasCorrection1;
                $vHat = $v[$i] / $biasCorrection2;

                $step = $learningRate * $mHat / (sqrt($vHat) + $epsilon);
                $deltas[] = -$step;
            }
        } finally {
            $this->m[$cellKey] = $m;
            $this->v[$cellKey] = $v;
        }

        unset($dna); // Release the read snapshot before writing to the cell.
        $this->commitDeltas($cell, $deltas);
    }

    public function reset(): void
    {
        $this->m = new \WeakMap();
        $this->v = new \WeakMap();
        $this->t = new \WeakMap();
    }

    public function __clone()
    {
        $this->m = clone $this->m;
        $this->v = clone $this->v;
        $this->t = clone $this->t;
    }
}
