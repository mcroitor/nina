<?php

namespace mc\nina\optimizer;

use mc\nina\Cell;
use mc\nina\exception\ValidationException;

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
 */
class Adam extends AbstractOptimizer implements CheckpointableOptimizer
{
    use ParameterUpdates;
    private float $beta1;
    private float $beta2;
    private float $epsilon;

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

    private function calculateDeltas(array $gradients, float $rate, int $biasIndex, bool $regularize, array &$state, int $scale): array
    {
        $t = $state['t'] = ($state['t'] ?? 0) + 1;
        $beta1 = $this->beta1;
        $beta2 = $this->beta2;
        $oneMinusBeta1 = 1.0 - $beta1;
        $oneMinusBeta2 = 1.0 - $beta2;
        $epsilon = $this->epsilon;
        $biasCorrection1 = 1.0 - pow($beta1, $t);
        $biasCorrection2 = 1.0 - pow($beta2, $t);

        $deltas = [];
        foreach ($gradients as $i => $g) {
            if ($i === $biasIndex) {
                // Weight-only calls leave the bias moments and their clock frozen.
                $biasTime = $state['biasTime'] = ($state['biasTime'] ?? 0) + 1;
                if ($biasTime !== $t) {
                    $biasCorrection1 = 1.0 - pow($beta1, $biasTime);
                    $biasCorrection2 = 1.0 - pow($beta2, $biasTime);
                }
            }
            $g /= $regularize && $i !== $biasIndex ? \mc\FIXED_ONE : $scale;
            $m = $state['m'][$i] = $beta1 * ($state['m'][$i] ?? 0.0) + $oneMinusBeta1 * $g;
            $v = $state['v'][$i] = $beta2 * ($state['v'][$i] ?? 0.0) + $oneMinusBeta2 * ($g * $g);
            $deltas[] = -$rate * ($m / $biasCorrection1) / (sqrt($v / $biasCorrection2) + $epsilon);
        }
        return $deltas;
    }
}
