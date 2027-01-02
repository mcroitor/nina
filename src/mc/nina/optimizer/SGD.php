<?php

namespace mc\nina\optimizer;

use mc\nina\Cell;
use mc\nina\exception\ValidationException;

/**
 * Stochastic Gradient Descent (SGD) optimizer.
 * 
 * Supports standard SGD, classical momentum, Nesterov accelerated gradient,
 * and L1/L2 regularization (weight decay).
 * 
 * @package mc\nina\optimizer
 * @author Mihail Croitor
 */
class SGD extends AbstractOptimizer implements CheckpointableOptimizer
{
    use ParameterUpdates;
    private float $momentum;
    private bool $nesterov;

    /**
     * @param float $momentum Momentum factor (0 <= momentum < 1, default 0.0)
     * @param bool $nesterov Enables Nesterov momentum (default false)
     * @param float $weightDecay L2 regularization factor (default 0.0)
     * @param float $l1 L1 regularization factor (default 0.0)
     */
    public function __construct(
        float $momentum = 0.0,
        bool $nesterov = false,
        float $weightDecay = 0.0,
        float $l1 = 0.0
    ) {
        parent::__construct($weightDecay, $l1);
        $this->setMomentum($momentum);
        $this->nesterov = $nesterov;
    }

    public function getName(): string
    {
        return 'sgd';
    }

    public function setMomentum(float $momentum): void
    {
        if ($momentum < 0.0 || $momentum >= 1.0 || !is_finite($momentum)) {
            throw ValidationException::invalidValue('momentum', $momentum, 'float in [0, 1)');
        }
        $this->momentum = $momentum;
    }

    public function getMomentum(): float
    {
        return $this->momentum;
    }

    public function isNesterov(): bool
    {
        return $this->nesterov;
    }

    public function setNesterov(bool $nesterov): void
    {
        $this->nesterov = $nesterov;
    }

    private function calculateDeltas(array $gradients, float $rate, int $biasIndex, bool $regularize, array &$state, int $scale): array
    {
        $deltas = [];
        foreach ($gradients as $i => $g) {
            $g /= $regularize && $i !== $biasIndex ? \mc\FIXED_ONE : $scale;
            if ($this->momentum > 0.0) {
                $v = $this->momentum * ($state['velocity'][$i] ?? 0.0) + $g;
                $state['velocity'][$i] = $v;
                $step = $this->nesterov ? $this->momentum * $v + $g : $v;
            } else {
                $step = $g;
            }

            $deltas[] = -$rate * $step;
        }
        return $deltas;
    }

    /** @internal Plain SGD only; sparse training validates the optimizer configuration. */
    public function updateSparse(Cell $cell, array $row, int $db, float $rate, int $gradientScale = 1): void
    {
        $this->validateLearningRate($rate);
        if ($gradientScale < 1) {
            throw ValidationException::invalidValue('gradientScale', $gradientScale, 'positive integer');
        }
        $steps = [];
        foreach ($row as $i => $g) {
            if (!is_int($i) || $i < 0 || $i >= $cell->GetSize() || !is_int($g)) {
                throw new \InvalidArgumentException('Invalid sparse gradient');
            }
            $steps[$i] = -$rate * ($g / $gradientScale);
        }
        $steps[$cell->GetSize()] = -$rate * ($db / $gradientScale);
        $this->commitDeltas($cell, $steps, $this->states[$cell] ?? [], true);
    }
}
