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
 * @version 1.0.0
 */
class SGD extends AbstractOptimizer implements BiasAwareOptimizer
{
    use ParameterUpdates;
    private float $momentum;
    private bool $nesterov;
    /** Velocity buffers keyed by cell identity. */
    private \WeakMap $velocities;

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
        $this->velocities = new \WeakMap();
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

    private function stepParameters(Cell $cell, array $gradients, float $learningRate): void
    {
        $cellKey = $cell;
        $size = $cell->GetSize() + 1;
        if ($this->momentum > 0.0 && !isset($this->velocities[$cellKey])) {
            $this->velocities[$cellKey] = array_fill(0, $size, 0.0);
        }

        $deltas = [];
        foreach ($gradients as $i => $g) {
            if ($this->momentum > 0.0) {
                // v = momentum * v + g
                $this->velocities[$cellKey][$i] = $this->momentum * $this->velocities[$cellKey][$i] + $g;
                if ($this->nesterov) {
                    $step = $this->momentum * $this->velocities[$cellKey][$i] + $g;
                } else {
                    $step = $this->velocities[$cellKey][$i];
                }
            } else {
                $step = $g;
            }

            // Weight delta: -learningRate * step
            $deltas[] = -$learningRate * $step;
        }

        $this->commitDeltas($cell, $deltas);
    }

    /** @internal Plain SGD only; sparse training validates the optimizer configuration. */
    public function updateSparse(Cell $cell, array $row, int $db, float $rate): void
    {
        $this->validateLearningRate($rate);
        $steps = [];
        foreach ($row as $i => $g) {
            if (!is_int($i) || $i < 0 || $i >= $cell->GetSize() || !is_int($g)) {
                throw new \InvalidArgumentException('Invalid sparse gradient');
            }
            $steps[$i] = -$rate * $g;
        }
        $steps[$cell->GetSize()] = -$rate * $db;
        $this->commitDeltas($cell, $steps, true);
    }

    public function reset(): void
    {
        $this->remainders = null;
        $this->velocities = new \WeakMap();
    }

    public function __clone()
    {
        if ($this->remainders) $this->remainders = clone $this->remainders;
        $this->velocities = clone $this->velocities;
    }
}
