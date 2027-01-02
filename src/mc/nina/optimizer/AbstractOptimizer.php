<?php

namespace mc\nina\optimizer;

require_once __DIR__ . '/BiasAwareOptimizer.php';
require_once __DIR__ . '/CheckpointableOptimizer.php';
require_once __DIR__ . '/ParameterUpdates.php';

use mc\nina\exception\ValidationException;
use mc\nina\exception\ComputationException;

/**
 * Base abstract class for neural network optimizers.
 * 
 * Provides common functionality for regularization (L1 / L2 weight decay)
 * and parameter validation across optimizer implementations.
 * 
 * @package mc\nina\optimizer
 * @author Mihail Croitor
 */
abstract class AbstractOptimizer implements Optimizer
{
    protected float $weightDecay = 0.0;
    protected float $l1 = 0.0;

    public function __construct(float $weightDecay = 0.0, float $l1 = 0.0)
    {
        $this->setWeightDecay($weightDecay);
        $this->setL1($l1);
    }

    public function setWeightDecay(float $weightDecay): void
    {
        if ($weightDecay < 0.0 || !is_finite($weightDecay)) {
            throw ValidationException::invalidValue('weightDecay', $weightDecay, 'non-negative finite float');
        }
        $this->weightDecay = $weightDecay;
    }

    public function getWeightDecay(): float
    {
        return $this->weightDecay;
    }

    public function setL1(float $l1): void
    {
        if ($l1 < 0.0 || !is_finite($l1)) {
            throw ValidationException::invalidValue('l1', $l1, 'non-negative finite float');
        }
        $this->l1 = $l1;
    }

    public function getL1(): float
    {
        return $this->l1;
    }

    /** Return a signed Q16 gradient. Only the penalty needs floating-point coefficients. */
    protected function applyRegularization(int $gradient, int $weight, int $scale = 1): int
    {
        $penalty = $this->weightDecay * $weight + $this->l1 * ($weight <=> 0);
        $fixed = \mc\rounded_div(\mc\wide_int($gradient * \mc\FIXED_ONE), $scale);
        return \mc\wide_int($fixed + \mc\gradient($penalty * \mc\FIXED_ONE));
    }

    /**
     * Validates learning rate value.
     * 
     * @param float $learningRate
     * 
     * @throws ComputationException
     */
    protected function validateLearningRate(float $learningRate): void
    {
        if (!is_finite($learningRate) || $learningRate <= 0.0) {
            throw ComputationException::invalidNumericalValue(
                $learningRate,
                'learning rate (must be positive and finite)'
            );
        }
    }
}
