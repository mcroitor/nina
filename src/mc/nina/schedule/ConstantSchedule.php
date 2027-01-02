<?php

namespace mc\nina\schedule;

/**
 * Constant learning rate schedule.
 * 
 * Returns the base learning rate unchanged.
 * 
 * @package mc\nina\schedule
 * @author Mihail Croitor
 */
class ConstantSchedule implements LearningRateSchedule
{
    public function getLearningRate(int $epoch, float $baseLearningRate, ?float $currentLoss = null): float
    {
        return $baseLearningRate;
    }

    public function reset(): void
    {
    }
}
