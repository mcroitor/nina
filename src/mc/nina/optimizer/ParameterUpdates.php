<?php
declare(strict_types=1);

namespace mc\nina\optimizer;

use mc\nina\Cell;
use mc\nina\exception\{ComputationException, NetworkException};

/** Shared dispatch. The last optimizer slot is private state, never part of DNA. */
trait ParameterUpdates
{
    public function update(Cell $cell, array $gradients, float $learningRate): void
    {
        if ($cell->getBias() !== null) {
            throw NetworkException::incompatibleOperation('update', 'Use updateWithBias for this cell');
        }
        $this->stepParameters($cell, $gradients, null, $learningRate);
    }

    public function updateWithBias(Cell $cell, array $gradients, float $biasGradient, float $learningRate): void
    {
        if ($cell->getBias() === null) {
            throw NetworkException::incompatibleOperation('updateWithBias', 'Bias disabled');
        }
        if (!is_finite($biasGradient)) {
            throw ComputationException::invalidNumericalValue($biasGradient, 'bias gradient');
        }
        $this->stepParameters($cell, $gradients, $biasGradient, $learningRate);
    }

    private function commitDeltas(Cell $cell, array $deltas): void
    {
        $bias = $cell->getBias();
        if ($bias === null) {
            $cell->applyDeltas($deltas);
            return;
        }
        $bias += array_pop($deltas);
        if (!is_finite($bias)) {
            throw ComputationException::invalidNumericalValue($bias, 'updated bias');
        }
        $cell->applyDeltas($deltas);
        $cell->setBias($bias);
    }
}
