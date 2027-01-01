<?php
declare(strict_types=1);

namespace mc\nina\optimizer;

use mc\nina\Cell;
use mc\nina\exception\ValidationException;

/** Shared dispatch. The last optimizer slot is private state, never part of DNA. */
trait ParameterUpdates
{
    public function update(Cell $cell, array $gradients, float $learningRate): void
    {
        $this->updateWithBias($cell, $gradients, 0, $learningRate);
    }

    public function updateWithBias(Cell $cell, array $gradients, int $biasGradient, float $learningRate): void
    {
        $prepared = $this->prepareGradients($cell, $gradients, $learningRate);
        $prepared[] = \mc\signed_byte($biasGradient);
        $this->stepParameters($cell, $prepared, $learningRate);
    }

    /** Decode the entire row before advancing any optimizer state. */
    private function prepareGradients(Cell $cell, array $gradients, float $learningRate): array
    {
        $this->validateLearningRate($learningRate);
        $dna = $cell->GetDna();
        if (count($gradients) !== count($dna)) {
            throw ValidationException::invalidArraySize('gradients', count($gradients), count($dna));
        }
        if (!array_is_list($gradients) || !array_is_list($dna)) {
            throw ValidationException::invalidValue('gradients or DNA', 'non-list', 'dense list');
        }
        $regularize = $this->weightDecay > 0 || $this->l1 > 0;
        $prepared = [];
        foreach ($gradients as $i => $gradient) {
            if (!is_numeric($gradient)) {
                throw ValidationException::invalidValue("gradients[$i]", get_debug_type($gradient), 'numeric');
            }
            // Unary plus converts numeric strings while preserving integer precision.
            $g = \mc\signed_byte(is_int($gradient) ? $gradient : \mc\byte(+$gradient));
            $prepared[] = $regularize ? $this->applyRegularization($g, $dna[$i]) : $g;
        }
        return $prepared;
    }

    private function commitDeltas(Cell $cell, array $deltas): void
    {
        $bias = \mc\adjust_weight($cell->getBias(), array_pop($deltas));
        $cell->applyDeltas($deltas);
        $cell->setBias($bias);
    }
}
