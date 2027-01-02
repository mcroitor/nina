<?php
declare(strict_types=1);

namespace mc\nina\optimizer;

use mc\nina\Cell;
use mc\nina\exception\ValidationException;

/** Shared dispatch. The last optimizer slot is private state, never part of DNA. */
trait ParameterUpdates
{
    /** Signed Q16 fractions keyed by cell and coordinate. Never serialized with the model. */
    private ?\WeakMap $remainders = null;

    public function update(Cell $cell, array $gradients, float $learningRate): void
    {
        $this->stepParameters($cell, $this->prepareGradients($cell, $gradients, $learningRate), $learningRate);
    }

    public function updateWithBias(Cell $cell, array $gradients, int $biasGradient, float $learningRate): void
    {
        $prepared = $this->prepareGradients($cell, $gradients, $learningRate);
        $prepared[] = $biasGradient;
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
            $g = \mc\gradient(+$gradient);
            $prepared[] = $regularize ? $this->applyRegularization($g, $dna[$i]) : $g;
        }
        return $prepared;
    }

    private function commitDeltas(Cell $cell, array $deltas, bool $sparse = false): void
    {
        $this->remainders ??= new \WeakMap();
        $rest = $this->remainders[$cell] ?? [];
        $last = $cell->GetSize();
        $steps = [];
        foreach ($deltas as $i => $delta) {
            if (!is_finite($delta)) {
                throw \mc\nina\exception\ComputationException::invalidNumericalValue($delta, 'optimizer step');
            }
            $weight = $i === $last ? $cell->getBias() : $cell->GetValue($i);
            $fixed = (int) round(max(-256, min(256, $delta)) * \mc\FIXED_ONE);
            if ($fixed === 0) {
                $steps[$i] = 0;
                continue;
            }
            $total = ($rest[$i] ?? 0) + $fixed;
            $step = \mc\rounded_div($total, \mc\FIXED_ONE);
            $fraction = $total - $step * \mc\FIXED_ONE;
            $next = $weight + $step;
            if (!$fraction || $next < 0 || $next > \mc\MAX_WEIGHT
                || ($next === 0 && $fraction < 0) || ($next === \mc\MAX_WEIGHT && $fraction > 0)) {
                unset($rest[$i]);
            } else {
                $rest[$i] = $fraction;
            }
            $steps[$i] = $step;
        }
        $joint = isset($steps[$last]);
        $biasStep = $steps[$last] ?? 0;
        unset($steps[$last]);
        if ($sparse) {
            $cell->applySparseSgd(array_map(static fn(int $s) => -$s, $steps), -$biasStep, 1);
        } else {
            $cell->applyDeltas($steps);
            if ($joint) $cell->setBias($cell->getBias() + $biasStep);
        }
        $this->remainders[$cell] = $rest;
    }
}
