<?php
declare(strict_types=1);

namespace mc\nina\optimizer;

use mc\nina\Cell;
use mc\nina\exception\ValidationException;

/** Shared dispatch. The last optimizer slot is private state, never part of DNA. */
trait ParameterUpdates
{
    /** Per-cell moments, clocks and signed Q16 step remainders. Values are arrays of scalars. */
    private ?\WeakMap $states = null;

    public function optimizerRollback(): \Closure
    {
        $before = $this->states === null ? null : clone $this->states;
        return function () use ($before): void {
            $this->states = $before;
        };
    }

    public function reset(): void
    {
        $this->states = null;
    }

    public function __clone()
    {
        if ($this->states !== null) {
            $this->states = clone $this->states;
        }
    }

    public function update(Cell $cell, array $gradients, float $learningRate): void
    {
        $this->stepParameters($cell, $gradients, null, $learningRate);
    }

    public function updateWithBias(Cell $cell, array $gradients, int $biasGradient, float $learningRate,
        int $gradientScale = 1): void
    {
        $this->stepParameters($cell, $gradients, $biasGradient, $learningRate, $gradientScale);
    }

    private function stepParameters(Cell $cell, array $gradients, ?int $biasGradient, float $rate, int $scale = 1): void
    {
        if ($scale < 1) {
            throw ValidationException::invalidValue('gradientScale', $scale, 'positive integer');
        }
        $regularize = $this->weightDecay > 0 || $this->l1 > 0;
        $prepared = $this->prepareGradients($cell, $gradients, $rate, $regularize, $scale);
        $biasIndex = count($prepared);
        if ($biasGradient !== null) {
            $prepared[] = $biasGradient;
        }
        // Only publish a new row once the entire update succeeds. Never modify a WeakMap row by reference.
        $state = $this->states[$cell] ?? [];
        $deltas = $this->calculateDeltas($prepared, $rate, $biasIndex, $regularize, $state, $scale);
        $this->commitDeltas($cell, $deltas, $state);
    }

    /** Decode the entire row before advancing any optimizer state. */
    private function prepareGradients(Cell $cell, array $gradients, float $learningRate, bool $regularize, int $scale): array
    {
        $this->validateLearningRate($learningRate);
        $dna = $cell->GetDna();
        if (count($gradients) !== count($dna)) {
            throw ValidationException::invalidArraySize('gradients', count($gradients), count($dna));
        }
        if (!array_is_list($gradients) || !array_is_list($dna)) {
            throw ValidationException::invalidValue('gradients or DNA', 'non-list', 'dense list');
        }
        $zero = $cell->zeroPoint();
        $prepared = [];
        foreach ($gradients as $i => $gradient) {
            if (!is_numeric($gradient)) {
                throw ValidationException::invalidValue("gradients[$i]", get_debug_type($gradient), 'numeric');
            }
            // Unary plus converts numeric strings while preserving integer precision.
            $g = \mc\gradient(+$gradient);
            $prepared[] = $regularize ? $this->applyRegularization($g, $dna[$i] - $zero, $scale) : $g;
        }
        return $prepared;
    }

    private function commitDeltas(Cell $cell, array $deltas, array $state, bool $sparse = false): void
    {
        $rest = $state['rest'] ?? [];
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
        $state['rest'] = $rest;
        $this->states ??= new \WeakMap();
        $this->states[$cell] = $state;
    }
}
