<?php
declare(strict_types=1);

namespace mc\nina\optimizer;

use mc\nina\Cell;

interface BiasAwareOptimizer extends Optimizer
{
    /** Divide both weight and bias gradients by gradientScale before computing moments. */
    public function updateWithBias(Cell $cell, array $gradients, int $biasGradient, float $learningRate,
        int $gradientScale = 1): void;
}
