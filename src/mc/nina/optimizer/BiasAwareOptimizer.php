<?php
declare(strict_types=1);

namespace mc\nina\optimizer;

use mc\nina\Cell;

interface BiasAwareOptimizer extends Optimizer
{
    public function updateWithBias(Cell $cell, array $gradients, float $biasGradient, float $learningRate): void;
}
