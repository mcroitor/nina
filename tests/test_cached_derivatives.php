<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

foreach ([new Sigmoid(), new Tanh(), new ReLU(), new class extends Sigmoid {
    public function derivative(int $x): int { return ($x + 7) & 255; }
}] as $activation) {
    foreach ([-1000, -501, -500, -499, -10, -1, 0, 1, 10, 499, 500, 501, 1000] as $x) {
        $cell = Cell::fromSignedWeights('D', [($x <=> 0) * 10, $x <=> 0], $activation);
        $cell->ForwardPass([intdiv(abs($x), 10), abs($x) % 10]);
        if ($cell->getLastWeightedSum() !== $x || $cell->getActivationDerivative() !== $activation->derivative($x)) {
            throw new RuntimeException("Derivative mismatch at $x");
        }
    }
    $cell->clearCache();
    try {
        $cell->getActivationDerivative();
        throw new RuntimeException('Cleared cache accepted');
    } catch (mc\nina\exception\NetworkException $e) {
    }
}
echo "Cached derivatives OK\n";
