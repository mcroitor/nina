<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\activation\{ReLU, Sigmoid, Softmax, Tanh};

// Independent continuous reference before quantization, with one byte of rounding tolerance.
foreach ([new ReLU(), new Sigmoid(), new Tanh(), new Softmax()] as $activation) {
    if ($activation->getRange() !== [0, 255] || $activation->getName() !== strtolower((new ReflectionClass($activation))->getShortName())) {
        throw new RuntimeException('Invalid activation metadata');
    }
    $last = 0;
    for ($x = 0; $x < 256; ++$x) {
        $z = ($x - 128) / 16;
        $s = 1 / (1 + exp(-$z));
        $t = tanh($z);
        [$y, $slope] = match ($activation::class) {
            ReLU::class => [$x, 1],
            Sigmoid::class => [255 * $s, 255 * $s * (1 - $s) / 16],
            Tanh::class => [255 * ($t + 1) / 2, 255 * (1 - $t * $t) / 32],
            Softmax::class => [255, 0],
        };
        $actual = $activation->activate($x);
        $derivative = $activation->derivative($x);
        if ($actual < $last || $actual > 255 || abs($actual - $y) > 1
            || $derivative < 0 || $derivative > 255 || abs($derivative - $slope) > 1) {
            throw new RuntimeException("{$activation->getName()} at $x: $actual, derivative $derivative");
        }
        $last = $actual;
    }
}

$relu = new ReLU();
foreach ([-1 => 0, 0 => 1, 255 => 1, 256 => 0] as $x => $slope) {
    if ($relu->derivative($x) !== $slope) {
        throw new RuntimeException("Wrong ReLU slope at $x");
    }
}
$softmax = new Softmax();
if ($softmax->activateVector([0, 0]) !== [128, 127]
    || $softmax->derivativeVector([0, 0]) !== [[4, -4], [-4, 4]]
    || $softmax->activateVector([]) !== []) {
    throw new RuntimeException('Softmax rounding or Jacobian');
}
foreach ([[255, 0], [1, 2, 3], array_fill(0, 300, 10)] as $input) {
    $p = $softmax->activateVector($input);
    if (array_sum($p) !== 255 || count($p) !== count($input) || min($p) < 0) {
        throw new RuntimeException('Softmax must preserve total mass');
    }
}
echo "PASS: 4 activations and derivatives across all 256 inputs; vector Softmax\n";
