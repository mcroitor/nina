<?php
declare(strict_types=1);

require_once __DIR__ . '/../../src/autoload.php';

use mc\nina\Trainer;

function fibonacci(int $n): int
{
    $a = 0;
    $b = 1;
    for ($i = 0; $i < $n; ++$i) {
        [$a, $b] = [$b, $a + $b];
    }
    return $a;
}

// Piecewise linear approximation. Each feature adds a slope starting at its knot.
function features(int $n): array
{
    return array_map(static fn(int $k) => max(0, $n - $k), range(0, 13));
}

mt_srand(97);
$network = new Network('Fibonacci', [new Layer('out', [Cell::Create('value', 14)])]);
$trainer = new Trainer($network, pull: 32, mutationRate: 15);
$pairs = [];
for ($i = 0; $i < 15; ++$i) {
    // One output unit represents four Fibonacci units, including the held-out F(15).
    $pairs[] = [features($i), [\mc\rounded_div(fibonacci($i), 4)]];
}
for ($epoch = 0; $epoch < 150; ++$epoch) {
    $trainer->TrainBatch($pairs);
}
$best = $trainer->getBestNetwork();
for ($i = 0; $i <= 15; ++$i) {
    $prediction = 4 * $best->Calculate(features($i))[0];
    $expected = fibonacci($i);
    printf("%s F(%d): predicted %d, expected %d, absolute error %d\n",
        $i === 15 ? 'holdout' : 'train', $i, $prediction, $expected, abs($prediction - $expected));
}
