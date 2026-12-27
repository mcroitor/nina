<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\Cell;
use mc\nina\exception\{ComputationException, ValidationException};
use mc\nina\optimizer\Adam;

// Compare interleaved updates with separate optimizers and explicit L1/L2 gradients.
$adam = new Adam(0.8, 0.95, 1e-7);
$cells = [new Cell('a', [0.5, -0.25, 0.0]), new Cell('b', [-0.75, 0.25])];
$reference = [clone $cells[0], clone $cells[1]];
$steps = [
    [0, [0.5, -0.25, 0], 0.0, 0.0],
    [1, [-0.3, 0.2], 0.01, 0.0],
    [0, [-0.1, 0, 0.25], 0.0, 0.02],
    [0, [0, 0, 0], 0.01, 0.02],
    [1, [0, 0], 0.0, 0.0],
    [0, ['0.1', -0.4, 0], 0.0, 0.0],
];
for ($round = 0; $round < 2; ++$round) {
    if ($round) {
        $adam->reset();
    }
    $isolated = [new Adam(0.8, 0.95, 1e-7), new Adam(0.8, 0.95, 1e-7)];
    foreach ($steps as $step => [$id, $gradients, $l1, $l2]) {
        $adam->setL1($l1);
        $adam->setWeightDecay($l2);
        $adam->update($cells[$id], $gradients, 0.01);
        foreach ($reference[$id]->GetDna() as $i => $weight) {
            $gradients[$i] += $l2 * $weight;
            $gradients[$i] += $l1 * ($weight <=> 0.0);
        }
        $isolated[$id]->update($reference[$id], $gradients, 0.01);
        foreach ($cells as $key => $cell) {
            if ($cell->GetDna() !== $reference[$key]->GetDna()) {
                throw new RuntimeException("Adam state mismatch: round=$round step=$step cell=$key");
            }
        }
    }
}

foreach ([
    [[0.0], ValidationException::class],
    [[0.0, 'bad'], ValidationException::class],
    [[0.0, INF], ComputationException::class],
    [[NAN, 0.0], ComputationException::class],
] as [$invalid, $exception]) {
    $cell = new Cell('invalid', [0.25, -0.25]);
    try {
        (new Adam())->update($cell, $invalid, 0.01);
        throw new RuntimeException('Adam accepted invalid gradients');
    } catch (ValidationException | ComputationException $error) {
        if (!$error instanceof $exception || $cell->GetDna() !== [0.25, -0.25]) {
            throw new RuntimeException('Wrong exception or partial weight update', 0, $error);
        }
    }
}

// A failure must not detach the moment rows from the optimizer. As in the
// original loop, the time step advances even if the first gradient is invalid.
$adam = new Adam();
$cell = new Cell('recovery', [0.25]);
$adam->update($cell, [0.5], 0.01);
$before = $cell->GetValue(0);
try {
    $adam->update($cell, [NAN], 0.01);
    throw new RuntimeException('Adam accepted NaN');
} catch (ComputationException $e) {
    $adam->update($cell, [0.0], 0.01);
}
$mHat = 0.9 * ((1.0 - 0.9) * 0.5) / (1.0 - pow(0.9, 3));
$vHat = 0.999 * ((1.0 - 0.999) * 0.25) / (1.0 - pow(0.999, 3));
if ($cell->GetValue(0) !== $before - 0.01 * $mHat / (sqrt($vHat) + 1e-8)) {
    throw new RuntimeException('Adam lost its moments after invalid input');
}
echo "Adam: independent moments, reset, regularization switching and validation passed\n";
