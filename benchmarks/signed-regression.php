<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{BackpropagationTrainer, Cell, Layer, Network};
use mc\nina\loss\MeanSquaredError;

// Both models start at y = 80, with the same effective weight of zero.
foreach ([8, -8] as $slope) {
    $train = [];
    foreach (range(0, 8, 2) as $x) {
        $train[] = [[$x], [100 + $slope * $x]];
    }
    foreach ([false, true] as $signed) {
        $cell = $signed ? Cell::fromSignedWeights('out', [0], bias: 80) : new Cell('out', [0], bias: 80);
        $net = new Network('line', [new Layer('output', [$cell])]);
        $trainer = new BackpropagationTrainer($net, new MeanSquaredError(), 0.01);
        $trainer->trainBatch($train, 1000, null, count($train));
        $errors = [];
        foreach ([1, 3, 5, 7] as $x) {
            $errors[] = ($net->Calculate([$x])[0] - (100 + $slope * $x)) ** 2;
        }
        // The library's byte loss saturates at 255. Report full squared errors.
        printf("slope=%+d signed=%d w=%d bias=%d test_mse=%.2f\n", $slope, $signed,
            $cell->GetValue(0) - $cell->zeroPoint(), $cell->getBias(), array_sum($errors) / count($errors));
    }
}
