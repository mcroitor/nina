<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\activation\Softmax;
use mc\nina\loss\CrossEntropy;

/** Two initial features: presence of a set bit, and the number of set bits. */
function xorExperiment(): array
{
    $net = new Network('xor', [
        new Layer('features', [new Cell('any', [255, 255]), new Cell('count', [120, 120])]),
        new Layer('scores', [
            new Cell('same', [2, 2], new Softmax(), 32, 4),
            new Cell('different', [2, 2], new Softmax(), 32, 4),
        ]),
    ]);
    $pairs = [[[0, 0], [255, 0]], [[1, 0], [0, 255]], [[0, 1], [0, 255]], [[1, 1], [255, 0]]];
    $trainer = new BackpropagationTrainer($net, new CrossEntropy(), 0.01);
    return [$trainer, $pairs];
}
