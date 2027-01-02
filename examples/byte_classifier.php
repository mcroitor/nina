<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{Cell, Layer, Network};
use mc\nina\activation\Softmax;

function byteClassifier(string $name, int $width, int $classes): Network
{
    $cells = [];
    for ($i = 0; $i < $classes; ++$i) {
        $cell = Cell::Create("class_$i", $width, 3, new Softmax(), 32);
        $cells[] = $cell;
    }
    return new Network($name, [new Layer('scores', $cells)]);
}

/** Online multiclass perceptron. Train on raw scores to avoid rounded Softmax ties. */
function fitByteClassifier(Network $net, array $samples, int $epochs = 80): Network
{
    $cells = iterator_to_array($net->GetLayer(0)->cellsInOrder(), false);
    $best = $net->toArray();
    $fewestErrors = count($samples) + 1;
    for ($epoch = 0; $epoch < $epochs; ++$epoch) {
        shuffle($samples);
        $updates = 0;
        foreach ($samples as [$input, $label]) {
            $scores = array_map(static fn(Cell $cell) => $cell->CalculateRaw($input), $cells);
            $correct = $scores[$label];
            unset($scores[$label]);
            $other = array_search(max($scores), $scores, true);
            if ($correct >= $scores[$other] + 8) {
                continue;
            }
            ++$updates;
            $cells[$label]->applyDeltas($input);
            $cells[$label]->setBias($cells[$label]->getBias() + 1);
            $cells[$other]->applyDeltas(array_map(static fn($v) => -$v, $input));
            $cells[$other]->setBias($cells[$other]->getBias() - 1);
        }
        $errors = 0;
        foreach ($samples as [$input, $label]) {
            $scores = $net->Calculate($input);
            $errors += (int) (array_search(max($scores), $scores, true) !== $label);
        }
        if ($errors <= $fewestErrors) {
            $fewestErrors = $errors;
            $best = $net->toArray();
        }
        if (!$updates) {
            break;
        }
    }
    return Network::fromArray($best);
}
