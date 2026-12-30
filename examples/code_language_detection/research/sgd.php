<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\{Cell, Layer, Network};
use mc\nina\activation\Softmax;
use mc\nina\vector\SparseVector;
use Random\Engine\Mt19937;
use Random\Randomizer;

/** Experiment only: one bias-free softmax layer, cross-entropy, unit learning rate. */
function weightStep(array &$weights, SparseVector $input, int $target): void
{
    $entries = $input->entries();
    $logits = [];
    foreach ($weights as $row) {
        $sum = 0.0;
        foreach ($entries as $i => $x) {
            $sum += $row[$i] * $x;
        }
        $logits[] = $sum;
    }
    unset($row);
    foreach ((new Softmax())->activateVector($logits) as $j => $p) {
        $delta = (int)($j === $target) - $p;
        foreach ($entries as $i => $x) {
            $weights[$j][$i] += $delta * $x;
        }
    }
}

function weightNetwork(array $labels, array $weights): Network
{
    $cells = [];
    foreach ($labels as $i => $label) {
        $cells[] = new Cell("label:$label", $weights[$i], new Softmax());
    }
    return new Network('languages', [new Layer('sgd', $cells)]);
}

function weightScores(Network $net, array $labels, array $samples): array
{
    $matrix = array_fill(0, count($labels), array_fill(0, count($labels) + 1, 0));
    $hits = [0, 0, 0];
    $predictions = [];
    foreach ($samples as [$target, $input]) {
        $top = array_column(classify($net, $labels, $input, 3)['candidates'], 'index');
        $predictions[] = $top[0];
        ++$matrix[$target][$top[0]];
        foreach ([1, 2, 3] as $k) {
            $hits[$k - 1] += (int)in_array($target, array_slice($top, 0, $k), true);
        }
    }
    return compact('hits', 'predictions') + metrics($labels, $matrix);
}

function weightSeries(array $labels, int $dimension, array $train, array $eval, array $epochs): array
{
    $results = [];
    foreach ([97, 98, 99] as $seed) {
        $rng = new Randomizer(new Mt19937($seed));
        $weights = array_fill(0, count($labels), array_fill(0, $dimension, 0.0));
        for ($epoch = 1; $epoch <= max($epochs); ++$epoch) {
            foreach ($rng->shuffleArray($train) as [$target, $input]) {
                weightStep($weights, $input, $target);
            }
            if (in_array($epoch, $epochs, true)) {
                $results[$epoch][$seed] = weightScores(weightNetwork($labels, $weights), $labels, $eval);
            }
        }
        unset($weights);
    }
    return $results;
}
