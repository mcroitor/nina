<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\activation\Softmax;

// Learn ten labels from 16-bit strings, then reload the current JSON format in memory.
$cells = $pairs = [];
for ($label = 0; $label < 10; ++$label) {
    $cells[] = Cell::fromSignedWeights("digit$label", array_fill(0, 16, 0), new Softmax(), bias: 64);
    $bits = array_fill(0, 16, 0);
    if ($label > 0) $bits[$label - 1] = 1;
    $target = array_fill(0, 10, 0);
    $target[$label] = 255;
    $pairs[] = [$bits, $target];
}
$network = new Network('sample', [new Layer('digits', $cells)]);
$trainer = new BackpropagationTrainer($network, new CrossEntropy(), 0.05);
$trainer->trainBatch($pairs, 40);
$copy = Network::Load($network->Json());
foreach ($pairs as $expected => [$bits]) {
    $scores = $copy->Calculate($bits);
    $result = array_search(max($scores), $scores, true);
    echo implode('', $bits), ": expected $expected, predicted $result\n";
    if ($result !== $expected || $scores !== $network->Calculate($bits)) {
        throw new RuntimeException('Incorrect classification after model reload');
    }
}
