<?php
require_once __DIR__ . '/../../src/autoload.php';

use mc\nina\Network;
use mc\nina\Predictor;
use mc\nina\Trainer;
use function mc\euclidean_distance;
use function mc\string2array;

function fibonacci(int $n): int {
    $a = 0;
    $b = 1;

    for ($i = 0; $i < $n; $i++) {
        [$a, $b] = [$b, $a + $b];
    }

    return $a;
}

// Approximate f(x) using Genetic Algorithm
$network = Network::Create("Approximator", 3, 16);
$trainer = new Trainer($network, 50, 10);

for ($epoch = 0; $epoch < 1000; $epoch++) {
    // prepare batch data
    $batch = [];
    for($i = 0; $i < 15; $i++) {
        $result = fibonacci($i);
        $batch[] = [(string)$i, (string)$result];
    }
    $trainer->TrainBatch($batch);
}

$bestNetwork = $trainer->getBestNetwork();
$prediction = new Predictor($bestNetwork);

// test the best network
for ($i = 0; $i <= 15; $i++) {
    $predicted = $prediction->Predict((string)$i);
    $predictedArray = string2array($predicted);
    $expected = fibonacci($i);
    $expectedArray = string2array((string)$expected);

    if(count($predictedArray) > count($expectedArray)) {
        $expectedArray = array_pad($expectedArray, count($predictedArray), 0);
    }
    elseif(count($predictedArray) < count($expectedArray)) {
        $predictedArray = array_pad($predictedArray, count($expectedArray), 0);
    }
    
    $distance = euclidean_distance($predictedArray, $expectedArray);
    echo "fibonacci($i) = " . $predicted . ", expected: " . $expected . ", distance: " . $distance . PHP_EOL;
}
