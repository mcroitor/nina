<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{Cell, Layer, Network, Trainer};

mt_srand(42);
$seed = new Network('seed', [new Layer('out', [Cell::fromSignedWeights('x', [0], bias: 100)])]);
$trainer = new Trainer($seed, pull: 5, mutationRate: 100);

// Away from saturation, every child differs from its parent by one bias step.
foreach (['Train', 'TrainBatch'] as $method) {
    $population = $trainer->getNetworks();
    $winner = $trainer->getNetworkByIndex(0);
    $target = $winner->Calculate([0]);
    if ($method === 'Train') {
        $trainer->Train([0], $target);
    } else {
        $trainer->TrainBatch([[[0], $target], ['input' => [0], 'target' => $target]]);
    }

    $next = $trainer->getNetworks();
    if (count($population) !== 5 || count($next) !== 5 || $trainer->getBestNetwork() !== $winner) {
        throw new RuntimeException("$method changed population size or selection order");
    }
    foreach ($next as $child) {
        if (in_array($child, $population, true) || abs($child->Calculate([0])[0] - $target[0]) !== 1) {
            throw new RuntimeException("$method failed to generate offspring from the selected parent");
        }
    }
}
echo "Genetic population and selection passed\n";
