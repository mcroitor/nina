<?php
declare(strict_types=1);
require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{Network,Layer,Cell,BackpropagationTrainer};
use mc\nina\activation\Softmax;
use mc\nina\loss\{MeanSquaredError,CrossEntropy};
use mc\nina\optimizer\{SGD,Adam,RMSprop};
use mc\nina\vector\SparseVector;
use mc\nina\exception\{NetworkException,SerializationException,ValidationException};

function wide(bool $ok, string $why): void {
    if (!$ok) throw new RuntimeException($why);
}
foreach ([[[32,0],[0,255]], [[0,0,0],[255,0,0]]] as [$weights,$target]) {
    $cells = [];
    foreach ($weights as $w) $cells[] = new Cell('class', [$w], new Softmax());
    $net = new Network('N', [new Layer('L', $cells)]);
    $loss = new CrossEntropy();
    $trainer = new BackpropagationTrainer($net, $loss, 0.1);
    $before = $net->Calculate([1]);
    $g = $trainer->computeParameterGradients([1], $target);
    wide($g['biases'][0] === array_map(fn($p,$y) => $p - $y, $before, $target), 'signed logit gradient');
    $trainer->trainSingle([1], $target);
    wide($loss->calculate($net->Calculate([1]), $target) < $loss->calculate($before, $target), 'SGD descent');
}
$mse = new MeanSquaredError();
for ($p=0; $p<256; ++$p) {
    for ($y=0; $y<256; ++$y) {
        wide($mse->derivative([$p], [$y]) === [2*($p-$y)], 'full MSE derivative');
    }
}
$cell = new Cell('W', [200]);
(new SGD(weightDecay: 1.0))->update($cell, [0], 0.1);
wide($cell->GetValue(0) === 180, 'L2');
wide($cell->CalculateRaw([255]) === 45900 && $cell->Calculate([255]) === 255, 'wide sum');
foreach ([new SGD(momentum: 0.8), new Adam(), new RMSprop(momentum: 0.8)] as $optimizer) {
    $cell = new Cell('W', [100], bias: 100);
    $optimizer->updateWithBias($cell, [0], 10, 1);
    $bias = $cell->getBias();
    for ($i=0; $i<100; ++$i) $optimizer->update($cell, [1], 0.01);
    wide($cell->GetValue(0) < 100 && $cell->getBias() === $bias, 'fractional steps and frozen bias');
}
try {
    new Network('bad', [new Layer('twice', [$cell, $cell])]);
    throw new RuntimeException('duplicate object');
} catch (NetworkException|ValidationException) {}
foreach (['{"name":"n","layers":[{"name":"l","cells":[{"name":"c","dna":[1]}]}]}',
    str_replace('"softmax"', '"unknown"', $net->Json())] as $json) {
    try {
        Network::Load($json);
        throw new RuntimeException('invalid JSON accepted');
    } catch (SerializationException) {}
}
$scaled = new Cell('scaled', [8], bias: 1, shift: 2);
$net = new Network('scaled', [new Layer('L', [$scaled])]);
$trainer = new BackpropagationTrainer($net, $mse, 0.1);
wide($net->Calculate([3]) === [7] && Network::Load($net->Json())->Calculate([3]) === [7], 'scaled sum');
$g = $trainer->computeParameterGradients([3], [10]);
wide($g === ['weights' => [[[-5]]], 'biases' => [[-6]]], 'signed half rounding and unscaled bias');
$input = new SparseVector(1, [3]);
$signed = $trainer->computeSparseParameterGradients($input, [10])['weights'][0][0];
wide($signed->toDense() === [-5], 'scaled sparse gradient');
$before = $net->Json();
foreach ([fn() => $net->calculateSparse($signed),
          fn() => $trainer->trainSparseBatch([[$input, [10]], [$signed, [1]]], 1)] as $call) {
    try {
        $call();
        throw new RuntimeException('gradient accepted as input');
    } catch (InvalidArgumentException|mc\nina\exception\TrainingException) {}
    wide($before === $net->Json(), 'prevalidation before any update');
}
$adam = new Adam();
$cell = new Cell('clock', [50], bias: 50);
for ($i = 0; $i < 10; ++$i) $adam->update($cell, [1], 0.1);
$adam->updateWithBias($cell, [1], 1, 0.75);
wide($cell->getBias() === 49, 'independent Adam bias clock');
$sgd = new SGD();
$cell = new Cell('residual', [10]);
$sgd->update($cell, [1], 0.25);
$copy = clone $sgd;
$copy->update($cell, [1], 0.25);
wide($cell->GetDna() === [9], 'clone retains residual');
$sgd->update($cell, [1], 0.25);
wide($cell->GetDna() === [8], 'independent clone state');
$sgd->reset();
$sgd->update($cell, [1], 0.25);
wide($cell->GetDna() === [8], 'reset clears residual');
$sgd->update($cell, [1], 0.25);
wide($cell->GetDna() === [7], 'first half step after reset');
foreach ([[254, -1, 255], [1, 1, 0]] as [$initial, $direction, $edge]) {
    $cell = new Cell('edge', [$initial]);
    $sgd->update($cell, [5 * $direction], 0.25);
    wide($cell->GetValue(0) === $edge, 'reached edge');
    $sgd->update($cell, [-$direction], 0.5);
    wide($cell->GetValue(0) === $initial, 'outward fraction discarded');
}
echo "Wide training OK\n";
