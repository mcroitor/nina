<?php
declare(strict_types=1);

use mc\nina\optimizer\{Adam, SGD, RMSprop};
use mc\nina\initializer\XavierInitializer;

require_once __DIR__ . '/../src/autoload.php';

function biasCheck(bool $value, string $case): void
{
    if (!$value) {
        throw new RuntimeException($case);
    }
}

function biasReject(callable $fn): void
{
    try {
        $fn();
    } catch (Exception | TypeError $e) {
        return;
    }
    throw new RuntimeException('Missing bias validation');
}

$c = new Cell('a', [5, 2], new Sigmoid(), 128);
$network = new Network('n', [new Layer('l', [$c])]);
$t = new BackpropagationTrainer($network, new MeanSquaredError(), 0.1);
$g = $t->computeParameterGradients([0, 0], [130]);
biasCheck($c->getLastActivation() === 128 && $g['weights'] === [[[0, 0]]] && $g['biases'] === [[-16]], 'B2');
$t->trainSingle([0, 0], [130]);
biasCheck($c->getBias() === 130 && $c->GetDna() === [5, 2] && $c->Calculate([0, 0]) > 128, 'B2 SGD');
biasCheck($c->Born(0)->getBias() === 130, 'Born');
$network->initializeWeights(new XavierInitializer());
biasCheck($c->getBias() === 0 && Network::Create('N', 2, 2)->GetLayer(1)->GetCell(1)->getBias() === 0, 'Initialization');
biasReject(fn() => $c->setBias(NAN));
biasReject(fn() => new Cell('a', [1], bias: null));
$default = new Cell('a', [1]);
biasCheck($default->getBias() === 0 && $default->toArray()['bias'] === 0, 'Default zero bias');
$default->setBias(7);
biasCheck($default->Calculate([0]) === 7, 'Default bias is mutable');
$cell = new Cell('B', [0], null, 2);
$t = new BackpropagationTrainer(new Network('n', [new Layer('L', [$cell])]), new MeanSquaredError(), 0.1);
$t->setClipNorm(2.5);
$g = $t->computeParameterGradients([1], [0]);
biasCheck($g['weights'] === [[[1]]] && $g['biases'] === [[1]], 'Joint norm');
foreach ([1e-200, 0.5, 0.99, NAN, INF] as $limit) {
    biasReject(fn() => $t->setClipNorm($limit));
    biasReject(fn() => $t->setClipValue($limit));
}
biasCheck($t->getClipNorm() === 2.5 && $t->getClipValue() === null, 'Rejected limits changed clipping');
$cell->setBias(2);
$t->setClipNorm(2.5);
$t->setClipValue(3);
$t->setLearningRate(1);
$t->trainBatch([[[1], [0]], [[1], [0]]], 1, null, 3);
biasCheck($cell->getBias() === 1, 'Batch clipping');

foreach ([new SGD(0.5, true), new RMSprop(0.9, 1e-8, 0.5), new Adam()] as $opt) {
    $cell = new Cell('same', [1], null, 1);
    $other = new Cell('same', [1], null, 1);
    $opt->update($cell, [1], 0.1);
    biasCheck($cell->getBias() === 1, 'Initial zero bias gradient');
    biasReject(fn() => $opt->updateWithBias($cell, [1], INF, 0.1));
    for ($round = 0; $round < 2; ++$round) {
        $opt->reset();
        $cell->setDna([1]);
        $cell->setBias(1);
        $expected = 1;
        $m = $v = $velocity = 0.0;
        foreach ([5, -3, 0] as $k => $g) {
            $opt->updateWithBias($cell, [$g], $g, 1);
            $opt->updateWithBias($other, [8], -1, 1);
            if ($opt instanceof SGD) {
                $velocity = 0.5 * $velocity + $g;
                $step = $g + 0.5 * $velocity;
            } elseif ($opt instanceof RMSprop) {
                $v = 0.9 * $v + 0.1 * $g ** 2;
                $step = $velocity = 0.5 * $velocity + $g / (sqrt($v) + 1e-8);
            } else {
                $m = 0.9 * $m + 0.1 * $g;
                $v = 0.999 * $v + 0.001 * $g ** 2;
                $step = ($m / (1 - 0.9 ** ($k + 1))) / (sqrt($v / (1 - 0.999 ** ($k + 1))) + 1e-8);
            }
            $expected = max(0, min(255, $expected - (int) round($step)));
            biasCheck($cell->getBias() === $expected && $cell->GetDna()[0] === $expected, $opt->getName());
        }
    }
    $opt->reset();
    $opt->setL1(1);
    $opt->setWeightDecay(0.05);
    $cell->setDna([20]);
    $cell->setBias(20);
    $before = $cell->getBias();
    $opt->updateWithBias($cell, [0], 0, 1);
    biasCheck($before === $cell->getBias() && $cell->GetDna()[0] !== $before, 'Regularization');
}
$incomplete = new class extends mc\nina\optimizer\AbstractOptimizer {
    public function getName(): string { return 'weight_only'; }
    public function reset(): void {}
    public function update(Cell $cell, array $gradients, float $learningRate): void
    {
        throw new LogicException('A weight-only optimizer cannot train bias');
    }
};
$unsafe = new class extends Adam {
    public function update(Cell $cell, array $gradients, float $learningRate): void {}
};
$net = new Network('n', [new Layer('l', [new Cell('C', [1]), new Cell('C', [2], null, 1)])]);
$t = new BackpropagationTrainer($net, new MeanSquaredError(), 0.1, $unsafe);
$g = $t->computeParameterGradients([1], [0, 0]);
biasCheck($g['biases'] === [[1, 3]], 'Every cell has a bias gradient');
foreach ([$incomplete, $unsafe] as $optimizer) {
    $t->setOptimizer($optimizer);
    foreach ([fn() => $t->trainSingle([1], [0, 0]), fn() => $t->trainBatch([[[1], [0, 0]]], 1, null, 2)] as $train) {
        try {
            $train();
            throw new RuntimeException('Incompatible optimizer accepted');
        } catch (mc\nina\exception\NetworkException $error) {
            biasCheck($error->getCode() === 1003 && str_contains($error->getMessage(), 'updateWithBias'),
                'Optimizer configuration reported as a data failure');
        }
    }
}
biasCheck($net->Calculate([1]) === [1, 3], 'Partial update');
$virtual = new class('virtual', [new Cell('stored', [1])]) extends Layer {
    public Cell $actual;
    public function GetCell(int $index): Cell { return $this->actual; }
};
$virtual->actual = new Cell('actual', [1], null, 1);
$model = new Network('virtual', [$virtual]);
$t = new BackpropagationTrainer($model, new MeanSquaredError(), 0.1, $unsafe);
biasReject(fn() => $t->trainBatch([[[1], [0]]], 1, null, 2));
biasCheck($virtual->actual->getBias() === 1 && $virtual->actual->GetDna() === [1], 'Virtual layer preflight');
$t = new BackpropagationTrainer($model, new MeanSquaredError(), 0.25);
$t->trainSingle([1], [0]);
biasCheck($virtual->actual->getBias() === 0, 'Virtual layer cache');
echo "Bias OK\n";
