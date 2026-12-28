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
    } catch (Exception $e) {
        return;
    }
    throw new RuntimeException('Missing bias validation');
}

$c = new Cell('a', [0.5, 0.2], new Sigmoid(), 0);
$network = new Network('n', [new Layer('l', [$c])]);
$t = new BackpropagationTrainer($network, new MeanSquaredError(), 0.1);
$g = $t->computeParameterGradients([0, 0], [1]);
biasCheck($c->getLastActivation() === 0.5 && $g['weights'] === [[[0.0, 0.0]]] && $g['biases'] === [[-0.25]], 'B2');
$t->trainSingle([0, 0], [1]);
biasCheck($c->getBias() === 0.025 && $c->GetDna() === [0.5, 0.2] && $c->Calculate([0, 0]) > 0.5, 'B2 SGD');
biasCheck($c->Born(10)->getBias() === 0.025, 'Born');
$network->initializeWeights(new XavierInitializer());
biasCheck($c->getBias() === 0.0 && Network::Create('N', 2, 2, withBias: true)->GetLayer(1)->GetCell(1)->getBias() === 0.0, 'Initialization');
biasReject(fn() => $c->setBias(NAN));
biasReject(fn() => (new Cell('a', [1]))->setBias(0));
$cell = new Cell('B', [0], null, 2);
$t = new BackpropagationTrainer(new Network('n', [new Layer('L', [$cell])]), new MeanSquaredError(), 0.1);
$t->setClipNorm(2.5);
$g = $t->computeParameterGradients([0.75], [0]);
biasCheck($g['weights'] === [[[1.5]]] && $g['biases'] === [[2.0]], 'Joint norm');
$large = $t->computeParameterGradients([1e200], [0]);
biasCheck(abs($large['weights'][0][0][0] - 2.5) < 1e-12 &&
    abs($large['biases'][0][0] * 1e200 - 2.5) < 1e-12, 'Overflow in joint norm');
$t->setClipNorm(1e-15);
$small = $t->computeParameterGradients([0], [2 - 1e-13]);
biasCheck(abs($small['biases'][0][0] - 1e-15) < 1e-27, 'Small joint norm');
$cell->setBias(1e150);
$t->setClipNorm(1e-200);
$tiny = $t->computeParameterGradients([0], [0]);
biasCheck($tiny['biases'][0][0] === 1e-200, 'Clipping ratio underflow');
$tiny = $t->computeParameterGradients([1], [0]);
foreach ([$tiny['biases'][0][0], $tiny['weights'][0][0][0]] as $component) {
    biasCheck(abs($component * 1e200 - 1 / sqrt(2)) < 1e-12, 'Joint clipping ratio underflow');
}
$cell->setBias(2);
$t->setClipNorm(2.5);
$t->setClipValue(3);
$t->trainBatch([[[0.75], [0]], [[0.75], [0]]], 1, null, 3);
biasCheck(abs($cell->getBias() - (2 - 0.25 / sqrt(2))) < 1e-12, 'Batch clipping');

foreach ([new SGD(0.5, true), new RMSprop(0.9, 1e-8, 0.5), new Adam()] as $opt) {
    $cell = new Cell('same', [1], null, 1);
    $other = new Cell('same', [1], null, 1);
    biasReject(fn() => $opt->update($cell, [1], 0.1));
    biasReject(fn() => $opt->updateWithBias($cell, [1], INF, 0.1));
    for ($round = 0; $round < 2; ++$round) {
        $opt->reset();
        $cell->setDna([1]);
        $cell->setBias(1);
        $expected = 1.0;
        $m = $v = $velocity = 0.0;
        foreach ([0.5, -0.25, 0.0] as $k => $g) {
            $opt->updateWithBias($cell, [$g], $g, 0.1);
            $opt->updateWithBias($other, [0.8], -1, 0.1);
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
            $expected -= 0.1 * $step;
            biasCheck(abs($cell->getBias() - $expected) < 1e-12 && abs($cell->GetDna()[0] - $expected) < 1e-12, $opt->getName());
        }
    }
    $opt->reset();
    $opt->setL1(0.1);
    $opt->setWeightDecay(0.05);
    $before = $cell->getBias();
    $opt->updateWithBias($cell, [0], 0, 0.1);
    biasCheck($before === $cell->getBias() && $cell->GetDna()[0] !== $before, 'Regularization');
}
$unsafe = new class extends Adam {
    public function update(Cell $cell, array $gradients, float $learningRate): void {}
};
$net = new Network('n', [new Layer('l', [new Cell('C', [1]), new Cell('C', [2], null, 1)])]);
$t = new BackpropagationTrainer($net, new MeanSquaredError(), 0.1, $unsafe);
$g = $t->computeParameterGradients([1], [0, 0]);
biasCheck($g['biases'] === [[null, 3.0]], 'Mixed layer');
biasReject(fn() => $t->trainSingle([1], [0, 0]));
biasReject(fn() => $t->trainBatch([[[1], [0, 0]]], 1, null, 2));
biasCheck($net->Calculate([1]) === [1.0, 3.0], 'Partial update');
$virtual = new class('virtual', [new Cell('stored', [1])]) extends Layer {
    public Cell $actual;
    public function GetCell(int $index): Cell { return $this->actual; }
};
$virtual->actual = new Cell('actual', [1], null, 1);
$model = new Network('virtual', [$virtual]);
$t = new BackpropagationTrainer($model, new MeanSquaredError(), 0.1, $unsafe);
biasReject(fn() => $t->trainBatch([[[1], [0]]], 1, null, 2));
biasCheck($virtual->actual->getBias() === 1.0 && $virtual->actual->GetDna() === [1.0], 'Virtual layer preflight');
$t = new BackpropagationTrainer($model, new MeanSquaredError(), 0.1);
$t->trainSingle([1], [0]);
biasCheck(abs($virtual->actual->getBias() - 0.6) < 1e-12, 'Virtual layer cache');
echo "Bias OK\n";
