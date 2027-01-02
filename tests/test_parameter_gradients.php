<?php
declare(strict_types=1);

use mc\nina\activation\Softmax;
use mc\nina\loss\{CrossEntropy, MeanSquaredError};
use mc\nina\BackpropagationTrainer as Trainer;
use mc\nina\optimizer\SGD;

require_once __DIR__ . '/../src/autoload.php';

function closeEnough(float $a, float $b, string $why, float $tol = 1e-12): void
{
    if (!is_finite($a) || !is_finite($b) || abs($a - $b) > $tol) {
        throw new RuntimeException("$why: $a vs $b");
    }
}

function mustFail(callable $action): void
{
    try {
        $action();
    } catch (Exception $e) {
        return;
    }
    throw new RuntimeException('Expected refusal');
}

function checkByteChain(Trainer $trainer, array $x, array $target): void
{
    $net = $trainer->getNetwork();
    $before = $net->Json();
    $weights = $trainer->computeGradients($x, $target);
    $parameters = $trainer->computeParameterGradients($x, $target);
    if ($parameters['weights'] !== $weights) {
        throw new RuntimeException('Gradient APIs disagree');
    }
    if ($before !== $net->Json()) {
        throw new RuntimeException('Gradient calculation mutated weights');
    }
    // Compare the discrete chain rule with an explicit matrix product.
    $last = $net->GetNrLayers() - 1;
    $prediction = $net->Calculate($x);
    $fused = $trainer->getLossFunction() instanceof CrossEntropy;
    $upstream = $fused
        ? array_map(fn($p, $t) => $p - (int) round(255 * $t / array_sum($target)), $prediction, $target)
        : $trainer->getLossFunction()->derivative($prediction, $target);
    for ($i = $last; $i >= 0; --$i) {
        $layer = $net->GetLayer($i);
        $next = [];
        $group = [];
        foreach ($layer->cellsInOrder() as $j => $cell) {
            if ($cell->GetActivationFunction() instanceof Softmax) {
                $group[$j] = $cell->getLastActivation();
            }
        }
        foreach ($layer->cellsInOrder() as $j => $cell) {
            if ($fused && $i === $last) {
                $d = $upstream[$j];
            } elseif (isset($group[$j])) {
                $d = 0;
                foreach ($group as $k => $p) {
                    $d += $upstream[$k] * $p * (($j === $k ? 255 : 0) - $group[$j]);
                }
                $d = (int) round($d / (255 * 16));
            } else {
                $d = $cell->getActivationDerivative() * $upstream[$j];
                if ($cell->GetActivationFunction() instanceof Sigmoid || $cell->GetActivationFunction() instanceof Tanh) {
                    $y = $cell->getLastActivation();
                    $factor = $cell->GetActivationFunction() instanceof Tanh ? 2 : 1;
                    $d = round($upstream[$j] * round(65536 * $factor * $y * (255-$y) / 4080) / 65536);
                }
            }
            closeEnough($parameters['biases'][$i][$j], $d, "$i:$j:bias");
            foreach ($cell->getLastInputs() as $k => $input) {
                closeEnough($weights[$i][$j][$k], $d * $input, "$i:$j:$k");
                $next[$k] = ($next[$k] ?? 0) + $d * $cell->GetValue($k);
            }
        }
        $upstream = $next;
    }
}

$sm = new Softmax();
$single = new Cell('singleton', [1], $sm);
closeEnough($single->ForwardPass([3]), 255, 'Single Softmax');
closeEnough($single->getActivationDerivative(), 0, 'Single derivative');
$custom = new class('custom', [1], $sm) extends Cell {};
mustFail(fn() => (new Layer('unsupported', [$custom]))->Calculate([1]));
$p = 131;
foreach ([[1000, 999], [-1000, -1001], [1000, 1000, 1000]] as $z) {
    $y = $sm->activateVector($z);
    closeEnough($y[0], count($z) === 2 ? $p : 85, 'S2');
    closeEnough(array_sum($y), 255, 'normalization');
}
mustFail(fn() => $sm->activateVector([INF, 0]));
$identity = new Layer('L', [new Cell('A', [1, 0], $sm), new Cell('B', [0, 1], $sm)]);
$net = new Network('N', [$identity]);
$trainer = new Trainer($net, new CrossEntropy(), 0.1, new SGD());
foreach ([$identity->Calculate([2, 1]), $net->Calculate([2, 1]), $trainer->forwardPass([2, 1])] as $y) {
    closeEnough($y[0], $p, 'S1 p0');
    closeEnough($y[1], 255 - $p, 'S1 p1');
}
closeEnough($trainer->lossFromLastForward([0, 1]), 12, 'S1 loss');
closeEnough($identity->GetCell(0)->getActivationDerivative(), 4, 'Jacobian diagonal');
$before = $net->Json();
foreach ([[NAN, 0], [0, INF], [1.1, 0], [-0.1, 1]] as $invalid) {
    mustFail(fn() => $trainer->trainSingle([2, 1], $invalid));
}
mustFail(fn() => $trainer->trainSingle([INF, -INF], [0, 1]));
if ($net->Json() !== $before) {
    throw new RuntimeException('Invalid loss changed model');
}
$trainer->forwardPass([2, 1]);
mustFail(fn() => $trainer->backwardPass([1, 0], [0, 1]));
mustFail(fn() => $trainer->trainSingle([2, 1], [1]));
foreach ([[0, 1], [1, 3], [1, 1], [0, 0]] as $t) {
    $g = $trainer->computeGradients([2, 1], $t);
    foreach ([$p, 255 - $p] as $j => $prob) {
        foreach ([2, 1] as $k => $input) {
            $d = array_sum($t) ? $prob - (int) round(255 * $t[$j] / array_sum($t)) : 0;
            closeEnough($g[0][$j][$k], $input * $d, 'S5');
        }
    }
    if (array_sum($t)) {
        checkByteChain($trainer, [2, 1], $t);
    }
}
$g = $trainer->computeGradients([1000, -1000], [0, 1]);
closeEnough($trainer->lossFromLastForward([0, 1]), 89, 'S5 saturation');
closeEnough($g[0][0][0], 232 * 255, 'S5 saturated derivative');
$customLoss = new class extends CrossEntropy {
    public function calculate(array $predicted, array $target): int { return 7; }
    public function derivative(array $predicted, array $target): array { return [0, 0]; }
};
$other = new Trainer($net, $customLoss, 0.1);
closeEnough($other->trainSingle([2, 1], [0, 1]), 7, 'Subclass loss');
$trainer->trainSingle([2, 1], [0, 1]);
mustFail(fn() => $trainer->backwardPass([$p, 255 - $p], [0, 1]));
$trainer->forwardPass([2, 1]);
// Logit gradients +131 and -131 give steps [-26, -13] and [26, 13].
if ($identity->GetCell(0)->GetDna() !== [0, 0] || $identity->GetCell(1)->GetDna() !== [26, 14]) {
    throw new RuntimeException('SGD saturation');
}
closeEnough($identity->GetCell(0)->getBias(), 0, 'SGD bias saturation');
closeEnough($identity->GetCell(1)->getBias(), 13, 'SGD bias');
closeEnough($trainer->lossFromLastForward([0, 1]), 0, 'SGD step');

$mixed = new Layer('mixed', [new Cell('a', [1, 0], $sm), new Cell('b', [255, 255]), new Cell('c', [0, 1], $sm)]);
foreach ([$p, 255, 255 - $p] as $i => $v) {
    closeEnough($mixed->Calculate([2, 1])[$i], $v, 'S3 mixed');
}
$output = new Layer('out', [new Cell('s', [1, -1, 3], new Sigmoid()), new Cell('t', [2, 1, -1], new Tanh())]);
foreach ([[$mixed], [$mixed, $output], [$identity]] as $layers) {
    $model = new Network('test', $layers);
    checkByteChain(new Trainer($model, new MeanSquaredError(), 0.1), [2, 1],
        array_fill(0, $model->GetLayer(count($layers) - 1)->GetSize(), 4));
}
$hidden = new Layer('hidden', [
    new Cell('a', [1, 5], $sm, 25), new Cell('b', [1, 2], null, 3),
    new Cell('c', [1, 6], $sm),
]);
$last = new Layer('output', [new Cell('a', [1, 2, 3], $sm, 0), new Cell('b', [-1, 0, 1], $sm, -1)]);
$manual = new Trainer(new Network('manual', [$hidden, $last]), new CrossEntropy(), 0.1);
$cached = $manual->forwardPass([0.1, 0.2]);
$hidden->GetCell(0)->setBias(25);
$before = $last->Json();
mustFail(fn() => $manual->backwardPass($cached, [1, 0]));
if ($last->Json() !== $before) {
    throw new RuntimeException('Stale hidden cache changed output');
}
foreach ([[$hidden, $last], [$hidden, $output]] as $layers) {
    $trainer = new Trainer(new Network('bias', $layers), $layers[1] === $last ? new CrossEntropy() : new MeanSquaredError(), 0.1);
    checkByteChain($trainer, [1, 2], [3, 7]);
}
foreach ([1, 2, 3] as $batch) {
    $make = static fn() => new Trainer(new Network('n', [new Layer('l', [
        new Cell('a', [5], new Softmax(), 2), new Cell('a', [-2], new Softmax()),
    ])]), new CrossEntropy(), 0.1);
    $actual = $make();
    $reference = $make();
    $data = [[[1], [1, 0]], [[2], [0, 1]], [[-1], [1, 1]], [[0], [1, 1]], [[3], [0, 1]]];
    $actual->trainBatch($data, 2, null, $batch);
    $layer = $reference->getNetwork()->GetLayer(0);
    for ($epoch = 0; $epoch < 2; ++$epoch) {
        foreach (array_chunk($data, $batch) as $chunk) {
            $avg = [0, 0, 0, 0];
            foreach ($chunk as [$x, $t]) {
                $g = $reference->computeParameterGradients($x, $t);
                foreach ([$g['weights'][0][0][0], $g['weights'][0][1][0], ...$g['biases'][0]] as $i => $v) {
                    $avg[$i] += $v;
                }
            }
            $avg = array_map(fn($sum) => (int) round($sum / count($chunk)), $avg);
            foreach ([0, 1] as $j) {
                $cell = $layer->GetCell($j);
                $reference->getOptimizer()->updateWithBias($cell, [$avg[$j]], $avg[2 + $j], 0.1);
            }
        }
    }
    $result = $actual->getNetwork()->GetLayer(0);
    foreach ([0, 1] as $j) {
        closeEnough($result->GetCell($j)->GetDna()[0], $layer->GetCell($j)->GetDna()[0], 'batch weights');
    }
    closeEnough($result->GetCell(0)->getBias(), $layer->GetCell(0)->getBias(), 'batch bias');
    closeEnough($result->GetCell(1)->getBias(), $layer->GetCell(1)->getBias(), 'second batch bias');
}
echo "Parameter gradients OK\n";
