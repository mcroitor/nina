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

function checkNumerically(Trainer $trainer, array $x, array $target): void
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
    foreach ($net->layersInOrder() as $i => $layer) {
        foreach ($layer->cellsInOrder() as $j => $cell) {
            $dna = $cell->GetDna();
            $values = $dna;
            if ($cell->getBias() !== null) {
                $values['bias'] = $cell->getBias();
            }
            foreach ($values as $k => $value) {
                $h = 1e-5 * max(1, abs($value));
                $loss = [];
                foreach ([1, -1] as $sign) {
                    $probe = $value + $sign * $h;
                    if ($k === 'bias') {
                        $cell->setBias($probe);
                    } else {
                        $cell->setDna(array_replace($dna, [$k => $probe]));
                    }
                    $trainer->forwardPass($x);
                    $loss[] = $trainer->lossFromLastForward($target);
                    if ($k === 'bias') {
                        $cell->setBias($value);
                    } else {
                        $cell->setDna($dna);
                    }
                    $trainer->forwardPass($x);
                }
                $n = ($loss[0] - $loss[1]) / (2 * $h);
                $a = $k === 'bias' ? $parameters['biases'][$i][$j] : $weights[$i][$j][$k];
                closeEnough($a, $n, "$i:$j:$k h=$h", 1e-7 + 1e-5 * max(abs($n), abs($a)));
            }
        }
    }
}

$sm = new Softmax();
$single = new Cell('singleton', [1], $sm);
closeEnough($single->ForwardPass([3]), 1, 'Single Softmax');
closeEnough($single->getActivationDerivative(), 0, 'Single derivative');
$custom = new class('custom', [1], $sm) extends Cell {};
mustFail(fn() => (new Layer('unsupported', [$custom]))->Calculate([1]));
$p = 0.7310585786300049;
foreach ([[1000, 999], [-1000, -1001], [1000, 1000, 1000]] as $z) {
    $y = $sm->activateVector($z);
    closeEnough($y[0], count($z) === 2 ? $p : 1 / 3, 'S2');
    closeEnough(array_sum($y), 1, 'normalization');
}
mustFail(fn() => $sm->activateVector([INF, 0]));
$identity = new Layer('L', [new Cell('A', [1, 0], $sm), new Cell('B', [0, 1], $sm)]);
$net = new Network('N', [$identity]);
$trainer = new Trainer($net, new CrossEntropy(), 0.1, new SGD());
foreach ([$identity->Calculate([2, 1]), $net->Calculate([2, 1]), $trainer->forwardPass([2, 1])] as $y) {
    closeEnough($y[0], $p, 'S1 p0');
    closeEnough($y[1], 1 - $p, 'S1 p1');
}
closeEnough($trainer->lossFromLastForward([0, 1]), 1.3132616875182228, 'S1 loss');
closeEnough($identity->GetCell(0)->getActivationDerivative(), $p * (1 - $p), 'Jacobian diagonal');
$before = $net->Json();
foreach ([[NAN, 0], [0, INF], [1.1, 0], [-0.1, 1]] as $invalid) {
    mustFail(fn() => $trainer->trainSingle([2, 1], $invalid));
}
mustFail(fn() => $trainer->trainSingle([PHP_FLOAT_MAX, -PHP_FLOAT_MAX], [0, 1]));
if ($net->Json() !== $before) {
    throw new RuntimeException('Invalid loss changed model');
}
$trainer->forwardPass([2, 1]);
mustFail(fn() => $trainer->backwardPass([1, 0], [0, 1]));
mustFail(fn() => $trainer->trainSingle([2, 1], [1]));
foreach ([[0, 1], [0.25, 0.75], [1, 1], [0, 0]] as $t) {
    $g = $trainer->computeGradients([2, 1], $t);
    foreach ([$p, 1 - $p] as $j => $prob) {
        foreach ([2, 1] as $k => $input) {
            closeEnough($g[0][$j][$k], $input * (array_sum($t) * $prob - $t[$j]), 'S5');
        }
    }
    checkNumerically($trainer, [2, 1], $t);
}
$g = $trainer->computeGradients([1000, -1000], [0, 1]);
closeEnough($trainer->lossFromLastForward([0, 1]), 2000, 'S5 saturation');
closeEnough($g[0][0][0], 1000, 'S5 saturated derivative');
$customLoss = new class extends CrossEntropy {
    public function calculate(array $predicted, array $target): float { return 7.0; }
    public function derivative(array $predicted, array $target): array { return [0.0, 0.0]; }
};
$other = new Trainer($net, $customLoss, 0.1);
closeEnough($other->trainSingle([2, 1], [0, 1]), 7, 'Subclass loss');
$trainer->trainSingle([2, 1], [0, 1]);
mustFail(fn() => $trainer->backwardPass([$p, 1 - $p], [0, 1]));
$trainer->forwardPass([2, 1]);
closeEnough($trainer->lossFromLastForward([0, 1]), 0.8366319602498503, 'SGD step');

$mixed = new Layer('mixed', [new Cell('a', [1, 0], $sm), new Cell('b', [-1, -1]), new Cell('c', [0, 1], $sm)]);
foreach ([$p, 0, 1 - $p] as $i => $v) {
    closeEnough($mixed->Calculate([2, 1])[$i], $v, 'S3 mixed');
}
$output = new Layer('out', [new Cell('s', [1, -1, 0.3], new Sigmoid()), new Cell('t', [2, 1, -1], new Tanh())]);
foreach ([[$mixed], [$mixed, $output], [$identity]] as $layers) {
    $model = new Network('test', $layers);
    checkNumerically(new Trainer($model, new MeanSquaredError(), 0.1), [2, 1],
        array_fill(0, $model->GetLayer(count($layers) - 1)->GetSize(), 0.4));
}
$hidden = new Layer('hidden', [
    new Cell('a', [0.1, -0.5], $sm, 0.25), new Cell('b', [0.1, 0.2], null, 0.3),
    new Cell('c', [-0.1, 0.6], $sm),
]);
$last = new Layer('output', [new Cell('a', [1, 2, 3], $sm, 0), new Cell('b', [-1, 0, 1], $sm, -0.1)]);
$manual = new Trainer(new Network('manual', [$hidden, $last]), new CrossEntropy(), 0.1);
$cached = $manual->forwardPass([0.1, 0.2]);
$hidden->GetCell(0)->setBias(0.25);
$before = $last->Json();
mustFail(fn() => $manual->backwardPass($cached, [1, 0]));
if ($last->Json() !== $before) {
    throw new RuntimeException('Stale hidden cache changed output');
}
foreach ([[$hidden, $last], [$hidden, $output]] as $layers) {
    $trainer = new Trainer(new Network('bias', $layers), $layers[1] === $last ? new CrossEntropy() : new MeanSquaredError(), 0.1);
    checkNumerically($trainer, [0.1, 0.2], [0.3, 0.7]);
}
foreach ([1, 2, 3] as $batch) {
    $make = static fn() => new Trainer(new Network('n', [new Layer('l', [
        new Cell('a', [0.5], new Softmax(), 0.2), new Cell('a', [-0.2], new Softmax()),
    ])]), new CrossEntropy(), 0.1);
    $actual = $make();
    $reference = $make();
    $data = [[[1], [1, 0]], [[2], [0, 1]], [[-1], [0.5, 0.5]], [[0], [1, 1]], [[3], [0, 1]]];
    $actual->trainBatch($data, 2, null, $batch);
    $layer = $reference->getNetwork()->GetLayer(0);
    for ($epoch = 0; $epoch < 2; ++$epoch) {
        foreach (array_chunk($data, $batch) as $chunk) {
            $avg = [0.0, 0.0, 0.0];
            foreach ($chunk as [$x, $t]) {
                $g = $reference->computeParameterGradients($x, $t);
                foreach ([$g['weights'][0][0][0], $g['weights'][0][1][0], $g['biases'][0][0]] as $i => $v) {
                    $avg[$i] += $v / count($chunk);
                }
            }
            foreach ($avg as $i => $grad) {
                $cell = $layer->GetCell($i % 2);
                $v = $i === 2 ? $cell->getBias() : $cell->GetDna()[0];
                $set = static function ($value) use ($cell, $i) {
                    if ($i === 2) {
                        $cell->setBias($value);
                    } else {
                        $cell->setDna([$value]);
                    }
                };
                $h = 1e-5 * max(1, abs($v));
                $n = 0.0;
                foreach ([1, -1] as $sign) {
                    $set($v + $sign * $h);
                    foreach ($chunk as [$x, $t]) {
                        $reference->forwardPass($x);
                        $n += $sign * $reference->lossFromLastForward($t) / (2 * $h * count($chunk));
                    }
                    $set($v);
                    $reference->forwardPass($x);
                }
                closeEnough($grad, $n, "batch layer 0 parameter $i h=$h", 1e-7 + 1e-5 * max(abs($grad), abs($n)));
            }
            foreach ([0, 1] as $j) {
                $layer->GetCell($j)->applyDeltas([-0.1 * $avg[$j]]);
            }
            $layer->GetCell(0)->setBias($layer->GetCell(0)->getBias() - 0.1 * $avg[2]);
        }
    }
    $result = $actual->getNetwork()->GetLayer(0);
    foreach ([0, 1] as $j) {
        closeEnough($result->GetCell($j)->GetDna()[0], $layer->GetCell($j)->GetDna()[0], 'batch weights');
    }
    closeEnough($result->GetCell(0)->getBias(), $layer->GetCell(0)->getBias(), 'batch bias');
}
echo "Parameter gradients OK\n";
