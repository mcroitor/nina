<?php
declare(strict_types=1);

require __DIR__ . '/../src/autoload.php';

use mc\nina\{BackpropagationTrainer as Trainer, Cell, Layer, Network};
use mc\nina\activation\{ReLU, Softmax};
use mc\nina\exception\NinaException;
use mc\nina\loss\{MeanSquaredError, CrossEntropy};
use mc\nina\optimizer\{Adam, RMSprop, SGD};
use mc\nina\schedule\StepDecaySchedule;
use mc\nina\vector\SparseVector;

function verify(bool $ok, string $message): void
{
    if (!$ok) {
        throw new RuntimeException($message);
    }
}

function rejected(callable $action, string $reason = ''): void
{
    try {
        $action();
    } catch (NinaException $e) {
        verify(str_contains($e->getMessage(), $reason), $e->getMessage());
        return;
    }
    throw new RuntimeException("Expected rejection: $reason");
}

$cell = new Cell('x', [1, 2, 3], new ReLU(), 1);
$net = new Network('manual', [new Layer('first', [$cell])]);
$trainer = new Trainer($net, new MeanSquaredError(), 0.25);
$x = new SparseVector(3, [1 => 2]);
$snapshot = $cell->GetDna();
verify($trainer->forwardPass($x->toDense()) === [5], 'ST-A prediction');
$g = $trainer->computeSparseParameterGradients($x, [4]);
verify($g['weights'][0][0]->toDense() === [0, 4, 0] && $g['biases'] === [[2]], 'ST-A gradients');
verify($cell->getLastWeightedSum() === 5 && $cell->getLastActivation() === 5, 'ST-C logits');
rejected(fn() => $cell->getLastInputs());
rejected(fn() => $trainer->backwardPass([5], [4]));
verify($trainer->trainSparseSingle($x, [4]) === 1, 'ST-A loss');
verify($snapshot === [1, 2, 3] && $cell->GetDna() === [1, 1, 3] && $cell->getBias() === 0, 'ST-A SGD');
$trainer->forwardPass($x->toDense());
rejected(fn() => $trainer->trainSparseSingle(new SparseVector(3, [2 => 255]), [256]));
rejected(fn() => $cell->getLastInputs());
rejected(fn() => $trainer->backwardPass([4.], [4]));
$trainer->backwardPass($trainer->forwardPass($x->toDense()), [2]);
$before = $net->Json();
$trainer->trainSparseBatch([[$x, [1]], [$x, [3]]], 1, null, 2);
verify($before === $net->Json(), 'ST-B cancellation');

function model(bool $deep): Network
{
    $layers = [new Layer('first', [
        new Cell('a', [1, 4, -2], new Softmax(), 1),
        new Cell('b', [-3, 6, 3], new Softmax()),
    ])];
    if ($deep) {
        $layers[] = new Layer('output', [
            new Cell('c', [5, 1], new Softmax(), -1),
            new Cell('d', [2, 7], new Softmax(), 2),
        ]);
    }
    return new Network('test', $layers);
}

function checkSparseChain(Trainer $t, SparseVector $x, array $g): void
{
    // A sub-byte perturbation disappears. Check dw = db * input in the byte ring.
    $delta = $g['biases'][0][0];
    verify(is_int($delta), 'ST-C integer bias gradient');
    foreach ($x->toDense() as $i => $value) {
        verify($g['weights'][0][0][$i] === ($delta * $value) % 256, "ST-C derivative $i");
    }
}

$dense = $sparse = [];
foreach ([[2 => 1], [], [0 => -1], [2 => 2, 1 => 0.5], [1 => 1]] as $i => $values) {
    $input = new SparseVector(3, $values);
    $target = [$i % 2, 1 - $i % 2];
    $dense["item$i"] = [$input->toDense(), $target];
    $sparse["item$i"] = [$input, $target];
}
foreach ([new MeanSquaredError(), new CrossEntropy()] as $loss) {
    foreach ([false, true] as $deep) {
        foreach ([false, true] as $clip) {
            foreach ([1, 2, 3, 8] as $batch) {
                $new = static function () use ($deep, $loss, $clip): Trainer {
                    $t = new Trainer(model($deep), $loss, 0.1, null, new StepDecaySchedule(1));
                    if ($clip) {
                        $t->setClipValue(20);
                        $t->setClipNorm(12);
                    }
                    return $t;
                };
                $a = $new();
                $b = $new();
                $compare = static function () use ($a, $b): void {
                    verify($a->getNetwork()->Json() === $b->getNetwork()->Json(), 'ST-B parameters');
                    verify($a->getLossHistory() === $b->getLossHistory(), 'ST-B history');
                };
                for ($epoch = 0; $epoch < 2; ++$epoch) {
                    foreach (array_chunk($sparse, $batch, true) as $chunk) {
                        foreach ($chunk as $key => [$v, $y]) {
                            verify($a->getNetwork()->Calculate($v->toDense()) === $b->getNetwork()->calculateSparse($v), 'ST-B prediction');
                            $g = $b->computeSparseParameterGradients($v, $y);
                            $g['weights'][0] = array_map(fn($r) => $r->toDense(), $g['weights'][0]);
                            verify($g === $a->computeParameterGradients(...$dense[$key]), 'ST-B gradients');
                            if (!$clip) {
                                checkSparseChain($b, $v, $g);
                            }
                        }
                        verify($a->trainBatch(array_intersect_key($dense, $chunk), 1, null, $batch)
                            === $b->trainSparseBatch($chunk, 1, null, $batch), 'ST-B batch loss');
                        $compare();
                    }
                }
                verify($a->trainBatch($dense, 2, null, $batch) === $b->trainSparseBatch($sparse, 2, null, $batch), 'ST-B schedule');
                $compare();
                verify(count($b->trainSparseBatch($sparse, 3, 255, $batch)) === 1, 'ST-B early stop');
            }
        }
    }
}

$trainer = new Trainer(model(true), new CrossEntropy(), 0.05);
$before = $trainer->getNetwork()->Json();
foreach ([new Adam(), new RMSprop(), new SGD(0.5), new SGD(0, true), new SGD(l1: 0.1),
    new SGD(weightDecay: 0.1), new class extends SGD {}] as $o) {
    $trainer->setOptimizer($o);
    $trainer->computeSparseParameterGradients($x, [1, 0]);
    rejected(fn() => $trainer->trainSparseBatch($sparse, 2), 'trainBatch');
    rejected(fn() => $trainer->trainSparseSingle($x, [1, 0]), 'trainBatch');
}
$trainer->setOptimizer(new SGD());
foreach ([[new SparseVector(4, []), [1, 0]], [[], [0, 1]], [$x, [NAN, 1]], [$x, [1]], [$x, [1, -1]]] as $bad) {
    rejected(fn() => $trainer->trainSparseBatch([...$sparse, $bad], 1, null, 2));
}
verify($trainer->getNetwork()->Json() === $before, 'ST-D no writes');
echo "ST-A through ST-D passed\n";
