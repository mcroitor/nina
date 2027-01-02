<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{BackpropagationTrainer, Cell, Layer, Network};
use mc\nina\exception\{NetworkException, TrainingException};
use mc\nina\loss\MeanSquaredError;
use mc\nina\optimizer\{Adam, SGD, RMSprop};
use mc\nina\vector\SparseVector;

function transactionCheck(bool $ok, string $reason): void
{
    if (!$ok) {
        throw new RuntimeException($reason);
    }
}

function transactionModel(): Network
{
    return new Network('net', [new Layer('layer', [
        Cell::fromSignedWeights('a', [0], bias: 10),
        Cell::fromSignedWeights('b', [127], bias: 10),
    ])]);
}

foreach ([new SGD(), new SGD(0.7, true), new Adam(), new RMSprop(momentum: 0.5)] as $prototype) {
    foreach (['single', 'batch', 'manual'] as $method) {
        $optimizer = clone $prototype;
        $t = new BackpropagationTrainer(transactionModel(), new MeanSquaredError(), 0.25, $optimizer);
        $control = new BackpropagationTrainer(transactionModel(), new MeanSquaredError(), 0.25, clone $prototype);
        // Seed optimizer state but keep the first weight at effective zero.
        foreach ([$t, $control] as $trainer) {
            $trainer->trainSingle([0], [11, 11]);
        }
        $before = $t->getNetwork()->Json();
        $history = $t->getLossHistory();
        $optimizer->setWeightDecay(1e17);
        $p = $t->forwardPass([1]);
        try {
            match ($method) {
                'single' => $t->trainSingle([1], [20, 137]),
                'batch' => $t->trainBatch(array_fill(0, 2, [[1], [20, 137]]), 1, null, 2),
                'manual' => $t->backwardPass($p, [20, 137]),
            };
            throw new RuntimeException('Overflow in the second row accepted');
        } catch (TrainingException|mc\nina\exception\ComputationException $e) {
            transactionCheck(str_contains($e->getMessage(), 'gradient'), $e->getMessage());
        }
        transactionCheck($t->getNetwork()->Json() === $before && $history === $t->getLossHistory()
            && $t->getOptimizer() === $optimizer, "Partial update: $method");
        try {
            $t->lossFromLastForward([20, 137]);
            throw new RuntimeException('Failed update retained trainer cache');
        } catch (NetworkException) {}
        $optimizer->setWeightDecay(0);
        for ($i = 0; $i < 20; ++$i) {
            $target = [$i % 2 ? 9 : 11, 130 + $i % 5];
            $t->trainSingle([1], $target);
            $control->trainSingle([1], $target);
            transactionCheck($t->getNetwork()->Json() === $control->getNetwork()->Json(),
                "{$optimizer->getName()} diverged after $method failure at step $i");
        }
    }

    foreach (['l1' => 0.1, 'weightDecay' => 0.001] as $parameter => $value) {
        $optimizer = clone $prototype;
        $parameter === 'l1' ? $optimizer->setL1($value) : $optimizer->setWeightDecay($value);
        $cell = Cell::fromSignedWeights('reg', [-100, 0, 100], bias: 100);
        for ($i = 0; $i < 100; ++$i) {
            $optimizer->updateWithBias($cell, [0, 0, 0], 0, 0.1);
        }
        [$left, $zero, $right] = $cell->GetDna();
        transactionCheck($left > 28 && $right < 228 && $zero === 128 && $cell->getBias() === 100,
            "Weak $parameter lost or applied to bias: {$optimizer->getName()}");
        if ($optimizer instanceof SGD && !$optimizer->getMomentum()) {
            transactionCheck([$left, $right] === [29, 227], 'SGD must accumulate subunit penalties');
        }
    }
}

$regularized = new SGD(weightDecay: 0.001);
$weight = new Cell('unsigned', [100], bias: 25);
for ($i = 0; $i < 5; ++$i) {
    $regularized->updateWithBias($weight, [0], 1, 1);
}
transactionCheck($weight->GetDna() === [99] && $weight->getBias() === 20,
    'Weak L2 must accumulate without rescaling the bias gradient');

// The last cell fails after writing. Restore it and the first layer, including sparse and bias steps.
foreach ([false, true] as $sparse) {
    $first = Cell::fromSignedWeights('first', [1, 2, 3], bias: 4);
    $last = new class('last', [1], bias: 1) extends Cell {
        public function setBias(int $bias): void
        {
            parent::setBias($bias);
            throw new RuntimeException('simulated failure after bias write');
        }
    };
    $net = new Network('rollback', [new Layer('first', [$first]), new Layer('last', [$last])]);
    $t = new BackpropagationTrainer($net, new MeanSquaredError(), 0.25);
    $before = $net->Json();
    try {
        $sparse ? $t->trainSparseSingle(new SparseVector(3, [1 => 2]), [30]) : $t->trainSingle([0, 2, 0], [30]);
        throw new LogicException('Expected write failure');
    } catch (RuntimeException|TrainingException $e) {
        transactionCheck(str_contains($e->getMessage(), 'simulated failure'), $e->getMessage());
    }
    transactionCheck($before === $net->Json() && !$t->getLossHistory(), 'Incomplete rollback after bias write');
}
echo "Optimizer rollback and weak regularization passed\n";
