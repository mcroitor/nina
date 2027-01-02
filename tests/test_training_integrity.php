<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\exception\{ComputationException, NetworkException, TrainingException, ValidationException};
use mc\nina\vector\SparseVector;

function ensureIntegrity(bool $condition, string $message): void
{
    if (!$condition) {
        throw new RuntimeException($message);
    }
}

function rejectsUpdate(string $class, callable $action): void
{
    try {
        $action();
    } catch (Throwable $error) {
        if (!$error instanceof $class) {
            throw $error;
        }
        return;
    }
    throw new RuntimeException("Expected $class");
}

// Equal cell counts do not imply compatible weight counts.
$first = new Layer('first', [new Cell('a', [1])]);
$bad = new Layer('bad', [new Cell('b', [2, 3])]);
rejectsUpdate(NetworkException::class, fn() => new Network('bad', [$first, $bad]));
rejectsUpdate(NetworkException::class, fn() => new Network('mixed', [
    new Layer('mixed', [new Cell('a', [1]), new Cell('b', [1, 2])]),
]));
$ordered = new Network('ordered', [
    9 => new Layer('pair', [4 => new Cell('a', [2]), 7 => new Cell('b', [3])]),
    2 => new Layer('out', [new Cell('c', [1, 2])]),
]);
ensureIntegrity($ordered->Calculate([1]) === [8] && $ordered->GetLayer(0)->GetSize() === 2, 'Layer order');

// Equal predictions, different inputs: comparing just the output would miss this.
$cell = new Cell('x', [10, 10]);
$net = new Network('n', [new Layer('l', [$cell])]);
$a = new BackpropagationTrainer($net, new MeanSquaredError(), 0.5);
$b = new BackpropagationTrainer($net, new MeanSquaredError(), 0.5);
$p = $a->forwardPass([1, 0]);
ensureIntegrity($b->forwardPass([0, 1]) === $p, 'Cache fixture');
rejectsUpdate(NetworkException::class, fn() => $a->backwardPass($p, [11]));
ensureIntegrity($cell->GetDna() === [10, 10], 'Stale updates');
$b->backwardPass($p, [11]);
ensureIntegrity($cell->GetDna() === [10, 11], 'Valid second trainer');
$a->forwardPass([1, 0]);
$cell->setDna([30, 11]);
rejectsUpdate(NetworkException::class, fn() => $a->lossFromLastForward([10]));
$p = $a->forwardPass([1, 0]);
$cell->ForwardPass([0, 1]);
rejectsUpdate(NetworkException::class, fn() => $a->backwardPass($p, [31]));

// Rejection must leave moments, time step and parameters at their original values.
foreach ([new Adam(), new SGD(momentum: 0.9), new RMSprop()] as $prototype) {
    foreach ([[0, 0], [1, 1]] as $next) {
        $opt = clone $prototype;
        $control = clone $prototype;
        $subject = new Cell('row', [100, 100], null, 50);
        $reference = clone $subject;
        rejectsUpdate(ValidationException::class, fn() => $opt->updateWithBias($subject, [10, 'bad'], 1, 1));
        rejectsUpdate(ComputationException::class, fn() => $opt->updateWithBias($subject, [10, INF], 1, 1));
        rejectsUpdate(ValidationException::class, fn() => $opt->updateWithBias($subject, [0 => 10, 2 => 1], 1, 1));
        ensureIntegrity($subject->toArray() === $reference->toArray(), 'Rejected row changed parameters');
        $opt->updateWithBias($subject, $next, 1, 1);
        $control->updateWithBias($reference, $next, 1, 1);
        ensureIntegrity($subject->toArray() === $reference->toArray(), $opt->getName() . ' state changed');
    }
}

$snapshot = $net->Json();
foreach ([false, true] as $sparse) {
    $method = $sparse ? 'trainSparseBatch' : 'trainBatch';
    $input = $sparse ? new SparseVector(2, [0 => 1]) : [1, 0];
    $valid = [$input, [31]];
    $invalid = [[$input, [256]], [$input, [-1]], [$input, [1.5]], [$input, [NAN]],
        [$input, [0, 1]], [$input, [1 => 0]], [$sparse ? new SparseVector(1, []) : [1], [31]]];
    if (!$sparse) {
        $invalid[] = [[1, INF], [31]];
        $invalid[] = [[1, 'bad'], [31]];
    }
    foreach ($invalid as $pair) {
        foreach ([1, 2] as $size) {
            rejectsUpdate(TrainingException::class, fn() => $a->$method([$valid, $valid, $pair], 1, null, $size));
            ensureIntegrity($net->Json() === $snapshot && !$a->getLossHistory(), 'Partial batch');
        }
    }
    foreach ([NAN, INF, -INF, -1] as $limit) {
        rejectsUpdate(ValidationException::class, fn() => $a->$method([$valid], 1, $limit));
        ensureIntegrity($net->Json() === $snapshot, 'Invalid threshold');
    }
}
ensureIntegrity($cell->getBias() === 1, 'Previous update changed bias');
ensureIntegrity($a->trainBatch([[[0, 0], [2]]], 2, 0) === [1, 0], 'Zero threshold or recovery');
ensureIntegrity($cell->getBias() === 2 && $cell->GetDna() === [30, 11], 'Bias-only recovery');
echo "Training integrity: dimensions, cache ownership, optimizer state and batch validation passed\n";
