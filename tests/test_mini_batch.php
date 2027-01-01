<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{BackpropagationTrainer, Cell, Layer, Network};
use mc\nina\activation\Sigmoid;
use mc\nina\exception\TrainingException;
use mc\nina\loss\MeanSquaredError;
use mc\nina\optimizer\Adam;

final class CountingTrainer extends BackpropagationTrainer
{
    public int $passes = 0;
    public array $inputs = [];

    public function forwardPass(array $input): array
    {
        ++$this->passes;
        $this->inputs[] = $input;
        return parent::forwardPass($input);
    }
}

final class RecordingAdam extends Adam
{
    public array $updates = [];

    public function updateWithBias(Cell $cell, array $gradients, int $biasGradient, float $learningRate): void
    {
        parent::updateWithBias($cell, $gradients, $biasGradient, $learningRate);
        $this->updates[] = [$cell->GetName(), $gradients, $cell->GetDna(), $biasGradient, $cell->getBias()];
    }
}

function miniNetwork(): Network
{
    return new Network('mini', [
        new Layer('hidden', [
            new Cell('a', [125, -120], new Sigmoid()),
            new Cell('b', [-112, 132], new Sigmoid()),
        ]),
        new Layer('output', [new Cell('c', [4, 6])]),
    ]);
}

function checkMini(bool $ok, string $message): void
{
    if (!$ok) {
        throw new RuntimeException($message);
    }
}

$data = [
    [[0, 1], [1]], [[1, 0], [0]], [[1, 1], [1]], [[0, 0], [0]], [[2, 8], [4]],
];
$loss = new MeanSquaredError();
$trainer = new CountingTrainer(miniNetwork(), $loss, 0.01);
$before = $trainer->getNetwork()->Json();
$trainer->forwardPass($data[0][0]);
$gradients = $trainer->computeGradients(...$data[1]);
$fresh = new CountingTrainer(miniNetwork(), $loss, 0.01);
checkMini($trainer->passes === 2 && $gradients === $fresh->computeGradients(...$data[1]), 'Stale cache');
checkMini($trainer->getNetwork()->Json() === $before, 'Weights changed');

function compareBatch(array $data, int $size, ?float $clipValue, ?float $clipNorm): void
{
    $loss = new MeanSquaredError();
    $actual = new RecordingAdam();
    $trainer = new CountingTrainer(miniNetwork(), $loss, 1, $actual);
    $trainer->setClipValue($clipValue);
    $trainer->setClipNorm($clipNorm);
    $losses = $trainer->trainBatch($data, 2, null, $size);
    checkMini($trainer->passes === 10, "batch=$size: expected 10 forward passes, got $trainer->passes");
    checkMini(count($actual->updates) === 6 * (int) ceil(5 / $size), "batch=$size: update count");
    if ($size === 1) {
        return;
    }

    // Reference: evaluate loss and public gradients independently, as before OPT-01.
    $network = miniNetwork();
    $expected = new RecordingAdam();
    $reference = new BackpropagationTrainer($network, $loss, 0.01, $expected);
    $reference->setClipValue($clipValue);
    $reference->setClipNorm($clipNorm);
    foreach ($losses as $epoch => $value) {
        $sum = 0.0;
        foreach (array_chunk($data, $size) as $batch) {
            $totals = [];
            foreach ($batch as [$input, $target]) {
                $sum += $loss->calculate($reference->forwardPass($input), $target);
                $parameters = $reference->computeParameterGradients($input, $target);
                foreach ($parameters['weights'] as $l => $layer) {
                    foreach ($layer as $c => $row) {
                        $row[] = $parameters['biases'][$l][$c];
                        foreach ($row as $w => $g) {
                            $totals[$l][$c][$w] = ($totals[$l][$c][$w] ?? 0) + ($g < 128 ? $g : $g - 256);
                        }
                    }
                }
            }
            ksort($totals);
            foreach ($totals as $l => $layer) {
                foreach ($layer as $c => $row) {
                    $avg = array_map(static fn($g) => (int) round($g / count($batch)), $row);
                    // Match the original second clipping stage after averaging.
                    if ($clipValue !== null) {
                        $avg = array_map(static fn($g) => max(-$clipValue, min($g, $clipValue)), $avg);
                    }
                    if ($clipNorm !== null) {
                        $norm = ceil(sqrt(array_sum(array_map(static fn($g) => $g * $g, $avg))));
                        if ($norm > $clipNorm) {
                            $scale = $clipNorm / $norm;
                            $avg = array_map(static fn($g) => $g * $scale, $avg);
                        }
                    }
                    $avg = array_map(static fn($g) => (int) $g & 255, $avg);
                    $db = array_pop($avg);
                    $expected->updateWithBias($network->GetLayer($l)->GetCell($c), $avg, $db, 1);
                }
            }
        }
        checkMini($value === (int) round($sum / count($data)), "batch=$size epoch=$epoch: loss mismatch");
    }
    checkMini($actual->updates === $expected->updates, "batch=$size value=$clipValue norm=$clipNorm: gradients or weights changed");
}

foreach ([1, 2, 3, 5, 8] as $size) {
    compareBatch($data, $size, null, null);
    compareBatch($data, $size, 8, null);
    compareBatch($data, $size, null, 5);
    compareBatch($data, $size, 8, 5);
}

// Rows have lengths 3 and 2. A retained optimizer argument must not be
// overwritten by the zero-gradient remainder of the batch.
$network = new Network('uneven', [
    new Layer('hidden', [new Cell('x', [1, 0, 0]), new Cell('y', [0, 1, 0])]),
    new Layer('output', [new Cell('z', [1, 2])]),
]);
$optimizer = new RecordingAdam();
$trainer = new CountingTrainer($network, $loss, 0.01, $optimizer);
$trainer->trainBatch([[[1, 1, 1], [2]], [[2, 1, 0], [2]], [[0, 0, 0], [0]]], 1, null, 2);
checkMini(array_column($optimizer->updates, 1) === [
    [5, 3, 1], [10, 6, 2], [5, 3],
    [0, 0, 0], [0, 0, 0], [0, 0],
], 'Averaging mixed row lengths or reusing the buffer changed recorded gradients');

// Batch boundaries must depend on insertion order, not on the external keys.
$datasets = [
    $data,
    array_combine([42, -1, 100, 0, 7], $data),
    array_combine(['z', 'b', 'x', 'a', 'end'], $data),
];
foreach ([1 => 5, 2 => 3, 3 => 2, 5 => 1, 8 => 1] as $size => $updates) {
    $baseline = null;
    foreach ($datasets as $examples) {
        $optimizer = new RecordingAdam();
        $trainer = new CountingTrainer(miniNetwork(), $loss, 0.01, $optimizer);
        $losses = $trainer->trainBatch($examples, 3, 255, $size);
        checkMini(count($losses) === 1 && $trainer->getCurrentEpoch() === 0, "batch=$size: early stopping");
        checkMini($trainer->inputs === array_column($data, 0), "batch=$size: input order");
        checkMini(count($optimizer->updates) === 3 * $updates, "batch=$size: wrong number of updates");
        $baseline ??= [$losses, $optimizer->updates];
        checkMini([$losses, $optimizer->updates] === $baseline, "batch=$size: key-dependent result");
    }
}
$invalid = $data;
$invalid['last'] = [[1, 0]];
$optimizer = new RecordingAdam();
$trainer = new CountingTrainer(miniNetwork(), $loss, 0.01, $optimizer);
try {
    $trainer->trainBatch($invalid, 1, null, 2);
    throw new RuntimeException('Invalid final example accepted');
} catch (TrainingException $e) {
    checkMini($trainer->passes === 0 && !$optimizer->updates, 'Training started before validation completed');
}
echo "Mini-batch forward passes, gradients, losses and Adam updates: passed\n";
