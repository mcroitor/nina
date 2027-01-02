<?php
declare(strict_types=1);

require_once __DIR__ . '/../benchmarks/probes.php';
require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{BackpropagationTrainer, Cell, Counters, Layer, Network};
use mc\nina\activation\Sigmoid;
use mc\nina\exception\{ComputationException, LayerException, NetworkException, ValidationException};
use mc\nina\loss\MeanSquaredError;

function checkInput(bool $condition, string $message): void
{
    if (!$condition) {
        throw new RuntimeException($message);
    }
}

function expectInputError(string $class, callable $call): void
{
    try {
        $call();
    } catch (Throwable $error) {
        checkInput($error instanceof $class, "Expected $class, got " . $error::class);
        return;
    }
    throw new RuntimeException("Missing $class");
}

function inputTrainer(Layer $layer): BackpropagationTrainer
{
    return new BackpropagationTrainer(new Network('test', [$layer]), new MeanSquaredError(), 0.001);
}

$first = new Cell('a', [3, 255]);
$last = new Cell('b', [-5, 75], new Sigmoid());
$layer = new Layer('mixed', [$first, $last]);
$trainer = inputTrainer($layer);
foreach ([[1, 2], [0.0, 255.0], [1, 2.0]] as $input) {
    $raw = $input;
    $expected = [$first->Calculate($input), $last->Calculate($input)];
    checkInput($layer->Calculate($input) === $expected, 'Layer output');
    checkInput($trainer->forwardPass($input) === $expected, 'Trainer output');
    foreach ([$first, $last] as $cell) {
        checkInput($cell->getLastInputs() === array_map('mc\\byte', $raw), 'Input bytes in cache');
        checkInput($cell->getLastWeightedSum() === $cell->CalculateRaw($input), 'Cached sum');
        checkInput($cell->getLastActivation() === $cell->Calculate($input), 'Cached activation');
    }
    checkInput($input === $raw, 'Caller input changed');
}
$layer->Calculate([0, 0]);
checkInput($last->getLastInputs() === [1, 2], 'Prediction modified training cache');

foreach ([[], [1], ['bad', 0], [NAN, 0], [INF, 0], [1, 2, 3], [-1, 2], [256, 0], [0.1, 0], ['1', 0]] as $i => $bad) {
    foreach (['Calculate', 'CalculateRaw', 'ForwardPass'] as $method) {
        expectInputError(ValidationException::class, fn() => $first->$method($bad));
    }
    expectInputError($i === 0 ? ValidationException::class : LayerException::class, fn() => $layer->Calculate($bad));
    $error = $i === 0 ? ValidationException::class : NetworkException::class;
    expectInputError($error, fn() => $trainer->forwardPass($bad));
    expectInputError($error, fn() => $trainer->getNetwork()->Calculate($bad));
    expectInputError(mc\nina\exception\TrainingException::class, fn() => $trainer->trainSingle($bad, [1, 2]));
    expectInputError(mc\nina\exception\TrainingException::class, fn() => $trainer->trainBatch([[ $bad, [1, 2] ]], 1));
}
checkInput((new Cell('overflow', [255, 1]))->Calculate([2, 0]) === 255, 'Saturated activation');
expectInputError(ValidationException::class, fn() => new Cell('keyed', ['x' => 1, 'y' => 2]));
$mixed = new Layer('bad', [$first, new Cell('mismatch', [1])]);
expectInputError(LayerException::class, fn() => $mixed->Calculate([2, 0]));
expectInputError(NetworkException::class, fn() => inputTrainer($mixed)->forwardPass([2, 0]));

$custom = new class('custom', [1, 1]) extends Cell {
    public function Calculate(array $values): int { return 42; }
    public function ForwardPass(array $values): int { return 43; }
};
$mixed = new Layer('custom', [$first, $custom]);
checkInput($mixed->Calculate([1, 2]) === [255, 42], 'Calculate override');
checkInput(inputTrainer($mixed)->forwardPass([1, 2]) === [255, 43], 'ForwardPass override');

// Reuse one cell to keep the 1024 × 1024 operation count affordable on CI.
$width = 1024;
$unit = Cell::Create('unit', $width, 1);
$wide = new Layer('wide', array_map(fn() => clone $unit, range(1, $width)));
$wideTrainer = inputTrainer($wide);
$vector = array_fill(0, $width, 1);
$vector[0] = 129;
foreach ([$wide->Calculate(...), $wideTrainer->forwardPass(...)] as $run) {
    Counters::$calls['numeric'] = Counters::$calls['finite'] = 0;
    checkInput($run($vector) === array_fill(0, $width, 255), 'Wide output');
    $numeric = Counters::$calls['numeric'];
    $finite = Counters::$calls['finite'];
    checkInput($numeric === $width && $finite === 0, "numeric=$numeric finite=$finite");
}
echo "Layer and trainer: one validation per input coordinate\n";
