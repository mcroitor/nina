<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{BackpropagationTrainer, Cell, Layer, Network};
use mc\nina\activation\ReLU;
use mc\nina\exception\{NetworkException, ValidationException};
use mc\nina\loss\MeanSquaredError;
use mc\nina\optimizer\Adam;

final class CacheProbe extends Cell
{
    public int $clears = 0;
    public bool $failCleanup = false;

    public function clearCache(): void
    {
        ++$this->clears;
        if ($this->failCleanup) {
            throw new RuntimeException('cleanup failure');
        }
        parent::clearCache();
    }
}

final class FailingActivation extends ReLU
{
    public ?Throwable $failure = null;

    public function activate(float $x): float
    {
        if ($this->failure !== null) {
            throw $this->failure;
        }
        return parent::activate($x);
    }
}

function cacheFixture(): array
{
    $activation = new FailingActivation();
    $cells = [
        new CacheProbe('first', [0.5]),
        new Cell('middle', [0.5], $activation),
        new CacheProbe('last', [0.5]),
    ];
    $layers = array_map(static fn(Cell $cell) => new Layer($cell->GetName(), [$cell]), $cells);
    $trainer = new BackpropagationTrainer(new Network('cache', $layers), new MeanSquaredError(), 0.01, new Adam());
    return [$trainer, $cells, $activation];
}

function cacheCheck(bool $ok, string $message): void
{
    if (!$ok) {
        throw new RuntimeException($message);
    }
}

function expectCacheFailure(callable $call, string $class, string $reason = ''): void
{
    try {
        $call();
    } catch (Throwable $e) {
        cacheCheck($e instanceof $class && str_contains($e->getMessage(), $reason), $e->getMessage());
        return;
    }
    throw new RuntimeException("Expected $class");
}

[$trainer, $cells] = cacheFixture();
$trainer->forwardPass([1.0]);
cacheCheck($trainer->forwardPass([8.0]) === [1.0], 'Second prediction');
foreach ($cells as $index => $cell) {
    $input = 8.0 / (2 ** $index);
    cacheCheck($cell->getLastInputs() === [$input], 'Stale input');
    cacheCheck($cell->getLastWeightedSum() === $input / 2, 'Stale sum');
    cacheCheck($cell->getLastActivation() === $input / 2, 'Stale activation');
}
cacheCheck($cells[0]->clears + $cells[2]->clears === 0, 'Successful passes cleared the cache');

foreach ([new RuntimeException('middle failure'), new Error('middle failure'), null] as $failure) {
    [$trainer, $cells, $activation] = cacheFixture();
    [$control] = cacheFixture();
    $old = $trainer->forwardPass([1.0]);
    $before = $trainer->getNetwork()->Json();
    $activation->failure = $failure;
    if ($failure === null) {
        expectCacheFailure(fn() => $trainer->forwardPass([]), ValidationException::class);
    } else {
        $class = $failure instanceof Error ? Error::class : NetworkException::class;
        expectCacheFailure(fn() => $trainer->forwardPass([2.0]), $class, 'middle failure');
    }
    foreach ($cells as $cell) {
        foreach (['getLastInputs', 'getLastWeightedSum', 'getLastActivation'] as $method) {
            expectCacheFailure(fn() => $cell->$method(), NetworkException::class);
        }
    }
    expectCacheFailure(fn() => $trainer->backwardPass($old, [0.0]), NetworkException::class);
    cacheCheck($trainer->getNetwork()->Json() === $before, 'Partial update after failed forward pass');
    $activation->failure = null;
    foreach ([$trainer, $control] as $model) {
        $model->backwardPass($model->forwardPass([4.0]), [0.0]);
    }
    cacheCheck($trainer->getNetwork()->Json() === $control->getNetwork()->Json(), 'Recovery mismatch');
}
// A stale output cell could update its weights before a cleared hidden cell is read.
[$trainer, $cells, $activation] = cacheFixture();
$old = $trainer->forwardPass([1.0]);
$before = $trainer->getNetwork()->Json();
$cells[2]->failCleanup = true;
$activation->failure = new RuntimeException('original failure');
expectCacheFailure(fn() => $trainer->forwardPass([2.0]), NetworkException::class, 'original failure');
expectCacheFailure(fn() => $trainer->backwardPass($old, [0.0]), NetworkException::class);
cacheCheck($trainer->getNetwork()->Json() === $before, 'Stale output updated before a hidden cache check');
echo "Forward cache: replacement, invalidation and recovery passed\n";
