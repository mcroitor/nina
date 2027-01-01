<?php
declare(strict_types=1);

namespace NinaBench;

use mc\nina\{BackpropagationTrainer, Cell, Counters, Layer, Network};
use mc\nina\loss\MeanSquaredError;
use mc\nina\optimizer\{Adam, RMSprop, SGD};

final class ProbeCell extends Cell
{
    public ?int $writePeak = null;

    public function clearCache(): void
    {
        ++Counters::$calls['clear'];
        parent::clearCache();
    }

    public function applyDeltas(array $deltas): void
    {
        if (!function_exists('memory_reset_peak_usage')) {
            parent::applyDeltas($deltas);
            return;
        }
        memory_reset_peak_usage();
        $base = memory_get_usage(false);
        parent::applyDeltas($deltas);
        $this->writePeak = memory_get_peak_usage(false) - $base;
    }
}

final class ProbeTrainer extends BackpropagationTrainer
{
    public function forwardPass(array $input): array
    {
        ++Counters::$calls['forward'];
        return parent::forwardPass($input);
    }

    public function computeGradients(array $input, array $expected): array
    {
        ++Counters::$calls['gradients'];
        return parent::computeGradients($input, $expected);
    }
}

final class ProbeAdam extends Adam
{
    protected function applyRegularization(int $gradient, int $weight): int
    {
        ++Counters::$calls['regularization'];
        return parent::applyRegularization($gradient, $weight);
    }
}

function diagnose(): array
{
    $layer = new Layer('out', [new ProbeCell('a', [2, 2]), new ProbeCell('b', [2, 2])]);
    $trainer = new ProbeTrainer(new Network('bench', [$layer]), new MeanSquaredError(), 0.001, new ProbeAdam());
    $zero = array_fill_keys(array_keys(Counters::$calls), 0);
    $standard = new Layer('standard', [new Cell('a', [2, 2]), new Cell('b', [2, 2])]);
    Counters::$calls = $zero;
    $standard->Calculate([1, 2]);
    $result['layer'] = Counters::$calls;
    Counters::$calls = $zero;
    $trainer->trainBatch(array_fill(0, 5, [[1, 2], [0, 0]]), 2, null, 2);
    $result['training'] = Counters::$calls;
    // Exercise each probe directly even after production stops calling it.
    Counters::$calls = $zero;
    \mc\nina\is_numeric(1);
    \mc\nina\is_finite(1);
    \mc\nina\array_chunk([1], 1);
    \mc\nina\array_map(null, [1]);
    \mc\nina\array_fill(0, 2, 0);
    $layer->GetCell(0)->clearCache();
    $trainer->computeGradients([1, 2], [0, 0]);
    $trainer->setL1Regularization(0.001);
    $trainer->trainSingle([1, 2], [0, 0]);
    $result['probe_control'] = Counters::$calls;
    return $result;
}

function cow(int $n, string $path, bool $held, string $optimizer): int
{
    $opt = new $optimizer();
    // The dot product wraps to zero for these widths; keep ReLU's derivative active.
    $cell = new ProbeCell('out', array_fill(0, $n, 64), bias: 2);
    $values = array_fill(0, $n, 1);
    if ($path === 'trainer') {
        $hidden = [];
        for ($i = 0; $i < $n; ++$i) {
            $hidden[] = new Cell("h$i", [1]);
        }
        $net = new Network('bench', [new Layer('h', $hidden), new Layer('o', [$cell])]);
        $trainer = new BackpropagationTrainer($net, new MeanSquaredError(), 1, $opt);
    }
    // Warm up stateful optimizers before the measured update.
    for ($step = $path === 'direct' ? 1 : 0; $step <= 1; ++$step) {
        $snapshot = $cell->GetDna();
        $old = $snapshot[0];
        if (!$held) {
            unset($snapshot);
        }
        match ($path) {
            'direct' => $cell->applyDeltas($values),
            'update' => $opt->update($cell, $values, 1),
            'trainer' => $trainer->backwardPass($trainer->forwardPass([1]), [10 + 14 * $step]),
        };
        if ($cell->GetValue(0) === $old || ($held && $snapshot !== array_fill(0, $n, $old))
            || ($path === 'direct' && $cell->GetDna() !== array_fill(0, $n, 65))) {
            throw new \RuntimeException("COW control failed: $optimizer $path step=$step old=$old new={$cell->GetValue(0)}");
        }
        unset($snapshot);
    }
    return $cell->writePeak ?? throw new \RuntimeException('COW measurements require PHP >= 8.2');
}

function cowSuite(): array
{
    $result = [];
    foreach ([4096, 32768, 65536] as $n) {
        $path = $n === 4096 ? 'trainer' : 'update';
        foreach ([false, true] as $held) {
            $mode = $held ? 'held' : 'free';
            $result["direct.$n.$mode"] = cow($n, 'direct', $held, SGD::class);
            foreach ([SGD::class, RMSprop::class, Adam::class] as $class) {
                $name = (new \ReflectionClass($class))->getShortName();
                $result["$path.$n.$mode.$name"] = cow($n, $path, $held, $class);
            }
        }
    }
    return $result;
}
