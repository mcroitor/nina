<?php
declare(strict_types=1);

namespace NinaBench;

function median(array $values): float
{
    sort($values, SORT_NUMERIC);
    $n = count($values);
    if (!$n) {
        throw new \InvalidArgumentException('Empty series');
    }
    return ($values[intdiv($n - 1, 2)] + $values[intdiv($n, 2)]) / 2;
}

function summary(array $values): array
{
    return ['median' => median($values), 'min' => min($values), 'max' => max($values)];
}

function compare(array $aa, array $ab, float $resolution, bool $higherBetter = false): array
{
    $diff = static fn(array $p) => $p[1] - $p[0];
    $threshold = max($resolution, max(array_map('abs', array_map($diff, $aa))));
    $before = summary(array_column($ab, 0));
    $after = summary(array_column($ab, 1));
    $delta = median(array_map($diff, $ab));
    $gain = $higherBetter ? $delta : -$delta;
    return [
        'before' => $before, 'after' => $after, 'paired_delta' => $delta,
        'percent' => $before['median'] == 0 ? null : 100 * $delta / $before['median'],
        'threshold' => $threshold,
        'result' => abs($gain) <= $threshold ? 'inconclusive' : ($gain > 0 ? 'gain' : 'regression'),
    ];
}

/** Linux powercap exposes cumulative microjoules. Only count package domains. */
function packages(string $root): array
{
    $paths = [];
    foreach (glob("$root/*/name") ?: [] as $file) {
        $name = trim((string) @file_get_contents($file));
        if (preg_match('/^package-\d+$/', $name)) {
            $paths[$name] = dirname($file) . '/energy_uj';
        }
    }
    ksort($paths);
    return $paths;
}

function readings(array $paths): array
{
    $result = [];
    foreach ($paths as $name => $file) {
        $value = trim((string) @file_get_contents($file));
        if (!ctype_digit($value)) {
            return [];
        }
        $result[$name] = (int) $value;
    }
    return $result;
}

function energy(array $start, array $end): array
{
    if (!$start || array_keys($start) !== array_keys($end)) {
        return ['status' => 'not_run', 'reason' => 'No readable package counters'];
    }
    $raw = ['start_uj' => $start, 'end_uj' => $end];
    foreach ($start as $name => $value) {
        if ($end[$name] <= $value) {
            return $raw + ['status' => 'failed', 'reason' => "Stalled or wrapped counter: $name"];
        }
    }
    return $raw + ['status' => 'measured', 'joules' => (array_sum($end) - array_sum($start)) / 1e6];
}
