<?php
declare(strict_types=1);

function stats(array $values): array
{
    sort($values, SORT_NUMERIC);
    return ['median' => $values[intdiv(count($values), 2)], 'min' => min($values), 'max' => max($values)];
}

function measure(Closure $run, int $iterations): array
{
    memory_reset_peak_usage();
    $base = memory_get_usage();
    $start = hrtime(true);
    for ($i = 0; $i < $iterations; ++$i) {
        $run($i);
    }
    $ns = (hrtime(true) - $start) / $iterations;
    $peak = memory_get_peak_usage();
    return ['ns' => $ns, 'base_bytes' => $base, 'peak_bytes' => $peak, 'growth_bytes' => $peak - $base];
}

function pairs(Closure $a, Closure $b, int $iterations): array
{
    $rows = [];
    $diff = [];
    for ($i = 0; $i < 5; ++$i) {
        $order = $i % 2 ? 'BA' : 'AB';
        $row = ['order' => $order];
        foreach (str_split($order) as $key) {
            $row[$key] = measure($key === 'A' ? $a : $b, $iterations);
        }
        $rows[] = $row;
        $diff[] = $row['A']['ns'] - $row['B']['ns'];
    }
    return [
        'A_ns' => stats(array_column(array_column($rows, 'A'), 'ns')),
        'B_ns' => stats(array_column(array_column($rows, 'B'), 'ns')),
        'A_minus_B_ns' => stats($diff),
        'samples' => $rows,
    ];
}
