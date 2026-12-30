<?php
declare(strict_types=1);

use mc\nina\{Cell, Layer, Network};
use mc\nina\activation\ReLU;
use mc\nina\vector\SparseVector;

require_once __DIR__ . '/../src/autoload.php';

if ($argc !== 1) {
    $help = $argc === 2 && $argv[1] === '--help';
    fwrite($help ? STDOUT : STDERR, "Usage: php -n benchmarks/sparse-input.php [--help]\n"
        . "Runs all 28 cases; prints JSON to stdout. Optional metadata: NINA_REVISION, NINA_CPU.\n");
    exit($help ? 0 : 2);
}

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
        $run();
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

function scenario(array $shape): array
{
    [$d, $h] = $shape;
    $relu = new ReLU();
    $layers = $weights = [];
    foreach (array_slice($shape, 1) as $l => $width) {
        $cells = [];
        for ($j = 0; $j < $width; ++$j) {
            $row = [];
            for ($i = 0; $i < $shape[$l]; ++$i) {
                $row[] = mt_rand(-100, 100) / 1000;
            }
            $cell = new Cell("c$j", $row, $relu, 0.125);
            $cells[] = $cell;
            $weights[$l][] = $cell->GetDna();
        }
        $layers[] = new Layer("l$l", $cells);
    }
    $net = new Network('bench', $layers);
    $indices = range(0, $d - 1);
    shuffle($indices);
    $cases = [];
    $firstLoss = ['dense' => null, 'loop' => null];
    foreach ([0, 1, 16, 64, 256, intdiv($d, 2), $d] as $k) {
        $map = [];
        foreach (array_slice($indices, 0, $k) as $i) {
            $map[$i] = mt_rand(1, 100) / 100;
        }
        $prepare = fn() => new SparseVector($d, $map);
        $x = $prepare();
        $values = $x->toDense();
        $dense = fn() => $net->Calculate($values);
        $sparse = fn() => $net->calculateSparse($x);
        $full = fn() => $net->calculateSparse($prepare());
        $loop = static function () use ($weights, $values, $relu): array {
            $input = $values;
            foreach ($weights as $matrix) {
                $out = [];
                $size = count($input);
                foreach ($matrix as $row) {
                    $sum = 0.125;
                    for ($i = 0; $i < $size; ++$i) {
                        $sum += $input[$i] * $row[$i];
                    }
                    $out[] = $relu->activate($sum);
                }
                $input = $out;
            }
            return $input;
        };
        $expected = $dense();
        foreach ([$loop, $dense, $sparse, $full] as $run) {
            if ($run() !== $expected) {
                throw new RuntimeException("Prediction mismatch: D=$d H=$h K=$k");
            }
        }
        $n = max(2, intdiv(100000, $d * $h));
        $short = max($n, min(500, intdiv(25000, ($k + 1) * $h)));
        $case = ['K' => $k, 'iterations' => $n, 'short_iterations' => $short];
        foreach (['dense' => $dense, 'loop' => $loop] as $name => $reference) {
            $aa = pairs($reference, $reference, $n);
            $ab = pairs($reference, $sparse, $n);
            $noise = max(abs($aa['A_minus_B_ns']['min']), abs($aa['A_minus_B_ns']['max']));
            $delta = $ab['A_minus_B_ns']['median'];
            $status = abs($delta) <= $noise ? 'uncertain' : ($delta > 0 ? 'faster' : 'slower');
            if ($status === 'slower') {
                $firstLoss[$name] ??= $k;
            }
            $case[$name] = compact('aa', 'ab', 'status');
        }
        $case['prepare_vs_full'] = pairs($prepare, $full, $short);
        $case['ready_vs_full'] = pairs($sparse, $full, $short);
        $cases[] = $case;
    }
    return compact('shape', 'firstLoss', 'cases');
}

try {
    mt_srand(97);
    $report = [
        'revision' => getenv('NINA_REVISION') ?: 'unknown', 'nina' => NINA_VERSION,
        'command' => 'php -n benchmarks/sparse-input.php', 'php' => PHP_VERSION,
        'os' => php_uname('s') . ' ' . php_uname('r') . ' ' . php_uname('m'),
        'cpu' => getenv('NINA_CPU') ?: getenv('PROCESSOR_IDENTIFIER') ?: 'unknown',
        'jit' => opcache_get_status_if_available(), 'memory_limit' => ini_get('memory_limit'),
        'seed' => 97, 'energy_J_per_1000' => null, 'activation' => 'ReLU', 'bias' => 0.125,
    ];
    foreach ([[4096, 3], [4096, 32], [16384, 32], [4096, 32, 3]] as $shape) {
        $report['results'][] = scenario($shape);
    }
    echo json_encode($report, JSON_THROW_ON_ERROR | JSON_UNESCAPED_SLASHES), "\n";
} catch (Throwable $e) {
    fwrite(STDERR, $e->getMessage() . "\n");
    exit(1);
}

function opcache_get_status_if_available(): bool
{
    return function_exists('opcache_get_status') && (opcache_get_status(false)['jit']['on'] ?? false);
}
