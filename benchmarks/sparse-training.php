<?php
declare(strict_types=1);

use mc\nina\{BackpropagationTrainer, Cell, Layer, Network};
use mc\nina\activation\ReLU;
use mc\nina\loss\MeanSquaredError;
use mc\nina\vector\SparseVector;

require __DIR__ . '/../src/autoload.php';
require __DIR__ . '/paired-timing.php';

function trainingCase(int $d, int $k, int $batch): array
{
    mt_srand(97);
    $union = $dense = $sparse = [];
    $target = array_fill(0, 32, 0.5);
    for ($i = 0; $i < $batch; ++$i) {
        $map = [];
        while (count($map) < $k) {
            $map[mt_rand(0, $d - 1)] = 1 / $k;
        }
        $union += $map;
        $x = new SparseVector($d, $map);
        $sparse[] = [$x, $target];
        $dense[] = [$x->toDense(), $target];
    }
    $run = static function (bool $indexed) use ($d, $batch, $dense, $sparse): array {
        $cells = [];
        for ($j = 0; $j < 32; ++$j) {
            $cells[] = new Cell("r$j", array_fill(0, $d, 0.1), new ReLU(), 0.1);
        }
        $net = new Network('bench', [new Layer('first', $cells)]);
        $trainer = new BackpropagationTrainer($net, new MeanSquaredError(), 0.05);
        return measure($indexed ? fn() => $trainer->trainSparseBatch($sparse, 1, null, $batch)
            : fn() => $trainer->trainBatch($dense, 1, null, $batch), 1);
    };
    $run(true);
    $run(false);
    $u = count($union);
    $result = compact('d', 'k', 'batch', 'u') + [
        'fraction' => $u / $d, 'products' => 32 * $batch * $k, 'update_bound' => 32 * $u,
        'map_probe' => measure(static function () use ($sparse) {
            $indices = [];
            foreach ($sparse as [$x]) {
                $indices += $x->entries();
            }
        }, 20),
        'sort_probe' => measure(static function () use ($union) {
            $copy = $union;
            ksort($copy, SORT_NUMERIC);
        }, 20),
    ];
    foreach (['AA', 'AB'] as $pair) {
        $rows = $diff = [];
        for ($n = 0; $n < 5; ++$n) {
            $row = [];
            foreach (str_split($n % 2 ? 'BA' : 'AB') as $key) {
                $row[$key] = $run($pair === 'AA' || $key === 'A');
            }
            $rows[] = $row;
            $diff[] = $row['A']['ns'] - $row['B']['ns'];
        }
        $result[$pair] = ['samples' => $rows, 'difference_ns' => stats($diff)];
        foreach (['A', 'B'] as $key) {
            $samples = array_column($rows, $key);
            $result[$pair][$key] = ['ns' => stats(array_column($samples, 'ns')),
                'growth' => stats(array_column($samples, 'growth_bytes'))];
        }
    }
    return $result;
}

if (array_slice($argv, 1) === ['--help']) {
    exit("Usage: php benchmarks/sparse-training.php > results.json\n");
}
if ($argc !== 1) {
    fwrite(STDERR, "Unexpected arguments; see --help\n");
    exit(2);
}
$report = ['php' => PHP_VERSION, 'os' => php_uname('s') . ' ' . php_uname('r') . ' ' . php_uname('m'),
    'revision' => getenv('NINA_REVISION') ?: 'unknown',
    'cpu' => getenv('NINA_CPU') ?: (getenv('PROCESSOR_IDENTIFIER') ?: 'N/A'),
    'jit' => ini_get('opcache.jit'), 'opcache_cli' => ini_get('opcache.enable_cli'),
    'memory_limit' => ini_get('memory_limit'), 'energy' => 'N/A', 'seed' => 97, 'H' => 32,
    'version' => NINA_VERSION, 'command' => $argv, 'A' => 'sparse', 'B' => 'dense'];
foreach ([4096, 16384] as $d) {
    foreach ([16, 128, 512] as $k) {
        foreach ([1, 16, 64] as $batch) {
            $report['cases'][] = trainingCase($d, $k, $batch);
        }
    }
}
echo json_encode($report, JSON_THROW_ON_ERROR), "\n";
