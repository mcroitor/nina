<?php
declare(strict_types=1);

use mc\nina\{Cell, Layer, Network};
use mc\nina\activation\Softmax;
use mc\nina\text\{HashingEncoder, NGramEncoder};

require_once __DIR__ . '/../src/autoload.php';
require_once __DIR__ . '/paired-timing.php';

if ($argc !== 1) {
    $help = $argc === 2 && $argv[1] === '--help';
    fwrite($help ? STDOUT : STDERR, "Usage: php -n benchmarks/text-encoding.php [--help]\n"
        . "Writes JSON to stdout. Optional metadata: NINA_REVISION, NINA_CPU.\n");
    exit($help ? 0 : 2);
}

function fixture(string $profile): string
{
    $text = '';
    while (strlen($text) < 4096) {
        if ($profile === 'ascii') {
            $text .= chr(mt_rand(32, 126));
        } else {
            $text .= sprintf("if (\$items[%d] > %d) { \$total += %d; }\n",
                mt_rand(0, 99), mt_rand(0, 999), mt_rand(1, 99));
        }
    }
    return substr($text, 0, 4096);
}

function comparePaths(Closure $dense, Closure $sparse, int $size): array
{
    $aa = pairs($dense, $dense, $size);
    $ab = pairs($dense, $sparse, $size);
    $noise = max(abs($aa['A_minus_B_ns']['min']), abs($aa['A_minus_B_ns']['max']));
    $delta = $ab['A_minus_B_ns']['median'];
    $status = abs($delta) <= $noise ? 'uncertain' : ($delta > 0 ? 'sparse' : 'dense');
    return compact('aa', 'ab', 'status');
}

function benchmarkText(array $texts, Network $net, HashingEncoder $encoder): array
{
    $grams = new NGramEncoder();
    $size = count($texts);
    $features = $sparse = $dense = [];
    foreach ($texts as $i => $text) {
        $vector = $encoder->encode($text);
        $sparse[] = $vector;
        $dense[] = $vector->toDense();
        if ($net->Calculate($dense[$i]) !== $net->calculateSparse($vector)) {
            throw new RuntimeException("Prediction mismatch for input $i");
        }
        // Collect distinct grams outside the timed section, without PHP key coercion.
        $seen = [];
        foreach ($grams->grams($text) as $gram) {
            $seen[':' . $gram] = true;
        }
        $features[] = ['unique' => count($seen), 'K' => $vector->nnz(),
            'collisions' => count($seen) - $vector->nnz()];
    }
    unset($seen);
    $encode = fn(int $i) => $encoder->encode($texts[$i]);
    $readyDense = fn(int $i) => $net->Calculate($dense[$i]);
    $readySparse = fn(int $i) => $net->calculateSparse($sparse[$i]);
    $fullDense = fn(int $i) => $net->Calculate($encode($i)->toDense());
    $fullSparse = fn(int $i) => $net->calculateSparse($encode($i));
    foreach ([$encode, $readyDense, $readySparse, $fullDense, $fullSparse] as $run) {
        foreach (array_keys($texts) as $i) {
            $run($i);
        }
    }
    $meanK = array_sum(array_column($features, 'K')) / $size;
    return [
        'bytes' => strlen($texts[0]), 'features' => $features,
        'mean_unique' => array_sum(array_column($features, 'unique')) / $size,
        'mean_K' => $meanK, 'density' => $meanK / $vector->dimension(),
        'encode' => pairs($encode, $encode, $size),
        'ready' => comparePaths($readyDense, $readySparse, $size),
        'full' => comparePaths($fullDense, $fullSparse, $size),
    ];
}

try {
    mt_srand(97);
    $encoder = new HashingEncoder();
    $cells = [];
    for ($j = 0; $j < 3; ++$j) {
        $weights = [];
        for ($i = 0; $i < 4096; ++$i) {
            $weights[] = mt_rand(-100, 100) / 1000;
        }
        $cells[] = new Cell("c$j", $weights, new Softmax(), 0.125);
    }
    $net = new Network('text', [new Layer('output', $cells)]);
    $report = [
        'revision' => getenv('NINA_REVISION') ?: 'unknown', 'nina' => NINA_VERSION,
        'command' => 'php -n benchmarks/text-encoding.php', 'php' => PHP_VERSION,
        'os' => php_uname('s') . ' ' . php_uname('r') . ' ' . php_uname('m'),
        'cpu' => getenv('NINA_CPU') ?: getenv('PROCESSOR_IDENTIFIER') ?: 'unknown',
        'jit' => function_exists('opcache_get_status') && (opcache_get_status(false)['jit']['on'] ?? false),
        'memory_limit' => ini_get('memory_limit'), 'energy_J_per_1000' => null,
        'seed' => 97, 'samples_per_case' => 8, 'encoder' => $encoder->toArray(),
        'network' => '4096 -> 3 Softmax', 'bias' => 0.125,
    ];
    foreach (['php', 'ascii'] as $profile) {
        $inputs = [];
        for ($i = 0; $i < $report['samples_per_case']; ++$i) {
            $inputs[] = fixture($profile);
        }
        foreach ([64, 256, 1024, 4096] as $length) {
            $texts = array_map(fn($s) => substr($s, 0, $length), $inputs);
            $report['results'][$profile][] = benchmarkText($texts, $net, $encoder);
        }
    }
    echo json_encode($report, JSON_THROW_ON_ERROR | JSON_UNESCAPED_SLASHES), "\n";
} catch (Throwable $e) {
    fwrite(STDERR, $e->getMessage() . "\n");
    exit(1);
}
