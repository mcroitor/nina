<?php
declare(strict_types=1);

use mc\nina\{Cell,Layer,Network,BackpropagationTrainer};
use mc\nina\activation\Softmax;
use mc\nina\loss\CrossEntropy;
use mc\nina\serialization\BinaryModelSerializer;

// Each runtime gets a fresh process and exactly the same serialized dataset.
if (($argv[1] ?? '') === '--worker') {
    require $argv[2] . '/src/autoload.php';
    [$train, $test] = json_decode(stream_get_contents(STDIN), true, flags: JSON_THROW_ON_ERROR);
    $cells = [];
    $signed = defined('mc\SIGNED_MODEL_FORMAT');
    for ($i = 0; $i < 10; ++$i) {
        $cells[] = $signed
            ? Cell::fromSignedWeights("d$i", array_fill(0, 35, 3), new Softmax(), 32)
            : new Cell("d$i", array_fill(0, 35, 3), new Softmax(), 32);
    }
    $net = new Network('digits', [new Layer('out', $cells)]);
    $trainer = new BackpropagationTrainer($net, new CrossEntropy(), 0.01);
    $hits = static function (array $pairs) use ($net): int {
        $count = 0;
        foreach ($pairs as [$x, $y]) {
            $p = $net->Calculate($x);
            $count += (int) ($y[array_search(max($p), $p, true)] === 1);
        }
        return $count;
    };
    $curve = [0 => $hits($train)];
    $time = 0;
    memory_reset_peak_usage();
    $startMemory = memory_get_usage();
    for ($epoch = 1; $epoch <= 40; ++$epoch) {
        $start = hrtime(true);
        $trainer->trainBatch($train, 1, null, 1);
        $time += hrtime(true) - $start;
        $curve[$epoch] = $hits($train);
    }
    $growth = memory_get_peak_usage() - $startMemory;
    $start = hrtime(true);
    for ($i = 0; $i < 20; ++$i) $testHits = $hits($test);
    $prediction = (hrtime(true) - $start) / (20 * count($test));
    require_once __DIR__ . '/digit-robustness.php';
    $robustness = NinaBench\scoreTwoFlips($train, $test, $net->Calculate(...));
    $path = tempnam(sys_get_temp_dir(), 'nina');
    try {
        (new BinaryModelSerializer())->save($net, $path, true);
        clearstatcache(true, $path);
        $size = filesize($path);
    } finally {
        unlink($path);
    }
    echo json_encode([
        'arithmetic' => $signed ? \mc\SIGNED_MODEL_FORMAT :
            (defined('mc\MODEL_FORMAT') ? \mc\MODEL_FORMAT : (defined('mc\MAX_WEIGHT') ? 'modular' : 'float')),
        'train_hits' => $curve, 'test_hits' => $testHits, ...$robustness, 'train_ns' => $time,
        'predict_and_score_ns_per_sample' => $prediction, 'peak_growth_bytes' => $growth, 'binary_bytes' => $size,
    ], JSON_THROW_ON_ERROR);
    exit;
}
if ($argc < 2) {
    fwrite(STDERR, "Usage: php benchmarks/compare-arithmetic.php BASE_DIR [OTHER_DIR ...]\n");
    exit(2);
}
require __DIR__ . '/../examples/digit_recognition/common.php';
$roots = [...array_slice($argv, 1), dirname(__DIR__)];
$train = $test = [];
foreach (getBaseDigitPatterns() as $digit => $x) {
    $target = array_fill(0, 10, 0);
    $target[$digit] = 1;
    $x = array_map('intval', $x);
    $train[] = [$x, $target];
    // All one-pixel flips, generated independently of model outputs.
    foreach ($x as $i => $value) {
        $variant = $x;
        $variant[$i] = 1 - $value;
        $test[] = [$variant, $target];
    }
}
$input = json_encode([$train, $test], JSON_THROW_ON_ERROR);
$report = ['php' => PHP_VERSION, 'os' => PHP_OS_FAMILY, 'data_sha256' => hash('sha256', $input),
    'train' => count($train), 'test' => count($test), 'runs' => []];
$fields = ['arithmetic', 'test_hits', 'two_flip_hits', 'two_flip_test', 'conflicting_labels',
    'unambiguous_two_flip_hits', 'unambiguous_two_flip_test', 'two_flip_ties',
    'max_hits_if_single_perfect', 'binary_bytes'];
for ($r = 0; $r < 5; ++$r) {
    foreach (array_keys($roots) as $j) {
        $index = ($r + $j) % count($roots);
        $root = realpath($roots[$index]);
        if (!$root || !is_file("$root/src/autoload.php")) throw new RuntimeException('Invalid library root');
        $child = proc_open([PHP_BINARY, '-n', __FILE__, '--worker', $root],
            [0 => ['pipe', 'r'], 1 => ['pipe', 'w']], $pipes);
        if (!$child || fwrite($pipes[0], $input) !== strlen($input)) throw new RuntimeException('Dataset write failed');
        fclose($pipes[0]);
        $output = stream_get_contents($pipes[1]);
        fclose($pipes[1]);
        if (proc_close($child)) throw new RuntimeException($output);
        $row = json_decode($output, true, flags: JSON_THROW_ON_ERROR);
        $report['two_flip_test'] ??= $row['two_flip_test'];
        foreach (['train_hits', ...$fields] as $field) {
            if (isset($report['runs'][$index]) && $report['runs'][$index][0][$field] !== $row[$field]) {
                throw new RuntimeException("Inconsistent $field for revision $index");
            }
        }
        $report['runs'][$index][] = $row;
    }
}
ksort($report['runs']);
foreach ($report['runs'] as $runs) {
    $summary = array_intersect_key($runs[0], array_flip($fields));
    $summary['first_perfect_epoch'] = array_search(count($train), $runs[0]['train_hits'], true);
    foreach (['train_ns', 'predict_and_score_ns_per_sample', 'peak_growth_bytes'] as $field) {
        $samples = array_column($runs, $field);
        sort($samples);
        $summary["median_$field"] = $samples[2];
    }
    $report['summary'][] = $summary;
}
echo json_encode($report, JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR), PHP_EOL;
