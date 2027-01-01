<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\text\HashingEncoder;
use mc\nina\serialization\BinaryModelSerializer;
use mc\nina\Network;

require __DIR__ . '/../examples/code_language_detection/cli.php';
require __DIR__ . '/../examples/code_language_detection/training.php';
require __DIR__ . '/paired-timing.php';

function scoreModel(Network $net, array $meta, array $data): array
{
    $dir = sys_get_temp_dir() . '/nina-measure-' . bin2hex(random_bytes(12));
    if (!mkdir($dir, 0700)) {
        throw new \RuntimeException('Cannot create temporary directory');
    }
    $path = "$dir/model.nina";
    try {
        (new BinaryModelSerializer())->save($net, $path);
        return ['model_bytes' => filesize($path)] + evaluate($net, HashingEncoder::fromArray($meta['encoder']),
            $meta, fragments($data, 'test', 256, 'prefix'));
    } finally {
        if (is_file($path)) {
            unlink($path);
        }
        rmdir($dir);
    }
}

function studyTraining(array $data, array $base, int $hidden, int $seed): array
{
    [$centroids, $meta] = $base;
    $run = static fn(string $mode) => fitSgd($data, $centroids, $meta, $mode, $hidden, 16, $seed);
    $run('sparse');
    $run('dense');
    $case = compact('seed', 'hidden');
    foreach (['AA', 'AB'] as $pair) {
        $diff = $samples = [];
        for ($i = 0; $i < 5; ++$i) {
            $row = [];
            foreach (str_split($i % 2 ? 'BA' : 'AB') as $key) {
                $mode = $pair === 'AA' || $key === 'A' ? 'sparse' : 'dense';
                [$net, $info] = $run($mode);
                $history = $info['history'];
                $row[$key] = ['ns' => array_sum(array_column($history, 'epoch_ns')) / 10,
                    'base' => $history[0]['base_bytes'], 'peak' => max(array_column($history, 'peak_bytes')),
                    'growth' => max(array_column($history, 'growth_bytes'))];
                $reference ??= $net->toArray();
                if ($net->toArray() !== $reference) {
                    throw new \RuntimeException('Selected models differ');
                }
                if (!isset($case[$mode])) {
                    $case[$mode] = ['epoch' => $info['best_epoch'], 'union_fraction' => $info['mean_union_fraction'],
                        'validation' => array_column($history, 'validation_macro_f1'),
                        'test' => scoreModel($net, $info, $data)];
                }
                unset($net);
            }
            $samples[] = $row;
            $diff[] = $row['A']['ns'] - $row['B']['ns'];
        }
        $case[$pair] = ['samples' => $samples, 'difference_ns' => stats($diff)];
        foreach (['A', 'B'] as $key) {
            foreach (['ns', 'growth'] as $metric) {
                $case[$pair][$key][$metric] = stats(array_column(array_column($samples, $key), $metric));
            }
        }
    }
    return $case;
}

cli('language-training.php --manifest=FILE', ['manifest'], [], function (array $args): array {
    $data = corpus($args['manifest']);
    $base = fit($data, 256, 'prefix');
    [$net, $meta] = $base;
    $encoder = HashingEncoder::fromArray($meta['encoder']);
    $vectors = [];
    foreach (fragments($data, 'train', 256, 'prefix') as [$i, $text]) {
        $vectors[] = [$i, $encoder->encode($text)];
    }
    $centroid = fn() => centroidsFromVectors($meta['labels'], DIMENSION, $vectors);
    $centroid();
    $report = ['php' => PHP_VERSION, 'os' => php_uname('s') . ' ' . php_uname('r') . ' ' . php_uname('m'),
        'revision' => getenv('NINA_REVISION') ?: 'unknown', 'cpu' => getenv('NINA_CPU') ?: 'unknown',
        'jit' => ini_get('opcache.jit'), 'opcache_cli' => ini_get('opcache.enable_cli'),
        'memory_limit' => ini_get('memory_limit'), 'energy' => 'N/A', 'command' => $_SERVER['argv'],
        'A' => 'sparse', 'B' => 'dense', 'meta' => $meta,
        'centroid' => scoreModel($net, $meta, $data),
        'centroid_AA' => pairs($centroid, $centroid, 5)];
    foreach ([0, 32] as $hidden) {
        foreach ($hidden ? [97, 98, 99] : [97] as $seed) {
            $report['cases'][] = studyTraining($data, $base, $hidden, $seed);
        }
    }
    return $report;
});
