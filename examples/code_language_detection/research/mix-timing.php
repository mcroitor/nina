<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\text\HashingEncoder;

require __DIR__ . '/layouts.php';
require __DIR__ . '/../../../benchmarks/paired-timing.php';

cli('mix-timing.php --manifest=FILE', ['manifest'], [], function (array $args): array {
    $data = corpus($args['manifest']);
    if ($data['split_id'] !== 'f61a41803e3fa91f906f8d2e4a91b76ec38cf834ab3e053af1d3966842ba65b6') {
        throw new \RuntimeException('Expected the combined holdout');
    }
    $labels = $data['labels'];
    $report = [
        'revision' => getenv('NINA_REVISION') ?: 'unknown', 'split_id' => $data['split_id'],
        'nina' => NINA_VERSION, 'php' => PHP_VERSION, 'seed' => 97,
        'os' => php_uname('s') . ' ' . php_uname('r') . ' ' . php_uname('m'),
        'cpu' => getenv('NINA_CPU') ?: getenv('PROCESSOR_IDENTIFIER') ?: 'unknown',
        'jit' => function_exists('opcache_get_status') && (opcache_get_status(false)['jit']['on'] ?? false),
        'memory_limit' => ini_get('memory_limit'), 'energy_J_per_1000' => null,
    ];
    foreach (['start' => [4096, 3], 'middle' => [32768, 5]] as $position => [$dimension, $n]) {
        $params = ['bytes' => 1024, 'position' => $position, 'mode' => 'space'];
        $train = iterator_to_array(windows($data, 'train', $params));
        $texts = array_column(iterator_to_array(windows($data, 'test', $params)), 1);
        $runs = [];
        foreach ([new HashingEncoder($dimension, $n), new CombinedEncoder(layouts($dimension)['n345-3'])] as $encoder) {
            [$net] = fitCentroids($labels, $encoder, $train);
            $runs[] = fn($i) => classify($net, $labels, $encoder->encode($texts[$i]), 3);
        }
        foreach ($runs as $run) {
            foreach (array_keys($texts) as $i) {
                $run($i);
            }
        }
        $report[$position] = ['dimension' => $dimension, 'single_n' => $n, 'samples' => count($texts),
            'aa' => pairs($runs[0], $runs[0], count($texts)),
            'ab' => pairs($runs[0], $runs[1], count($texts))];
        unset($runs, $net, $run);
    }
    return $report;
});
