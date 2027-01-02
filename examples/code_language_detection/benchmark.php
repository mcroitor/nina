<?php
declare(strict_types=1);

namespace CodeLanguage;
require __DIR__ . '/cli.php';
require __DIR__ . '/metrics.php';
require __DIR__ . '/../../benchmarks/paired-timing.php';

function comparePaths(\Closure $a, \Closure $b, int $iterations): array
{
    $aa = pairs($a, $a, $iterations);
    $ab = pairs($a, $b, $iterations);
    $noise = max(abs($aa['A_minus_B_ns']['min']), abs($aa['A_minus_B_ns']['max']));
    $delta = $ab['A_minus_B_ns']['median'];
    $status = abs($delta) <= $noise ? 'uncertain' : ($delta > 0 ? 'sparse' : 'dense');
    return compact('aa', 'ab', 'status');
}

cli('benchmark.php --model=DIR --manifest=FILE --split=train|validation|test',
    ['model', 'manifest', 'split'], [], function (array $args): array {
        [$net, $encoder, $meta, $size, $samples] = evaluationData($args);
        $texts = $vectors = $dense = [];
        $checked = 0;
        foreach ($samples as [, $text]) {
            $vector = modelInput($encoder->encode($text));
            if (!$vector->nnz()) {
                continue;
            }
            $list = $vector->toDense();
            if ($net->Calculate($list) !== $net->calculateSparse($vector)) {
                throw new \RuntimeException('Dense and sparse predictions differ');
            }
            ++$checked;
            if (count($texts) < 32) {
                $texts[] = $text;
                $vectors[] = $vector;
                $dense[] = $list;
            }
        }
        $n = count($texts);
        if (!$n) {
            throw new \RuntimeException('No non-empty vectors to benchmark');
        }
        $encode = fn($i) => modelInput($encoder->encode($texts[$i % $n]));
        $readyA = fn($i) => $net->Calculate($dense[$i % $n]);
        $readyB = fn($i) => $net->calculateSparse($vectors[$i % $n]);
        $fullA = fn($i) => $net->Calculate($encode($i)->toDense());
        $fullB = fn($i) => $net->calculateSparse($encode($i));
        foreach ([$encode, $readyA, $readyB, $fullA, $fullB] as $run) {
            for ($i = 0; $i < $n; ++$i) {
                $run($i);
            }
        }
        $iterations = $n * (int)ceil(12 / $n);
        return [
            'revision' => getenv('NINA_REVISION') ?: 'unknown', 'php' => PHP_VERSION, 'nina' => NINA_VERSION,
            'os' => php_uname('s') . ' ' . php_uname('r') . ' ' . php_uname('m'),
            'cpu' => getenv('NINA_CPU') ?: getenv('PROCESSOR_IDENTIFIER') ?: 'unknown',
            'jit' => function_exists('opcache_get_status') && (opcache_get_status(false)['jit']['on'] ?? false),
            'memory_limit' => ini_get('memory_limit'), 'energy_J_per_1000' => null,
            'args' => $args, 'model' => $meta, 'model_bytes' => $size,
            'checked' => $checked, 'timed' => $n, 'iterations' => $iterations,
            'encoding' => pairs($encode, $encode, $iterations),
            'ready' => comparePaths($readyA, $readyB, $iterations),
            'full' => comparePaths($fullA, $fullB, $iterations),
        ];
    });
