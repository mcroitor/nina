<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\text\HashingEncoder;
use mc\nina\text\TextEncoder;
use RuntimeException;

require_once __DIR__ . '/../cli.php';
require_once __DIR__ . '/../metrics.php';

const WIDTHS = [4096, 8192, 16384, 32768];
const WINDOWS = [64, 128, 256, 512, 1024];

function settings(int $dimension): iterable
{
    foreach (['start', 'middle'] as $position) {
        foreach (WINDOWS as $bytes) {
            foreach (['raw', 'space'] as $mode) {
                foreach ([2, 3, 4, 5] as $n) {
                    yield compact('dimension', 'n', 'position', 'bytes', 'mode');
                }
            }
        }
    }
}

/** The original and replacement test partitions must have identical development data. */
function developmentId(array $data): string
{
    $hash = hash_init('sha256');
    foreach ($data['rows'] as $row) {
        if ($row['split'] !== 'test') {
            hash_update($hash, $row['split'] . ':' . $row['label'] . ':' . $row['digest'] . "\n");
        }
    }
    return hash_final($hash);
}

function windows(array $data, string $split, array $params): iterable
{
    foreach (fragments($data, $split, $params['bytes'], $params['position']) as [$index, $text]) {
        if ($params['mode'] === 'space') {
            $text = preg_replace('/[\x09-\x0d\x20]+/', ' ', $text);
        }
        yield [$index, $text];
    }
}

function runCase(array $labels, array $params, iterable $train, iterable $evaluation, ?TextEncoder $encoder = null): array
{
    $encoder ??= new HashingEncoder($params['dimension'], $params['n'], 'l2');
    [$net, $counts, $skipped] = fitCentroids($labels, $encoder, $train);
    $classes = count($labels);
    $matrix = array_fill(0, $classes, array_fill(0, $classes + 1, 0));
    $hits = [0, 0, 0];
    $active = $length = $total = 0;
    $predictions = [];
    foreach ($evaluation as [$label, $text]) {
        ++$total;
        $length += strlen($text);
        $input = $encoder->encode($text);
        $active += $input->nnz();
        $top = array_column(classify($net, $labels, $input, 3)['candidates'], 'index');
        ++$matrix[$label][$top[0] ?? $classes];
        $predictions[] = $top[0] ?? $classes;
        $rank = array_search($label, $top, true);
        if ($rank !== false) {
            for ($i = $rank; $i < 3; ++$i) {
                ++$hits[$i];
            }
        }
    }
    if (array_sum($counts) !== 288 || $total !== 192 || $classes !== 12) {
        throw new RuntimeException('Expected 288 training and 192 evaluation windows for 12 labels');
    }
    return $params + [
        'hits' => $hits, 'skipped_train' => array_sum($skipped), 'mean_bytes' => $length / $total,
        'mean_nnz' => $active / $total, 'predictions' => $predictions,
    ] + metrics($labels, $matrix);
}
