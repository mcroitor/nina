<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\Network;
use mc\nina\text\HashingEncoder;

function metrics(array $labels, array $matrix): array
{
    $correct = $total = 0;
    $classes = [];
    foreach ($labels as $i => $label) {
        $tp = $matrix[$i][$i];
        $support = array_sum($matrix[$i]);
        $predicted = array_sum(array_column($matrix, $i));
        $precision = $predicted ? $tp / $predicted : 0.0;
        $recall = $support ? $tp / $support : 0.0;
        $f1 = $support + $predicted > 0 ? 2 * $tp / ($support + $predicted) : 0.0;
        $classes[] = compact('label', 'support', 'precision', 'recall', 'f1');
        $correct += $tp;
        $total += $support;
    }
    if (!$total) {
        throw new \RuntimeException('No eligible fragments for this split and window');
    }
    return [
        'accuracy' => $correct / $total,
        'macro_f1' => array_sum(array_column($classes, 'f1')) / count($classes),
        'classes' => $classes,
        'confusion' => ['rows' => $labels, 'columns' => [...$labels, 'unknown'], 'counts' => $matrix],
    ];
}

function evaluationData(array $args): array
{
    if (!in_array($args['split'], SPLITS, true)) {
        throw new \InvalidArgumentException('Invalid --split');
    }
    [$net, $encoder, $meta, $size] = loadModel($args['model']);
    $data = corpus($args['manifest']);
    if ($meta['split_id'] !== $data['split_id'] || $meta['labels'] !== $data['labels']
        || $meta['source']['sha256'] !== $data['source']['sha256']) {
        throw new \RuntimeException('Corpus or split differs from training manifest');
    }
    $samples = fragments($data, $args['split'], $meta['bytes'], $meta['position']);
    return [$net, $encoder, $meta, $size, $samples];
}

function evaluate(Network $net, HashingEncoder $encoder, array $meta, iterable $samples): array
{
    $labels = $meta['labels'];
    $n = count($labels);
    $counts = $meta['train_counts'];
    $majority = array_search(max($counts), $counts, true);
    $matrix = $baseline = array_fill(0, $n, array_fill(0, $n + 1, 0));
    $elapsed = $total = 0;
    foreach ($samples as [$actual, $text]) {
        $start = hrtime(true);
        $result = classify($net, $labels, $encoder->encode($text), 1);
        $elapsed += hrtime(true) - $start;
        ++$matrix[$actual][$result['candidates'][0]['index'] ?? $n];
        ++$baseline[$actual][$majority];
        ++$total;
    }
    return [
        'fragments' => $total,
        $meta['method'] => metrics($labels, $matrix),
        'baseline' => ['label' => $labels[$majority]] + metrics($labels, $baseline),
        'ns_per_fragment' => $elapsed / $total,
    ];
}
