<?php
declare(strict_types=1);

namespace CodeLanguage;

require __DIR__ . '/../cli.php';
require __DIR__ . '/../metrics.php';

// Diagnostic on a frozen model. Keep evaluate.php as the primary top-1 measure.
cli('ranking.php --model=DIR --manifest=FILE --split=train|validation|test',
    ['model', 'manifest', 'split'], [], function (array $args): array {
        [$net, $encoder, $meta, , $samples] = evaluationData($args);
        $labels = $meta['labels'];
        $k = min(3, count($labels));
        $empty = ['count' => 0, 'hits' => array_fill(0, $k, 0)];
        $all = $distinct = $empty;
        $byLabel = array_fill(0, count($labels), $empty);
        $seen = [];
        foreach ($samples as [$actual, $text]) {
            $result = classify($net, $labels, $encoder->encode($text), $k);
            $rank = array_search($actual, array_column($result['candidates'], 'index'), true);
            $key = $actual . ':' . hash('sha256', $text);
            $first = !isset($seen[$key]);
            $seen[$key] = true;
            ++$all['count'];
            ++$byLabel[$actual]['count'];
            if ($first) {
                ++$distinct['count'];
            }
            if ($rank === false) {
                continue;
            }
            for ($i = $rank; $i < $k; ++$i) {
                ++$all['hits'][$i];
                ++$byLabel[$actual]['hits'][$i];
                if ($first) {
                    ++$distinct['hits'][$i];
                }
            }
        }
        if (!$all['count']) {
            throw new \RuntimeException('No eligible fragments');
        }
        return ['split' => $args['split'], 'split_id' => $meta['split_id'], 'sha256' => $meta['sha256'],
            'k' => range(1, $k), 'all' => $all, 'distinct_label_fragment' => $distinct,
            'labels' => $labels, 'by_label' => $byLabel];
    });
