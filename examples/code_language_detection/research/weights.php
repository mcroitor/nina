<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\text\HashingEncoder;
use RuntimeException;

require __DIR__ . '/layouts.php';
require __DIR__ . '/sgd.php';

cli('weights.php --manifest=FILE --layout=n3|n5|n345-3 [--validation=FILE]',
    ['manifest', 'layout'], ['validation' => ''], function (array $args): array {
        $layout = $args['layout'];
        $dimension = match ($layout) {
            'n3' => 4096, 'n5', 'n345-3' => 32768,
            default => throw new \InvalidArgumentException('Unknown weight experiment layout'),
        };
        $widths = layouts($dimension)[$layout];
        $encoder = count($widths) === 1 ? new HashingEncoder($dimension, array_key_first($widths))
            : new CombinedEncoder($widths);
        $data = corpus($args['manifest']);
        $id = developmentId($data);
        $test = $args['validation'] !== '';
        $split = $test ? 'test' : 'validation';
        $original = 'da063d82339438470c4d354cb896f14f6949ff2cf627d9ce60761722d0a2dc49';
        $holdout = '1e3c32a352a412b05eea0d9d8dd6fedcc54d56f09c013a89befc6d99112c3d34';
        if ($data['split_id'] !== ($test ? $holdout : $original)) {
            throw new RuntimeException("Unexpected corpus for $split");
        }
        if ($test) {
            $validation = json_decode(readFileBytes($args['validation'], 2097152), true, 16, JSON_THROW_ON_ERROR);
            if ($validation['split'] !== 'validation' || $validation['split_id'] !== $original
                || $validation['development_id'] !== $id || $validation['layout'] !== $layout) {
                throw new RuntimeException('Mismatched validation results');
            }
        }
        $labels = $data['labels'];
        $cases = [];
        foreach (['start', 'middle'] as $position) {
            $params = ['position' => $position, 'mode' => 'space', 'bytes' => 1024];
            $epochs = [1, 4, 12];
            if ($test) {
                $scores = [];
                foreach ($epochs as $epoch) {
                    $runs = $validation['cases'][$position]['sgd'][$epoch] ?? [];
                    if (array_keys($runs) !== [97, 98, 99] || count(array_column($runs, 'macro_f1')) !== 3) {
                        throw new RuntimeException('Incomplete validation series');
                    }
                    $scores[] = [-array_sum(array_column($runs, 'macro_f1')) / 3, $epoch];
                }
                $epochs = [min($scores)[1]];
            }
            $samples = [];
            foreach (['train' => 288, $split => 192] as $part => $count) {
                foreach (windows($data, $part, $params) as [$label, $text]) {
                    $input = $encoder->encode($text);
                    if (!$input->nnz()) {
                        throw new RuntimeException('Unexpected empty feature vector');
                    }
                    $samples[$part][] = [$label, $input];
                }
                if (count($samples[$part]) !== $count) {
                    throw new RuntimeException('Unexpected sample count');
                }
            }
            [$net] = fitCentroids($labels, $encoder, windows($data, 'train', $params));
            $cases[$position]['centroid'] = weightScores($net, $labels, $samples[$split]);
            unset($net);
            $cases[$position]['sgd'] = weightSeries($labels, $dimension, $samples['train'], $samples[$split], $epochs);
        }
        return compact('layout', 'split', 'widths', 'cases') + ['development_id' => $id,
            'split_id' => $data['split_id'], 'php' => PHP_VERSION, 'nina' => NINA_VERSION];
    });
