<?php
declare(strict_types=1);

namespace CodeLanguage;
require __DIR__ . '/experiment.php';

cli('grid.php --manifest=FILE --dimension=4096|8192|16384|32768',
    ['manifest', 'dimension'], [], function (array $args): array {
        if (!in_array($args['dimension'], array_map('strval', WIDTHS), true)) {
            throw new \InvalidArgumentException('Invalid dimension');
        }
        $data = corpus($args['manifest']);
        $cases = [];
        $previous = null;
        foreach (settings((int)$args['dimension']) as $params) {
            // Reuse only the byte windows, never features or predictions.
            $key = [$params['position'], $params['bytes'], $params['mode']];
            if ($key !== $previous) {
                $train = iterator_to_array(windows($data, 'train', $params));
                $validation = iterator_to_array(windows($data, 'validation', $params));
                $previous = $key;
            }
            $cases[] = runCase($data['labels'], $params, $train, $validation);
        }
        return [
            'split' => 'validation', 'split_id' => $data['split_id'], 'development_id' => developmentId($data),
            'php' => PHP_VERSION, 'nina' => NINA_VERSION, 'cases' => $cases,
        ];
    });
