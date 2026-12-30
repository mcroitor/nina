<?php
declare(strict_types=1);

namespace CodeLanguage;
require __DIR__ . '/layouts.php';

cli('combinations.php --manifest=FILE --position=start|middle --dimension=4096|32768',
    ['manifest', 'position', 'dimension'], [], function (array $args): array {
        if (!in_array($args['dimension'], ['4096', '32768'], true)
            || !in_array($args['position'], ['start', 'middle'], true)) {
            throw new \InvalidArgumentException('Invalid dimension or position');
        }
        $data = corpus($args['manifest']);
        $dimension = (int)$args['dimension'];
        $cases = [];
        foreach ([64, 256, 1024] as $bytes) {
            $cases[$bytes] = compareLayouts($data, 'validation', $args['position'], $bytes,
                $dimension, array_keys(layouts($dimension)));
        }
        return ['split' => 'validation', 'split_id' => $data['split_id'], 'development_id' => developmentId($data),
            'php' => PHP_VERSION, 'nina' => NINA_VERSION, 'cases' => $cases];
    });
