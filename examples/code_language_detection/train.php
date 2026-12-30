<?php
declare(strict_types=1);

namespace CodeLanguage;
require __DIR__ . '/cli.php';

cli('train.php --method=centroid --manifest=FILE --out=NEW_DIR [--bytes=64|256|1024] [--position=prefix|start|middle]',
    ['method', 'manifest', 'out'], ['bytes' => '256', 'position' => 'prefix'], function (array $args): array {
        if ($args['method'] !== 'centroid' || !in_array($args['bytes'], array_map('strval', LENGTHS), true)
            || !in_array($args['position'], POSITIONS, true)) {
            throw new \InvalidArgumentException('Invalid method or fragment settings');
        }
        [$net, $meta] = fit(corpus($args['manifest']), (int)$args['bytes'], $args['position']);
        return saveModel($args['out'], $net, $meta);
    });
