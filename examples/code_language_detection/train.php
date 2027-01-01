<?php
declare(strict_types=1);

namespace CodeLanguage;
require __DIR__ . '/cli.php';
require __DIR__ . '/training.php';

cli('train.php --method=centroid|sgd --manifest=FILE --out=NEW_DIR [--bytes=64|256|1024] [--position=prefix|start|middle]'
    . "\nSGD: --input-mode=dense|sparse [--hidden=0|32] [--batch=1|16|64] [--seed=97|98|99]",
    ['method', 'manifest', 'out'], ['bytes' => '256', 'position' => 'prefix', 'input-mode' => '',
        'hidden' => '', 'batch' => '', 'seed' => ''], function (array $args): array {
        $sgd = $args['method'] === 'sgd';
        if ((!$sgd && ($args['method'] !== 'centroid' || $args['input-mode'] !== '' || $args['hidden'] !== ''
                || $args['batch'] !== '' || $args['seed'] !== ''))
            || ($sgd && !in_array($args['input-mode'], ['dense', 'sparse'], true))
            || !in_array($args['hidden'], ['', '0', '32'], true)
            || !in_array($args['batch'], ['', '1', '16', '64'], true)
            || !in_array($args['seed'], ['', '97', '98', '99'], true)
            || !in_array($args['bytes'], array_map('strval', LENGTHS), true)
            || !in_array($args['position'], POSITIONS, true)) {
            throw new \InvalidArgumentException('Invalid method or fragment settings');
        }
        $data = corpus($args['manifest']);
        [$net, $meta] = fit($data, (int)$args['bytes'], $args['position']);
        if ($sgd) {
            [$net, $meta] = fitSgd($data, $net, $meta, $args['input-mode'], (int)$args['hidden'],
                (int)($args['batch'] ?: 16), (int)($args['seed'] ?: 97));
        }
        return saveModel($args['out'], $net, $meta);
    });
