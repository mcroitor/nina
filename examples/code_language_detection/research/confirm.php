<?php
declare(strict_types=1);

namespace CodeLanguage;
require __DIR__ . '/experiment.php';

// Frozen after the validation sweep. No ranking or parameter selection on test.
cli('confirm.php --manifest=FILE --grid=DIR', ['manifest', 'grid'], [], function (array $args): array {
    $data = corpus($args['manifest']);
    if ($data['split_id'] !== '1072a0a95afa7ae85bdd282d6909f4e7140cc4a6ca64f973f66249deb9f83b32') {
        throw new \RuntimeException('Expected the pinned fresh corpus from prepare.php --test=fresh');
    }
    $id = developmentId($data);
    $best = [];
    foreach (WIDTHS as $dimension) {
        $path = $args['grid'] . "/grid$dimension.json";
        $grid = json_decode(readFileBytes($path, 4 * 1024 * 1024), true, 16, JSON_THROW_ON_ERROR);
        if ($grid['development_id'] !== $id || $grid['split'] !== 'validation'
            || $grid['split_id'] !== 'da063d82339438470c4d354cb896f14f6949ff2cf627d9ce60761722d0a2dc49'
            || count($grid['cases']) !== 80) {
            throw new \RuntimeException('Expected the original validation sweep and a separate holdout');
        }
        foreach (settings($dimension) as $i => $params) {
            $case = $grid['cases'][$i];
            foreach ($params as $key => $value) {
                if ($case[$key] !== $value) {
                    throw new \RuntimeException("Invalid case in $path");
                }
            }
            $position = $params['position'];
            $order = [-$case['macro_f1'], $case['bytes'], $dimension, $case['n'], $case['mode']];
            if (!isset($best[$position]) || $order < $best[$position]['order']) {
                $best[$position] = compact('order', 'params');
            }
        }
    }
    $cases = [];
    foreach (['start' => 64, 'middle' => 256] as $position => $bytes) {
        $winner = $best[$position]['params'];
        $variants = [
            'prior' => ['dimension' => 4096, 'n' => 3, 'position' => $position, 'bytes' => $bytes, 'mode' => 'raw'],
            'raw_control' => ['mode' => 'raw'] + $winner,
            'winner' => $winner,
        ];
        if ($position === 'middle') {
            $variants['compact'] = ['dimension' => 4096] + $winner;
        }
        foreach ($variants as $name => $params) {
            $cases[$position][$name] = runCase($data['labels'], $params,
                windows($data, 'train', $params), windows($data, 'test', $params));
        }
    }
    return ['split' => 'test', 'split_id' => $data['split_id'], 'development_id' => $id,
        'php' => PHP_VERSION, 'nina' => NINA_VERSION, 'cases' => $cases];
});
