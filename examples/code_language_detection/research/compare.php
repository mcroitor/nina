<?php
declare(strict_types=1);

namespace CodeLanguage;
require __DIR__ . '/layouts.php';

cli('compare.php --manifest=FILE --results=DIR', ['manifest', 'results'], [], function (array $args): array {
    $data = corpus($args['manifest']);
    if ($data['split_id'] !== 'f61a41803e3fa91f906f8d2e4a91b76ec38cf834ab3e053af1d3966842ba65b6') {
        throw new \RuntimeException('Use the combined holdout from prepare.php --test=combined');
    }
    $id = developmentId($data);
    $cases = [];
    foreach (['start', 'middle'] as $position) {
        foreach ([4096, 32768] as $dimension) {
            $path = $args['results'] . "/mix-$position-$dimension.json";
            $validation = json_decode(readFileBytes($path, 2097152), true, 16, JSON_THROW_ON_ERROR);
            if (($validation['split'] ?? null) !== 'validation' || ($validation['development_id'] ?? null) !== $id
                || ($validation['split_id'] ?? null) !== 'da063d82339438470c4d354cb896f14f6949ff2cf627d9ce60761722d0a2dc49') {
                throw new \RuntimeException("Expected the original validation results in $path");
            }
            foreach ([64, 256, 1024] as $bytes) {
                $group = $validation['cases'][$bytes] ?? [];
                if (array_keys($group) !== array_keys(layouts($dimension))) {
                    throw new \RuntimeException("Missing layouts in $path");
                }
                foreach (layouts($dimension) as $name => $widths) {
                    $row = $group[$name];
                    if ($row['widths'] !== $widths || $row['dimension'] !== $dimension || $row['bytes'] !== $bytes
                        || $row['position'] !== $position || $row['mode'] !== 'space'
                        || !is_numeric($row['macro_f1'] ?? null)) {
                        throw new \RuntimeException("Invalid $name result in $path");
                    }
                }
                $names = array_map(fn($blocks) => bestLayout($group, $blocks), [1, 2, 3]);
                $cases[$position][$dimension][$bytes] = compareLayouts(
                    $data, 'test', $position, $bytes, $dimension, $names
                );
            }
        }
    }
    return ['split' => 'test', 'split_id' => $data['split_id'], 'development_id' => $id,
        'php' => PHP_VERSION, 'nina' => NINA_VERSION, 'cases' => $cases];
});
