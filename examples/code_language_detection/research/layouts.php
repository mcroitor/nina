<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\text\HashingEncoder;

require __DIR__ . '/experiment.php';
require __DIR__ . '/CombinedEncoder.php';

function layouts(int $d): array
{
    $h = intdiv($d, 2);
    $q = intdiv($d, 4);
    return [
        'n3' => [3 => $d], 'n4' => [4 => $d], 'n5' => [5 => $d],
        'n34' => [3 => $h, 4 => $h], 'n35' => [3 => $h, 5 => $h], 'n45' => [4 => $h, 5 => $h],
        'n345-3' => [3 => $h, 4 => $q, 5 => $q], 'n345-4' => [3 => $q, 4 => $h, 5 => $q],
        'n345-5' => [3 => $q, 4 => $q, 5 => $h],
    ];
}

function compareLayouts(array $data, string $split, string $position, int $bytes, int $dimension, array $names): array
{
    $params = compact('position', 'bytes', 'dimension') + ['mode' => 'space'];
    $train = iterator_to_array(windows($data, 'train', $params));
    $evaluation = iterator_to_array(windows($data, $split, $params));
    $results = [];
    foreach ($names as $name) {
        $widths = layouts($dimension)[$name];
        $encoder = count($widths) === 1
            ? new HashingEncoder($dimension, array_key_first($widths))
            : new CombinedEncoder($widths);
        $results[$name] = runCase($data['labels'], $params + ['widths' => $widths], $train, $evaluation, $encoder);
    }
    return $results;
}

/** Choose within a family by validation macro-F1, then by layout name. */
function bestLayout(array $cases, int $blocks): string
{
    $scores = [];
    foreach ($cases as $name => $case) {
        if (count($case['widths']) === $blocks) {
            $scores[$name] = [-$case['macro_f1'], $name];
        }
    }
    return min($scores)[1];
}
