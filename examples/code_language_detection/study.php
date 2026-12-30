<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\text\HashingEncoder;

require __DIR__ . '/cli.php';
require __DIR__ . '/metrics.php';

cli('study.php --manifest=FILE', ['manifest'], [], function (array $args): array {
    $data = corpus($args['manifest']);
    $labels = $data['labels'];
    $indices = array_flip($labels);
    $cases = [];
    foreach (LENGTHS as $bytes) {
        foreach (['start', 'middle'] as $position) {
            $available = array_fill_keys(SPLITS, array_fill(0, count($labels), 0));
            foreach ($data['rows'] as $row) {
                if (eligible($row['size'], $bytes, $position)) {
                    ++$available[$row['split']][$indices[$row['label']]];
                }
            }
            $case = compact('bytes', 'position', 'available');
            if (min($available['train']) === 0 || min($available['validation']) === 0) {
                $case['status'] = 'insufficient_data';
            } else {
                [$net, $meta] = fit($data, $bytes, $position);
                $samples = fragments($data, 'validation', $bytes, $position);
                $case['validation'] = evaluate($net, HashingEncoder::fromArray($meta['encoder']), $meta, $samples);
                $case['status'] = 'ok';
            }
            $cases[] = $case;
        }
    }
    return ['labels' => $labels, 'source' => $data['source'], 'split_id' => $data['split_id'], 'cases' => $cases];
});
