<?php
declare(strict_types=1);

namespace CodeLanguage;
require __DIR__ . '/cli.php';
require __DIR__ . '/metrics.php';

cli('evaluate.php --model=DIR --manifest=FILE --split=train|validation|test',
    ['model', 'manifest', 'split'], [], function (array $args): array {
        [$net, $encoder, $meta, $size, $samples] = evaluationData($args);
        return [
            'split' => $args['split'], 'split_id' => $meta['split_id'], 'bytes' => $meta['bytes'],
            'position' => $meta['position'], 'model_bytes' => $size,
        ] + evaluate($net, $encoder, $meta, $samples);
    });
