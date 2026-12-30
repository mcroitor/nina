<?php
declare(strict_types=1);

namespace CodeLanguage;
require __DIR__ . '/cli.php';

cli('predict.php --model=DIR --input=FILE|- [--top=3]', ['model', 'input'], ['top' => '3'],
    function (array $args): array {
        $top = filter_var($args['top'], FILTER_VALIDATE_INT, ['options' => ['min_range' => 1]]);
        if (!$top) {
            throw new \InvalidArgumentException('Expected a positive integer for --top');
        }
        [$net, $encoder, $meta] = loadModel($args['model']);
        $input = $args['input'];
        if ($input !== '-' && !is_file(localPath($input))) {
            throw new \RuntimeException('Expected a regular input file');
        }
        $text = $input === '-' ? stream_get_contents(STDIN, $meta['bytes'])
            : @file_get_contents($input, false, null, 0, $meta['bytes']);
        if ($text === false) {
            throw new \RuntimeException('Cannot read input');
        }
        return classify($net, $meta['labels'], $encoder->encode($text), $top);
    });
