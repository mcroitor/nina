<?php
declare(strict_types=1);

namespace CodeLanguage;

require_once __DIR__ . '/../../src/autoload.php';
require_once __DIR__ . '/corpus.php';
require_once __DIR__ . '/classifier.php';

function cli(string $usage, array $required, array $defaults, callable $run): void
{
    $args = array_slice($_SERVER['argv'], 1);
    if ($args === ['--help']) {
        echo "Usage: php $usage\n";
        exit(0);
    }
    try {
        $options = [];
        foreach ($args as $arg) {
            if (!preg_match('/^--([a-z]+(?:-[a-z]+)*)=(.+)$/D', $arg, $m)
                || (!in_array($m[1], $required, true) && !isset($defaults[$m[1]]))
                || isset($options[$m[1]])) {
                throw new \InvalidArgumentException('Invalid or repeated option');
            }
            $options[$m[1]] = $m[2];
        }
        foreach ($required as $key) {
            if (!isset($options[$key])) {
                throw new \InvalidArgumentException("Missing --$key");
            }
        }
        $result = $run($options + $defaults);
        echo json_encode($result, JSON_THROW_ON_ERROR | JSON_UNESCAPED_UNICODE | JSON_PRETTY_PRINT), "\n";
    } catch (\InvalidArgumentException $e) {
        fwrite(STDERR, $e->getMessage() . "\nUsage: php $usage\n");
        exit(2);
    } catch (\Throwable $e) {
        fwrite(STDERR, $e->getMessage() . "\n");
        exit(1);
    }
}

function localPath(string $path): string
{
    if ($path === '' || str_contains($path, "\0") || str_contains($path, '://')) {
        throw new \RuntimeException('Expected a local path');
    }
    return $path;
}

function readFileBytes(string $path, int $limit): string
{
    if (!is_file(localPath($path))) {
        throw new \RuntimeException("Expected a regular file: $path");
    }
    $bytes = @file_get_contents($path, false, null, 0, $limit + 1);
    if ($bytes === false || strlen($bytes) > $limit) {
        throw new \RuntimeException("Cannot read file or exceeds $limit bytes: $path");
    }
    return $bytes;
}
