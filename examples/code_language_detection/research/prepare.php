<?php
declare(strict_types=1);

namespace CodeLanguage;

use RuntimeException;

require __DIR__ . '/../cli.php';

// Read pinned files as bytes only. The source directories are supplied offline.
cli('prepare.php --sources=LOCAL_ROOT --out=NEW_DIR [--test=original|fresh|combined|weights]', ['sources', 'out'],
    ['test' => 'original'], function (array $args): array {
    if (!in_array($args['test'], ['original', 'fresh', 'combined', 'weights'], true)) {
        throw new \InvalidArgumentException('Choose original, fresh, combined or weights');
    }
    $root = realpath(localPath($args['sources']));
    if (!$root || !is_dir($root)) {
        throw new RuntimeException('Expected a local directory with owner/repository subdirectories');
    }
    $out = localPath($args['out']);
    $lines = file(__DIR__ . '/sources.tsv', FILE_IGNORE_NEW_LINES);
    $header = "split\tlabel\tproject\tcommit\tsource\tsha256";
    if (!$lines || array_shift($lines) !== $header || count($lines) !== 672) {
        throw new RuntimeException('Unexpected source index');
    }
    $original = [];
    foreach (['fresh', 'combined', 'weights'] as $name) {
        if ($args['test'] === 'original') {
            break;
        }
        $fresh = file(__DIR__ . "/$name.tsv", FILE_IGNORE_NEW_LINES);
        if (!$fresh || array_shift($fresh) !== $header || count($fresh) !== 192) {
            throw new RuntimeException('Unexpected holdout index');
        }
        foreach ($lines as $line) {
            [, , $project, , , $digest] = explode("\t", $line);
            $original[$project] = $original[$digest] = true;
        }
        foreach ($fresh as $line) {
            [$split, , $project, , , $digest] = explode("\t", $line);
            if ($split !== 'test' || isset($original[$project]) || isset($original[$digest])) {
                throw new RuntimeException('Holdout overlaps the original corpus');
            }
        }
        $lines = array_merge(array_filter($lines, fn($line) => !str_starts_with($line, "test\t")), $fresh);
        if ($args['test'] === $name) {
            break;
        }
    }
    if (!@mkdir($out, 0700, true)) {
        throw new RuntimeException('Choose a new writable output directory');
    }
    $created = [];
    $write = static function (string $name, string $bytes) use (&$created, $out): void {
        $path = "$out/$name";
        $stream = @fopen($path, 'xb');
        if (!$stream) {
            throw new RuntimeException("Cannot create $name");
        }
        $created[] = $path;
        $length = @fwrite($stream, $bytes);
        if (!fclose($stream) || $length !== strlen($bytes)) {
            throw new RuntimeException("Incomplete write: $name");
        }
    };
    try {
        $manifest = '';
        $seen = [];
        foreach ($lines as $i => $line) {
            $columns = explode("\t", $line);
            if (count($columns) !== 6) {
                throw new RuntimeException('Invalid source row ' . ($i + 2));
            }
            [$split, $label, $project, $commit, $source, $digest] = $columns;
            $bytes = readFileBytes(sourcePath($root, "$project/$source"), 131072);
            if (strlen($bytes) < 1026 || !hash_equals($digest, hash('sha256', $bytes)) || isset($seen[$digest])) {
                throw new RuntimeException("Duplicate or unexpected bytes: $project@$commit $source");
            }
            $seen[$digest] = true;
            $path = sprintf('%04d.txt', $i + 1);
            $write($path, $bytes);
            $manifest .= json_encode(compact('path', 'label', 'project', 'split'),
                JSON_THROW_ON_ERROR | JSON_UNESCAPED_SLASHES) . "\n";
        }
        $write('corpus.jsonl', $manifest);
        $data = corpus("$out/corpus.jsonl");
        return ['files' => count($seen), 'labels' => $data['labels'], 'split_id' => $data['split_id']];
    } catch (\Throwable $e) {
        foreach ($created as $path) {
            @unlink($path);
        }
        @rmdir($out);
        throw $e;
    }
});
