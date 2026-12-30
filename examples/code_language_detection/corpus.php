<?php
declare(strict_types=1);

namespace CodeLanguage;

use RuntimeException;

const SPLITS = ['train', 'validation', 'test'];
const LENGTHS = [64, 256, 1024];
const POSITIONS = ['prefix', 'start', 'middle'];
const MAX_CLASSES = 122; // BinaryModelSerializer: 500000 weights / 4096.

function validLabel(mixed $label): bool
{
    return is_string($label) && $label !== '' && trim($label) === $label
        && strlen($label) <= 128 && $label !== 'unknown' && !preg_match('/[\x00-\x1f]/', $label);
}

function sourcePath(string $root, string $relative): string
{
    $relative = str_replace('\\', '/', $relative);
    if (strpbrk($relative, ":\0") !== false || array_intersect(explode('/', $relative), ['', '.', '..'])) {
        throw new RuntimeException("Invalid relative path: $relative");
    }
    $prefix = rtrim($root, DIRECTORY_SEPARATOR) . DIRECTORY_SEPARATOR;
    $path = realpath($prefix . $relative);
    if ($path === false || !str_starts_with($path, $prefix) || !is_file($path)) {
        throw new RuntimeException("Missing file or path outside corpus: $relative");
    }
    return $path;
}

/** Validate all splits before selecting any fragment. Keep file digests, not source bodies. */
function corpus(string $manifest): array
{
    $jsonl = readFileBytes($manifest, 4 * 1024 * 1024);
    $root = dirname(realpath($manifest));
    $projects = $digests = $classes = $rows = [];
    $id = hash_init('sha256');
    hash_update($id, $jsonl);
    foreach (explode("\n", rtrim($jsonl, "\r\n")) as $i => $line) {
        if ($i >= 20000 || strlen($line) > 8192) {
            throw new RuntimeException('Corpus exceeds 20000 rows or 8192 bytes per row');
        }
        $row = json_decode($line, true, 8, JSON_THROW_ON_ERROR);
        $split = $row['split'] ?? null;
        $project = $row['project'] ?? null;
        $label = $row['label'] ?? null;
        if (!in_array($split, SPLITS, true) || !is_string($project) || trim($project) === ''
            || !validLabel($label) || !is_string($row['path'] ?? null)) {
            throw new RuntimeException('Invalid corpus row ' . ($i + 1));
        }
        $path = sourcePath($root, $row['path']);
        $size = filesize($path);
        if (!$size || $size > 16777216 || !($digest = @hash_file('sha256', $path))) {
            throw new RuntimeException("Empty, unreadable or oversized file: $path");
        }
        if (($projects[$project] ?? $split) !== $split || ($digests[$digest] ?? $split) !== $split) {
            throw new RuntimeException("Project or identical file shared across splits: $path");
        }
        $projects[$project] = $digests[$digest] = $split;
        $classes[":$label"][$split] = true;
        hash_update($id, $digest);
        $rows[] = compact('path', 'split', 'label', 'digest', 'size');
    }
    if (count($classes) < 2 || count($classes) > MAX_CLASSES) {
        throw new RuntimeException('Expected 2 to ' . MAX_CLASSES . ' classes');
    }
    $labels = [];
    foreach ($classes as $key => $parts) {
        if (count($parts) !== count(SPLITS)) {
            throw new RuntimeException("Missing split for class $key");
        }
        $labels[] = substr($key, 1);
    }
    sort($labels, SORT_STRING);
    return ['labels' => $labels, 'rows' => $rows, 'split_id' => hash_final($id),
        'source' => ['manifest' => basename($manifest), 'sha256' => hash('sha256', $jsonl)]];
}

function eligible(int $size, int $bytes, string $position): bool
{
    return $position === 'prefix' || $size >= $bytes + ($position === 'middle' ? 2 : 0);
}

/** One candidate per file. Exact windows exclude files that are too short. */
function fragments(array $data, string $split, int $bytes, string $position): iterable
{
    $indices = array_flip($data['labels']);
    foreach ($data['rows'] as $row) {
        if ($row['split'] !== $split || !eligible($row['size'], $bytes, $position)) {
            continue;
        }
        $text = readFileBytes($row['path'], 16777216);
        if (hash('sha256', $text) !== $row['digest']) {
            throw new RuntimeException('Corpus changed during processing');
        }
        $extra = strlen($text) - $bytes;
        $offset = $position === 'middle' ? intdiv($extra, 2) : 0;
        yield [$indices[$row['label']], substr($text, $offset, $bytes)];
    }
}
