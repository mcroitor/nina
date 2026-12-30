<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\{Cell, Layer, Network};
use mc\nina\activation\Softmax;
use mc\nina\serialization\BinaryModelSerializer;
use mc\nina\text\HashingEncoder;
use mc\nina\text\TextEncoder;
use mc\nina\vector\SparseVector;
use RuntimeException;

const DIMENSION = 4096;
const FORMAT = ['task' => 'code-language', 'version' => 1, 'method' => 'centroid',
    'file' => 'model.nina', 'dimension' => DIMENSION, 'seed' => 97];

function fit(array $data, int $bytes, string $position): array
{
    $encoder = new HashingEncoder(DIMENSION, 3, 'l2');
    $labels = $data['labels'];
    [$net, $counts, $skipped] = fitCentroids($labels, $encoder, fragments($data, 'train', $bytes, $position));
    $meta = FORMAT + [
        'nina_version' => NINA_VERSION, 'encoder' => $encoder->toArray(), 'labels' => $labels,
        'bytes' => $bytes, 'position' => $position, 'source' => $data['source'],
        'split_id' => $data['split_id'], 'train_counts' => $counts, 'skipped_empty' => $skipped,
    ];
    return [$net, $meta];
}

function fitCentroids(array $labels, TextEncoder $encoder, iterable $samples): array
{
    $counts = $skipped = array_fill(0, count($labels), 0);
    $sums = array_fill(0, count($labels), array_fill(0, $encoder->toArray()['dimension'], 0.0));
    foreach ($samples as [$index, $text]) {
        ++$counts[$index];
        $input = $encoder->encode($text);
        if (!$input->nnz()) {
            ++$skipped[$index];
            continue;
        }
        foreach ($input->entries() as $i => $value) {
            $sums[$index][$i] += $value;
        }
    }
    $cells = [];
    foreach ($labels as $j => $label) {
        $norm = sqrt(array_sum(array_map(static fn($x) => $x * $x, $sums[$j])));
        if (!$norm) {
            throw new RuntimeException("No usable training features for $label");
        }
        $weights = array_map(static fn($x) => $x / $norm, $sums[$j]);
        $cells[] = new Cell("label:$label", $weights, new Softmax());
        unset($sums[$j]);
    }
    return [new Network('languages', [new Layer('centroids', $cells)]), $counts, $skipped];
}

function saveModel(string $out, Network $network, array $meta): array
{
    $out = localPath($out);
    if (!@mkdir($out, 0777, true)) {
        throw new RuntimeException('Choose a new writable output directory');
    }
    $path = "$out/model.nina";
    try {
        (new BinaryModelSerializer())->save($network, $path);
        $meta['sha256'] = @hash_file('sha256', $path);
        if ($meta['sha256'] === false) {
            throw new RuntimeException('Cannot verify saved model');
        }
        $json = json_encode($meta, JSON_THROW_ON_ERROR | JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE) . "\n";
        $stream = @fopen("$out/manifest.json", 'xb');
        if (!$stream) {
            throw new RuntimeException('Cannot create manifest');
        }
        $written = @fwrite($stream, $json);
        if (!fclose($stream) || $written !== strlen($json)) {
            @unlink("$out/manifest.json");
            throw new RuntimeException('Incomplete manifest write');
        }
        return $meta;
    } catch (\Throwable $e) {
        if (isset($meta['sha256'])) {
            @unlink($path);
        }
        @rmdir($out);
        throw $e;
    }
}

function loadModel(string $dir): array
{
    $dir = localPath($dir);
    $meta = json_decode(readFileBytes("$dir/manifest.json", 131072), true, 12, JSON_THROW_ON_ERROR);
    foreach (FORMAT as $field => $expected) {
        if (($meta[$field] ?? null) !== $expected) {
            throw new RuntimeException("Invalid model field: $field");
        }
    }
    $labels = $meta['labels'] ?? null;
    if (!is_array($labels) || !array_is_list($labels) || count($labels) < 2 || count($labels) > MAX_CLASSES
        || !in_array($meta['bytes'] ?? null, LENGTHS, true)
        || !in_array($meta['position'] ?? null, POSITIONS, true)
        || !is_string($meta['nina_version'] ?? null) || !is_string($meta['source']['manifest'] ?? null)
        || !is_array($meta['encoder'] ?? null)) {
        throw new RuntimeException('Invalid model metadata');
    }
    foreach ([$meta['split_id'] ?? null, $meta['source']['sha256'] ?? null, $meta['sha256'] ?? null] as $digest) {
        if (!is_string($digest) || !preg_match('/^[a-f0-9]{64}$/D', $digest)) {
            throw new RuntimeException('Invalid SHA-256 field');
        }
    }
    foreach (['train_counts', 'skipped_empty'] as $key) {
        if (!is_array($meta[$key] ?? null) || !array_is_list($meta[$key]) || count($meta[$key]) !== count($labels)) {
            throw new RuntimeException("Invalid $key");
        }
    }
    try {
        $encoder = HashingEncoder::fromArray($meta['encoder']);
    } catch (\InvalidArgumentException $e) {
        throw new RuntimeException('Invalid encoder metadata: ' . $e->getMessage(), 0, $e);
    }
    if ($encoder->toArray() !== (new HashingEncoder(DIMENSION, 3, 'l2'))->toArray()) {
        throw new RuntimeException('Incompatible encoder');
    }
    [$net, $digest, $size] = (new BinaryModelSerializer())->loadWithDigest("$dir/model.nina");
    if (!hash_equals($meta['sha256'], bin2hex($digest))) {
        throw new RuntimeException('Model SHA-256 mismatch');
    }
    if ($net->GetNrLayers() !== 1 || $net->GetLayer(0)->GetSize() !== count($labels)) {
        throw new RuntimeException('Incompatible network shape');
    }
    foreach ($labels as $i => $label) {
        $cell = $net->GetLayer(0)->GetCell($i);
        $total = $meta['train_counts'][$i];
        $skip = $meta['skipped_empty'][$i];
        if (!validLabel($label) || ($i && strcmp($labels[$i - 1], $label) >= 0)
            || !is_int($total) || !is_int($skip) || $skip < 0 || $total <= $skip
            || $cell->GetName() !== "label:$label" || $cell->GetSize() !== DIMENSION
            || !array_is_list($cell->GetDna()) || $cell->getBias() !== null
            || !$cell->GetActivationFunction() instanceof Softmax) {
            throw new RuntimeException("Invalid class or weights at index $i");
        }
    }
    return [$net, $encoder, $meta, $size];
}

function classify(Network $net, array $labels, SparseVector $input, int $top): array
{
    if (!$input->nnz()) {
        return ['label' => 'unknown', 'candidates' => []];
    }
    $candidates = [];
    foreach ($net->calculateSparse($input) as $index => $score) {
        $candidates[] = ['label' => $labels[$index], 'index' => $index, 'score' => $score];
    }
    usort($candidates, static fn($a, $b) => ($b['score'] <=> $a['score']) ?: ($a['index'] <=> $b['index']));
    return ['label' => $candidates[0]['label'], 'candidates' => array_slice($candidates, 0, $top)];
}
