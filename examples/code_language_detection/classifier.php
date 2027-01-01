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
    $encoded = static function () use ($samples, $encoder): iterable {
        foreach ($samples as [$index, $text]) {
            yield [$index, $encoder->encode($text)];
        }
    };
    return centroidsFromVectors($labels, $encoder->toArray()['dimension'], $encoded());
}

function centroidsFromVectors(array $labels, int $dimension, iterable $samples): array
{
    $counts = $skipped = array_fill(0, count($labels), 0);
    $sums = array_fill(0, count($labels), array_fill(0, $dimension, 0));
    foreach ($samples as [$index, $input]) {
        ++$counts[$index];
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
        $weights = array_map(static fn($x) => (int) round(15 * $x / $norm), $sums[$j]);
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
    $sgd = ($meta['method'] ?? null) === 'sgd';
    $hidden = $sgd ? ($meta['hidden'] ?? null) : 0;
    if ($sgd && (!in_array($hidden, [0, 32], true)
        || !in_array($meta['input_mode'] ?? null, ['dense', 'sparse'], true)
        || !in_array($meta['seed'] ?? null, [97, 98, 99], true)
        || !in_array($meta['batch'] ?? null, [1, 16, 64], true)
        || ($meta['learning_rate'] ?? null) !== 0.05 || ($meta['epochs'] ?? null) !== 10
        || ($meta['loss'] ?? null) !== 'cross_entropy'
        || !in_array($meta['best_epoch'] ?? null, range(1, 10), true))) {
        throw new RuntimeException('Invalid SGD configuration');
    }
    $format = $sgd ? ['method' => 'sgd', 'version' => 2, 'seed' => $meta['seed']] + FORMAT : FORMAT;
    foreach ($format as $field => $expected) {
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
    $last = $hidden ? 1 : 0;
    if ($net->GetNrLayers() !== $last + 1 || $net->GetLayer($last)->GetSize() !== count($labels)
        || ($hidden && $net->GetLayer(0)->GetSize() !== $hidden)) {
        throw new RuntimeException('Incompatible network shape');
    }
    for ($i = 0; $i < $hidden; ++$i) {
        $cell = $net->GetLayer(0)->GetCell($i);
        if ($cell->GetName() !== "hidden:$i" || $cell->GetSize() !== DIMENSION
            || !array_is_list($cell->GetDna())
            || !$cell->GetActivationFunction() instanceof \mc\nina\activation\ReLU) {
            throw new RuntimeException("Invalid hidden cell $i");
        }
    }
    foreach ($labels as $i => $label) {
        $cell = $net->GetLayer($last)->GetCell($i);
        $total = $meta['train_counts'][$i];
        $skip = $meta['skipped_empty'][$i];
        if (!validLabel($label) || ($i && strcmp($labels[$i - 1], $label) >= 0)
            || !is_int($total) || !is_int($skip) || $skip < 0 || $total <= $skip
            || $cell->GetName() !== "label:$label" || $cell->GetSize() !== ($hidden ?: DIMENSION)
            || !array_is_list($cell->GetDna())
            || !$cell->GetActivationFunction() instanceof Softmax) {
            throw new RuntimeException("Invalid class or weights at index $i");
        }
    }
    return [$net, $encoder, $meta, $size];
}

// Scale both normalized vectors to length ~15 so the dot product fits a byte before rounding.
function modelInput(SparseVector $input): SparseVector
{
    return new SparseVector($input->dimension(), array_map(
        static fn(int $v) => \mc\rounded_div($v, 17), $input->entries()
    ));
}

function classify(Network $net, array $labels, SparseVector $input, int $top): array
{
    $input = modelInput($input);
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
