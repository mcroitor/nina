<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{Cell, Layer, Network};
use mc\nina\activation\Softmax;
use mc\nina\text\{HashingEncoder, NGramEncoder, TextEncoder};

function checkText(bool $ok, string $message): void
{
    if (!$ok) {
        throw new RuntimeException($message);
    }
}

function rejectText(callable $call): void
{
    try {
        $call();
    } catch (InvalidArgumentException) {
        return;
    }
    throw new RuntimeException('Invalid encoder configuration accepted');
}

// TX-A: fixed vectors independent of the implementation.
foreach ([
    ['abcde', 3, 16, [2 => 1, 9 => 1, 15 => 1]],
    ['ababa', 3, 16, [14 => 3]],
    ['aaaa', 3, 4096, [813 => 2]],
    ['ab', 3, 4096, []],
    ['', 1, 16, []],
] as [$text, $n, $d, $expected]) {
    $raw = (new HashingEncoder($d, $n, 'none'))->encode($text);
    checkText($raw->dimension() === $d && $raw->entries() === $expected, "counts: $text");
    $unit = (new HashingEncoder($d, $n))->encode($text);
    $normalized = array_map(fn($x) => (int) round(255 / sqrt(count($expected))), $expected);
    checkText($unit->entries() === $normalized, "normalization: $text");
}
$grams = new NGramEncoder(2);
checkText(iterator_to_array($grams->grams('я')) === ['я'], 'two-byte character');
checkText(iterator_to_array($grams->grams("a\0b")) === ["a\0", "\0b"], 'overlap');
$sample = "\xEF\xBB\xBFȘtiință\r\nA a\0\xff\x80я";
foreach ([1, 2, 3, 8] as $n) {
    $windows = iterator_to_array((new NGramEncoder($n))->grams($sample));
    $total = strlen($sample) - $n + 1;
    checkText(count($windows) === $total, 'window count');
    for ($i = 0; $i < $total; ++$i) {
        checkText($windows[$i] === substr($sample, $i, $n), 'raw bytes');
    }
    $x = (new HashingEncoder(2, $n, 'none'))->encode($sample);
    checkText(array_sum($x->entries()) == $total, 'mass after collisions');
}

// TX-B: no implicit defaults or scalar coercion when importing a manifest.
$encoder = new HashingEncoder();
$config = $encoder->toArray();
checkText($encoder instanceof TextEncoder && $config === [
    'type' => 'hashing', 'version' => 'byte-ngram-v2', 'unit' => 'byte',
    'hash' => 'crc32-low-bits', 'n' => 3, 'dimension' => 4096, 'normalization' => 'l2',
], 'default manifest');
foreach ([
    'n' => [0, 9, '3', 3.0, true],
    'dimension' => [0, 1, 1000, 1 << 25, '16', 16.0],
    'normalization' => [false, 'L2', 'unknown'],
    'hash' => ['md5'], 'type' => ['other'], 'version' => [1, 'v2'], 'unit' => ['char'],
] as $key => $badValues) {
    foreach ($badValues as $value) {
        rejectText(fn() => HashingEncoder::fromArray([$key => $value] + $config));
    }
    rejectText(fn() => HashingEncoder::fromArray(array_diff_key($config, [$key => true])));
}
rejectText(fn() => HashingEncoder::fromArray($config + ['extra' => null]));
$custom = new HashingEncoder(128, 8, 'none');
$json = json_encode(array_reverse($custom->toArray()), JSON_THROW_ON_ERROR);
$restored = HashingEncoder::fromArray(json_decode($json, true, flags: JSON_THROW_ON_ERROR));
checkText($restored->toArray() === $custom->toArray()
    && $restored->encode($sample)->entries() === $custom->encode($sample)->entries(), 'JSON round trip');

// TX-C: the input string already exists before measuring auxiliary memory.
$wide = new HashingEncoder(1 << 24, 3, 'none');
foreach (['abcde', str_repeat('a', 262144)] as $text) {
    memory_reset_peak_usage();
    $base = memory_get_usage();
    $x = $wide->encode($text);
    checkText(memory_get_peak_usage() - $base < 131072, 'unexpected dense or window buffer');
    checkText($x->dimension() === 1 << 24 && array_sum($x->entries()) === (strlen($text) - 2) % 256, 'wide vector');
}

// Independent dense reference using the hexadecimal CRC32B representation.
$dense = array_fill(0, 4096, 0.0);
for ($i = 0; $i <= strlen($sample) - 3; ++$i) {
    $bucket = hexdec(substr(hash('crc32b', substr($sample, $i, 3)), -3));
    ++$dense[$bucket];
}
$norm = sqrt(array_sum(array_map(fn($x) => $x * $x, $dense)));
$dense = array_map(fn($x) => (int) round(255 * $x / $norm), $dense);
$sparse = $encoder->encode($sample);
checkText($sparse->toDense() === $dense, 'independent features');
$cells = [];
foreach ([5, 7, 11] as $p) {
    $weights = array_map(fn($i) => $i % $p, array_keys($dense));
    $cells[] = new Cell("c$p", $weights, new Softmax(), 25);
}
$net = new Network('text', [new Layer('output', $cells)]);
checkText($net->calculateSparse($sparse) === $net->Calculate($dense), 'dense prediction');
echo "TX-A through TX-C passed\n";
