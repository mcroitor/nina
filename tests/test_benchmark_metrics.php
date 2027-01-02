<?php
declare(strict_types=1);

require_once __DIR__ . '/../examples/digit_recognition/common.php';
require_once __DIR__ . '/../benchmarks/digit-robustness.php';
require_once __DIR__ . '/../benchmarks/serialization.php';

use function NinaBench\{fingerprint, scoreTwoFlips};

$train = $single = [];
foreach (getBaseDigitPatterns() as $digit => $pattern) {
    $x = array_map('intval', $pattern);
    $y = array_fill(0, 10, 0);
    $y[$digit] = 1;
    $train[] = [$x, $y];
    foreach ($x as $i => $value) {
        $variant = $x;
        $variant[$i] ^= 1;
        $single[] = [$variant, $y];
    }
}
$metrics = scoreTwoFlips($train, $single, static fn(array $input) => array_fill(0, 10, 1));
if ($metrics['two_flip_test'] !== 5950 || $metrics['conflicting_labels'] !== 6
    || $metrics['two_flip_ties'] !== 5950 || $metrics['two_flip_hits'] !== 595
    || $metrics['unambiguous_two_flip_hits'] !== 595 || $metrics['unambiguous_two_flip_test'] !== 5944
    || $metrics['max_hits_if_single_perfect'] !== 5944) {
    throw new RuntimeException('Incorrect overlap or tie statistics');
}
// Both models predict the same saturated value on every probe. The encoding itself must be hashed.
$size = 0;
$hashes = [];
foreach ([false, true] as $signed) {
    $model = new Network('n', [new Layer('l', [new Cell('x', [128], bias: 255, signed: $signed)])]);
    $hashes[] = fingerprint($model, 1, $size);
    if (fingerprint(Network::Load($model->Json()), 1, $size) !== end($hashes)) {
        throw new RuntimeException('Fingerprint changed on JSON round trip');
    }
}
if ($hashes[0] === $hashes[1]) {
    throw new RuntimeException('Fingerprint ignores signed weights');
}
echo "Digit robustness and model fingerprints passed\n";
