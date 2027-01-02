<?php

/**
 * Byte arithmetic and conversions for NiNa.
 *
 * @author Mihail Croitor
 */

namespace mc;

const WEIGHT_MODULUS = 256;
const MAX_WEIGHT = WEIGHT_MODULUS - 1;
const FIXED_ONE = 65536;
const MODEL_FORMAT = 'nina-wide-2.1';
const SIGNED_MODEL_FORMAT = 'nina-signed-2.2';
const SIGNED_ZERO = WEIGHT_MODULUS >> 1;
const LOGIT_SCALE = 16;

/** Fail before an overflowing PHP integer can silently become a float. */
function wide_int(int|float $value): int
{
    if (!is_int($value)) {
        throw nina\exception\ComputationException::numericalOverflow('integer arithmetic', $value);
    }
    return $value;
}

function gradient(int|float $value): int
{
    if (is_int($value)) return $value;
    if (!is_finite($value) || $value >= PHP_INT_MAX || $value <= PHP_INT_MIN) {
        throw nina\exception\ComputationException::invalidNumericalValue($value, 'gradient');
    }
    return (int) round($value);
}

/** Whole numeric values accepted as loss inputs without rounding or wrapping. */
function is_byte(mixed $value): bool
{
    return (is_int($value) || is_float($value))
        && $value >= 0 && $value <= MAX_WEIGHT && (int) $value == $value;
}

/** Round once at a numeric boundary; the mask also wraps negative integers. */
function byte(int|float $value): int
{
    if (is_int($value)) {
        return $value & MAX_WEIGHT;
    }
    if (!is_finite($value)) {
        throw nina\exception\ComputationException::invalidNumericalValue($value, 'byte');
    }
    return (int) fmod(round($value), WEIGHT_MODULUS) & MAX_WEIGHT;
}

/** Clamp an integer parameter or loss without wrapping. */
function saturate(int $value): int
{
    return max(0, min(MAX_WEIGHT, $value));
}

/** Deltas are signed amounts, not encoded gradient bytes. Round before adding. */
function adjust_weight(int $weight, int|float $delta): int
{
    if (is_float($delta) && !is_finite($delta)) {
        throw nina\exception\ComputationException::invalidNumericalValue($delta, 'parameter delta');
    }
    $step = max(-MAX_WEIGHT, min(MAX_WEIGHT, $delta));
    return saturate($weight + (int) round($step));
}

/** Nearest integer, ties away from zero. Denominator must be positive. */
function rounded_div(int $value, int $denominator): int
{
    if ($denominator === 0) {
        throw nina\exception\ComputationException::divisionByZero('rounded_div');
    }
    if ($denominator < 0) {
        throw nina\exception\ComputationException::domainError('rounded_div', $denominator, 'expected a positive denominator');
    }
    $q = intdiv($value, $denominator);
    $r = $value % $denominator;
    return abs($r) >= $denominator - abs($r) ? $q + ($value <=> 0) : $q;
}

/** Replace each x in the template with a random character from $chars. */
function uuid(
    string $chars = "0123456789abcdef",
    string $format = "xxxx-xxxx-xxxx-xxxx"
): string {
    if ($chars === "0123456789abcdef" && $format === "xxxx-xxxx-xxxx-xxxx") {
        return sprintf(
            '%04x-%04x-%04x-%04x',
            \mt_rand(0, 0xffff),
            \mt_rand(0, 0xffff),
            \mt_rand(0, 0xffff),
            \mt_rand(0, 0xffff)
        );
    }
    $result = "";
    $charsLen = \strlen($chars) - 1;
    $formatLen = \strlen($format);

    for ($i = 0; $i < $formatLen; $i++) {
        if ($format[$i] == "x") {
            $result .= $chars[\mt_rand(0, $charsLen)];
        } else {
            $result .= $format[$i];
        }
    }
    return $result;
}

/** Attempt a saturating ±1 step with probability $precision percent. */
function mutate(int $value, int $precision = 0): int
{
    $value = saturate($value);
    return mt_rand(1, 100) <= $precision ? adjust_weight($value, mt_rand(0, 1) ? 1 : -1) : $value;
}

/** @return list<int> Copies of $value wrapped to one byte. */
function array_create(int $size, int $value = 0): array
{
    return array_fill(0, $size, byte($value));
}

/** @param array<int> $array Byte values in output order. */
function array2string(array $array): string
{
    $result = "";
    foreach ($array as $value) {
        $result .= chr(byte($value));
    }
    return $result;
}

/**
 * A positive size truncates the input or pads it with zeros.
 *
 * @return list<int> Raw bytes.
 */
function string2array(string $string, int $array_size = 0): array
{
    $result = [];
    if ($array_size == 0) {
        $array_size = strlen($string);
    }
    $len = strlen($string) < $array_size ? strlen($string) : $array_size;
    for ($i = 0; $i < $len; $i++) {
        $result[] = ord($string[$i]);
    }
    for ($i = $len; $i < $array_size; $i++) {
        $result[] = 0;
    }
    return $result;
}

/** @throws \InvalidArgumentException If the vectors have different lengths. */
function euclidean_distance(array $a, array $b): float
{
    $len_a = \count($a);
    $len_b = \count($b);
    if ($len_a != $len_b) {
        throw new \InvalidArgumentException("Arrays must have the same size: {$len_a} != {$len_b}");
    }

    $result = 0;
    for ($i = 0; $i < $len_a; $i++) {
        $result += ($a[$i] - $b[$i]) ** 2;
    }
    return sqrt($result);
}
