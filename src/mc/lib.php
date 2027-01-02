<?php

/**
 * Helper functions library for neural networks
 * 
 * Contains utilities for UUID generation, weight mutation, data conversion
 * between formats, and distance calculations between vectors.
 * 
 * @package mc
 * @author Mihail Croitor
 * @version 1.0
 */

namespace mc;

const WEIGHT_MODULUS = 256;
const MAX_WEIGHT = WEIGHT_MODULUS - 1;
const FIXED_ONE = 65536;
const MODEL_FORMAT = 'nina-wide-2.1';

/** Fail before an overflowing PHP integer can silently become a float. */
function wide_int(int|float $value): int
{
    if (!is_int($value)) {
        throw nina\exception\ComputationException::invalidNumericalValue($value, 'integer overflow');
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
const LOGIT_SCALE = 16;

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
    $q = intdiv($value, $denominator);
    $r = $value % $denominator;
    return abs($r) >= $denominator - abs($r) ? $q + ($value <=> 0) : $q;
}

/**
 * Generates a random string in the specified format
 * 
 * Uses the given character set to create a string by pattern,
 * where 'x' is replaced with a random character from the set.
 * 
 * @param string $chars Character set for generation (default hex digits)
 * @param string $format String template, where 'x' - places for random characters
 * 
 * @return string Generated string by template
 * 
 * @example
 * ```php
 * $id = uuid(); // "a1b2-c3d4-e5f6-7890"
 * $custom = uuid("ABC", "x-x-x"); // "A-C-B"
 * ```
 */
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

/**
 * Mutates a value with given probability
 * 
 * Attempts a one-unit step in either direction with the given probability.
 * 
 * @param int $value Original byte for mutation
 * @param int $precision Mutation probability in percent (0-100)
 * 
 * @return int Mutated byte
 * 
 * @example
 * ```php
 * $weight = 128;
 * $mutated = mutate($weight, 10); // 10% probability of change
 * ```
 */
function mutate(int $value, int $precision = 0): int
{
    $value = saturate($value);
    return mt_rand(1, 100) <= $precision ? adjust_weight($value, mt_rand(0, 1) ? 1 : -1) : $value;
}

/**
 * Limits a number to the specified range (default [0, 1])
 * 
 * If the number is less than $min, returns $min.
 * If the number is greater than $max, returns $max.
 * Otherwise returns the original number.
 * 
 * @param float $number Number to limit
 * @param float $min Minimum allowed value (default 0.0)
 * @param float $max Maximum allowed value (default 1.0)
 * 
 * @return float Limited number in range [$min, $max]
 * 
 * @example
 * ```php
 * $limited = limit(-0.5); // 0.0
 * $limited = limit(1.5);  // 1.0
 * $limited = limit(0.7);  // 0.7
 * ```
 */
function limit(float $number, float $min = 0., float $max = 1.): float
{
    if ($number < $min) {
        return $min;
    }
    if ($number > $max) {
        return $max;
    }
    return $number;
}

/**
 * Creates an array of specified size with default value
 * 
 * @param int $size Size of the array to create
 * @param int $value Value to fill the array with (default 0)
 * 
 * @return array Array of specified size filled with value
 * 
 * @example
 * ```php
 * $zeros = array_create(5);        // [0, 0, 0, 0, 0]
 * $ones = array_create(3, 1);    // [1, 1, 1]
 * ```
 */
function array_create(int $size, int $value = 0): array
{
    return array_fill(0, $size, byte($value));
}

/**
 * Creates an array of specified size filled with random bytes
 * 
 * @param int $size Size of the array to create
 * 
 * @return array Array of specified size filled with random values
 */
function array_random(int $size): array
{
    $result = [];
    for ($i = 0; $i < $size; $i++) {
        $result[$i] = mt_rand(0, MAX_WEIGHT);
    }
    return $result;
}

/**
 * Prints array contents to console
 * 
 * Prints each array element separated by space and adds
 * a newline at the end.
 * 
 * @param array $array Array to output
 * 
 * @return void
 * 
 * @example
 * ```php
 * print_array([1.5, 2.3, 0.8]); // Outputs: "1.5 2.3 0.8 \n"
 * ```
 */
function print_array(array $array): void
{
    foreach ($array as $value) {
        echo "{$value} ";
    }
    echo PHP_EOL;
}

/**
 * Converts a character to a float from 0 to 1
 * 
 * Converts the ASCII code of a character to a normalized value
 * in range [0, 1] by dividing by 255.
 * 
 * @param string $char Character to convert
 * 
 * @return float Normalized ASCII code value (0-1)
 * 
 * @example
 * ```php
 * $normalized = char2float('A'); // 65/255 ≈ 0.255
 * $normalized = char2float(' '); // 32/255 ≈ 0.125
 * ```
 */
function char2float(string $char): float
{
    return \ord($char) / 255;
}

/**
 * Converts a float to a character
 * 
 * Converts a normalized value (0-1) to a character
 * by multiplying by 255 and converting to ASCII code.
 * 
 * @param float $value Normalized value (0-1)
 * 
 * @return string Character corresponding to the ASCII code
 * 
 * @example
 * ```php
 * $char = float2char(0.255); // Approximately 'A' (code 65)
 * $char = float2char(0.125); // Approximately ' ' (code 32)
 * ```
 */
function float2char(float $value): string
{
    return \chr(\intval(limit($value) * 255));
}

/**
 * Converts an array of bytes to a string
 * 
 * Converts each array element to a character and combines them into a string.
 * 
 * @param array<int> $array Byte values
 * 
 * @return string String created from character array
 * 
 * @example
 * ```php
 * $string = array2string([65, 66, 67]); // ABC
 * ```
 */
function array2string(array $array): string
{
    $result = "";
    foreach ($array as $value) {
        $result .= chr(byte($value));
    }
    return $result;
}

/**
 * Converts a string to an array of bytes
 * 
 * If the specified array size is larger than string length, pads with zeros.
 * 
 * @param string $string String to convert
 * @param int $array_size Desired array size (0 = string length)
 * 
 * @return array<int> Byte values
 * 
 * @example
 * ```php
 * $array = string2array("ABC");    // [65, 66, 67]
 * $array = string2array("AB", 5);  // [65, 66, 0, 0, 0]
 * ```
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

/**
 * Calculates Euclidean distance between two vector
 * 
 * Calculates the square root of the sum of squared differences of elements.
 * Arrays must have the same size.
 * 
 * @param array $a First vector
 * @param array $b Second vector
 * 
 * @return float Euclidean distance between vectors
 * 
 * @example
 * ```php
 * $distance = euclidean_distance([1, 2], [4, 6]); // sqrt((1-4)² + (2-6)²) = 5
 * ```
 */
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

/**
 * Calculates Manhattan distance between two vectors or strings
 * 
 * Calculates the sum of absolute differences of corresponding elements.
 * Arrays must have the same size.
 * 
 * @param array|string $a First vector
 * @param array|string $b Second vector
 * 
 * @return float Manhattan distance between vectors, -1 on error
 * 
 * @example
 * ```php
 * $distance = manhattan_distance([1, 2], [4, 6]); // |1-4| + |2-6| = 7
 * ```
 */
function manhattan_distance(array $a, array $b): float
{
    $len_a = \count($a);
    $len_b = \count($b);
    if ($len_a != $len_b) {
        throw new \InvalidArgumentException("Arrays must have the same size: {$len_a} != {$len_b}");
    }

    $result = 0;
    for ($i = 0; $i < $len_a; $i++) {
        $result += abs($a[$i] - $b[$i]);
    }
    return $result;
}
