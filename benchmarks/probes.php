<?php
declare(strict_types=1);

// Loaded only in a dedicated diagnostic process, before the library is compiled.
namespace mc;

// is_byte() starts here for every input coordinate.
function is_int(mixed $value): bool
{
    ++nina\Counters::$calls['numeric'];
    return \is_int($value);
}

namespace mc\nina;

function is_numeric(mixed $value): bool
{
    ++Counters::$calls['numeric'];
    return \is_numeric($value);
}

function is_finite(float $value): bool
{
    ++Counters::$calls['finite'];
    return \is_finite($value);
}

function array_chunk(array $array, int $length, bool $preserve_keys = false): array
{
    ++Counters::$calls['chunks'];
    return \array_chunk($array, $length, $preserve_keys);
}

function array_fill(int $start_index, int $count, mixed $value): array
{
    if ($start_index === 0 && $value === 0) {
        ++Counters::$calls['zero_vectors'];
    }
    return \array_fill($start_index, $count, $value);
}

function array_map(?callable $callback, array $array, array ...$arrays): array
{
    ++Counters::$calls['maps'];
    return \array_map($callback, $array, ...$arrays);
}

final class Counters
{
    public static array $calls = [
        'forward' => 0, 'clear' => 0, 'numeric' => 0, 'finite' => 0, 'gradients' => 0,
        'chunks' => 0, 'maps' => 0, 'regularization' => 0, 'zero_vectors' => 0,
    ];
}
