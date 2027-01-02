<?php

namespace mc\nina\activation;

use const mc\MAX_WEIGHT;
use function mc\rounded_div;

/** Shared integer approximation: 16 byte steps per unit of logit. */
trait ByteActivation
{
    private const int SCALE = \mc\LOGIT_SCALE;
    private const int ONE = 100000;

    /** Fixed-point exp(-gap / 16), with a bounded lookup table. */
    private static function decay(int $gap): int
    {
        if ($gap >= 256) return 0;
        static $table = [self::ONE];
        for ($i = count($table); $i <= $gap; ++$i) {
            $table[] = intdiv($table[$i - 1] * 9394, 10000);
        }
        return $table[$gap];
    }

    private static function logistic(int $offset): int
    {
        $small = self::decay(abs($offset));
        return rounded_div(MAX_WEIGHT * ($offset < 0 ? $small : self::ONE), self::ONE + $small);
    }

    public function getRange(): array
    {
        return [0, MAX_WEIGHT];
    }

    public static function create(): static
    {
        return new static();
    }
}
