<?php
declare(strict_types=1);

namespace mc\nina\initializer;

use mc\nina\exception\ValidationException;
use const mc\MAX_WEIGHT;

/** Discrete, non-negative adaptations of fan-scaled initializers. */
abstract class FanInitializer implements Initializer
{
    public function __construct(protected bool $uniform = true) {}

    abstract protected function denominator(int $in, int $out): int;

    public function initialize(int $size, int $fanIn = 0, int $fanOut = 0): array
    {
        if ($size <= 0) {
            throw ValidationException::invalidValue('size', $size, 'positive integer');
        }
        $fan = $this->denominator($fanIn > 0 ? $fanIn : $size, $fanOut > 0 ? $fanOut : $size);
        $square = intdiv(($this->uniform ? 6 : 2) * MAX_WEIGHT * MAX_WEIGHT, $fan);
        // Integer square root, with a minimum scale of one for very wide layers.
        $scale = 1;
        while (($scale + 1) ** 2 <= $square) {
            ++$scale;
        }
        if ($this->uniform) {
            return (new RandomUniformInitializer(0, min(MAX_WEIGHT, $scale)))->initialize($size);
        }
        $weights = [];
        for ($i = 0; $i < $size; ++$i) {
            $weights[] = \mc\saturate(abs(self::randomNormal(0, $scale)));
        }
        return $weights;
    }

    /** Approximate a normal variate with twelve centered uniform byte samples. */
    public static function randomNormal(int $mean = 0, int $stddev = 1): int
    {
        if ($stddev < 0 || $stddev > 2 * MAX_WEIGHT) {
            throw ValidationException::outOfRange('stddev', $stddev, 0, 2 * MAX_WEIGHT);
        }
        $sum = -6 * MAX_WEIGHT;
        for ($i = 0; $i < 12; ++$i) {
            $sum += mt_rand(0, MAX_WEIGHT);
        }
        return $mean + \mc\rounded_div($sum * $stddev, \mc\WEIGHT_MODULUS);
    }
}
