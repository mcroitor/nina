<?php
declare(strict_types=1);

namespace mc\nina\initializer;

require_once __DIR__ . '/SignedInitializer.php';

use mc\nina\exception\ValidationException;
use const mc\MAX_WEIGHT;

/** Discrete fan-scaled initializers, returning stored bytes in either mode. */
abstract class FanInitializer implements SignedInitializer
{
    private bool $signed = false;

    public function __construct(protected bool $uniform = true) {}

    abstract protected function denominator(int $in, int $out): int;

    public function initialize(int $size, int $fanIn = 0, int $fanOut = 0): array
    {
        return $this->initializeBytes($size, $fanIn, $fanOut, $this->signed);
    }

    public function initializeSigned(int $size, int $fanIn, int $fanOut): array
    {
        // Keep initialize() as the dispatch point for existing He/Xavier subclasses.
        $previous = $this->signed;
        $this->signed = true;
        try {
            return $this->initialize($size, $fanIn, $fanOut);
        } finally {
            $this->signed = $previous;
        }
    }

    public function initializeBytes(int $size, int $fanIn, int $fanOut, bool $signed): array
    {
        if ($size <= 0) {
            throw ValidationException::invalidValue('size', $size, 'positive integer');
        }
        $fan = $this->denominator($fanIn > 0 ? $fanIn : $size, $fanOut > 0 ? $fanOut : $size);
        $limit = $signed ? \mc\SIGNED_ZERO - 1 : MAX_WEIGHT;
        $square = intdiv(($this->uniform ? 6 : 2) * $limit * $limit, $fan);
        // Integer square root, with a minimum scale of one for very wide layers.
        $scale = 1;
        while (($scale + 1) ** 2 <= $square) {
            ++$scale;
        }
        if ($this->uniform) {
            if ($signed) {
                $radius = min($limit, $scale);
                return (new RandomUniformInitializer(\mc\SIGNED_ZERO - $radius, \mc\SIGNED_ZERO + $radius))->initialize($size);
            }
            return (new RandomUniformInitializer(0, min(MAX_WEIGHT, $scale)))->initialize($size);
        }
        $weights = [];
        for ($i = 0; $i < $size; ++$i) {
            $sample = self::randomNormal(0, $scale);
            $weights[] = \mc\saturate($signed ? \mc\SIGNED_ZERO + $sample : abs($sample));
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
