<?php

namespace mc\nina\initializer;

require_once __DIR__ . '/SignedInitializer.php';

use mc\nina\exception\ValidationException;

/**
 * Random Uniform weight initializer.
 * 
 * Initializes weights with uniform distribution in range [min, max].
 * 
 * @package mc\nina\initializer
 * @author Mihail Croitor
 */
class RandomUniformInitializer implements SignedInitializer
{
    private int $min;
    private int $max;
    private bool $defaultRange;

    /**
     * Inclusive byte bounds. Without bounds, use small effective weights.
     */
    public function __construct(?int $min = null, ?int $max = null)
    {
        $this->defaultRange = $min === null && $max === null;
        $min ??= $this->defaultRange ? 1 : 0;
        $max ??= $this->defaultRange ? 3 : \mc\MAX_WEIGHT;
        if ($min < 0 || $min >= $max || $max > \mc\MAX_WEIGHT) {
            throw ValidationException::invalidValue('range', "$min..$max", '0 <= min < max <= 255');
        }
        $this->min = $min;
        $this->max = $max;
    }

    public function getName(): string
    {
        return 'random_uniform';
    }

    public function initializeSigned(int $size, int $fanIn, int $fanOut): array
    {
        $weights = $this->initialize($size, $fanIn, $fanOut);
        if ($this->defaultRange) {
            foreach ($weights as $i => $value) {
                $weights[$i] = \mc\SIGNED_ZERO + $value;
            }
        }
        return $weights;
    }

    public function initialize(int $size, int $fanIn = 0, int $fanOut = 0): array
    {
        if ($size <= 0) {
            throw ValidationException::invalidValue('size', $size, 'positive integer');
        }

        $weights = [];
        for ($i = 0; $i < $size; $i++) {
            $weights[] = mt_rand($this->min, $this->max);
        }
        return $weights;
    }
}
