<?php

namespace mc\nina\initializer;

use mc\nina\exception\ValidationException;

/**
 * Random Uniform weight initializer.
 * 
 * Initializes weights with uniform distribution in range [min, max].
 * 
 * @package mc\nina\initializer
 * @author Mihail Croitor
 * @version 1.0.0
 */
class RandomUniformInitializer implements Initializer
{
    private int $min;
    private int $max;

    /**
     * Inclusive byte bounds.
     */
    public function __construct(int $min = 0, int $max = \mc\MAX_WEIGHT)
    {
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
