<?php

namespace mc\nina\activation;

class ReLU implements ActivationFunction
{
    use ByteActivation;

    public function activate(int $x): int
    {
        return \mc\saturate($x);
    }

    public function derivative(int $x): int
    {
        // Use the inward one-sided slope at both endpoints of the byte interval.
        return (int) ($x >= 0 && $x <= \mc\MAX_WEIGHT);
    }

    public function getName(): string
    {
        return 'relu';
    }
}
