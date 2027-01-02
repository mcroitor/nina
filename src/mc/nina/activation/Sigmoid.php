<?php

namespace mc\nina\activation;

use const mc\MAX_WEIGHT;

class Sigmoid implements ActivationFunction
{
    use ByteActivation;

    public function activate(int $x): int
    {
        return self::logistic(\mc\saturate($x) - (\mc\WEIGHT_MODULUS >> 1));
    }

    public function derivative(int $x): int
    {
        $y = $this->activate($x);
        return \mc\rounded_div($y * (MAX_WEIGHT - $y), MAX_WEIGHT * self::SCALE);
    }

    public function getName(): string
    {
        return 'sigmoid';
    }
}
