<?php

namespace mc\nina\activation;

use const mc\MAX_WEIGHT;

class Tanh implements ActivationFunction
{
    use ByteActivation;

    public function activate(int $x): int
    {
        // (1 + tanh(z)) / 2 = sigmoid(2z).
        return self::logistic(2 * \mc\saturate($x) - \mc\WEIGHT_MODULUS);
    }

    public function derivative(int $x): int
    {
        $y = $this->activate($x);
        return \mc\rounded_div(2 * $y * (MAX_WEIGHT - $y), MAX_WEIGHT * self::SCALE);
    }

    public function getName(): string
    {
        return 'tanh';
    }
}
