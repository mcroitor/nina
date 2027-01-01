<?php

namespace mc\nina\activation;

class ReLU implements ActivationFunction
{
    use ByteActivation;

    public function activate(int $x): int
    {
        return \mc\byte(max(0, $x));
    }

    public function derivative(int $x): int
    {
        return (int) ($this->activate($x) > 0);
    }

    public function getName(): string
    {
        return 'relu';
    }
}
