<?php

namespace mc\nina\loss;

use function mc\byte;
use function mc\rounded_div;

class MeanSquaredError implements LossFunction
{
    use ByteLoss;

    public function calculate(array $predicted, array $target): int
    {
        self::validateInputs($predicted, $target);
        $sum = 0;
        foreach ($predicted as $i => $value) {
            $error = (int) $value - (int) $target[$i];
            $sum += $error * $error;
        }
        return \mc\saturate(rounded_div($sum, count($predicted)));
    }

    public function derivative(array $predicted, array $target): array
    {
        self::validateInputs($predicted, $target);
        $n = count($predicted);
        $gradients = [];
        foreach ($predicted as $i => $value) {
            $gradients[] = byte(rounded_div(2 * ((int) $value - (int) $target[$i]), $n));
        }
        return $gradients;
    }

    public function getName(): string
    {
        return 'mse';
    }

    public function getInfo(): array
    {
        return [
            'name' => 'Mean Squared Error',
            'abbreviation' => 'MSE',
            'range' => [0, \mc\MAX_WEIGHT],
            'formula' => 'min(255, round(sum((prediction - target)^2) / n))',
            'derivative_formula' => 'round(2 * (prediction - target) / n) mod 256',
        ];
    }
}
