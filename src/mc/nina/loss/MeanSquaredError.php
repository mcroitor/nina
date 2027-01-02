<?php

namespace mc\nina\loss;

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
        return rounded_div($sum, count($predicted));
    }

    public function derivative(array $predicted, array $target): array
    {
        self::validateInputs($predicted, $target);
        // Reduce 2/n exactly. Keep the denominator until the parameter update.
        $factor = count($predicted) % 2 === 0 ? 1 : 2;
        $gradients = [];
        foreach ($predicted as $i => $value) {
            $gradients[] = $factor * ((int) $value - (int) $target[$i]);
        }
        return $gradients;
    }

    public static function derivativeScale(int $width): int
    {
        return $width % 2 === 0 ? intdiv($width, 2) : $width;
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
            'range' => [0, \mc\MAX_WEIGHT ** 2],
            'formula' => 'round(sum((prediction - target)^2) / n)',
            'derivative_scale' => self::derivativeScale(...),
            'derivative_formula' => '2 * (prediction - target) / n (reduced fraction)',
        ];
    }
}
