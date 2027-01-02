<?php

namespace mc\nina\loss;

use mc\nina\exception\ValidationException;
use const mc\MAX_WEIGHT;
use function mc\byte;
use function mc\rounded_div;

class CrossEntropy implements LossFunction
{
    use ByteLoss;

    /** One unit of negative log likelihood is represented by 16 steps. */
    public function calculate(array $predicted, array $target): int
    {
        self::validateInputs($predicted, $target);
        $mass = (int) array_sum($target);
        $loss = 0;
        foreach ($predicted as $i => $value) {
            $loss += (int) $target[$i] * self::cost((int) $value);
        }
        return byte(rounded_div($loss, max(1, $mass)));
    }

    private static function cost(int $probability): int
    {
        static $costs = [];
        return $costs[$probability] ??= (int) round(\mc\LOGIT_SCALE * log(MAX_WEIGHT / max(1, $probability)));
    }

    /** Q16 probability derivatives. The trainer applies the activation before rescaling. */
    public function derivative(array $predicted, array $target): array
    {
        self::validateInputs($predicted, $target);
        $gradients = [];
        $mass = max(1, (int) array_sum($target));
        foreach ($predicted as $i => $p) {
            $gradients[] = rounded_div(-\mc\FIXED_ONE * \mc\LOGIT_SCALE * (int) $target[$i],
                $mass * max(1, (int) $p));
        }
        return $gradients;
    }

    public function categoricalCrossEntropy(array $predicted, int $true_class_index): int
    {
        if (!isset($predicted[$true_class_index])) {
            throw ValidationException::outOfRange('true_class_index', $true_class_index, 0, count($predicted) - 1);
        }
        $target = array_fill(0, count($predicted), 0);
        $target[$true_class_index] = MAX_WEIGHT;
        return $this->calculate($predicted, $target);
    }

    /** Use the same rounded probabilities as inference. Scale the fused gradient by 255. */
    public function fromLogits(array $logits, array $predicted, array $target): array
    {
        if (count($logits) !== count($predicted)) {
            throw ValidationException::invalidArraySize('logits', count($logits), count($predicted));
        }
        return [$this->calculate($predicted, $target), $this->logitGradient($predicted, $target)];
    }

    public function logitGradient(array $predicted, array $target): array
    {
        self::validateInputs($predicted, $target);
        $mass = (int) array_sum($target);
        $delta = [];
        foreach ($predicted as $i => $p) {
            $delta[] = $mass === 0 ? 0 : (int) $p - rounded_div(MAX_WEIGHT * (int) $target[$i], $mass);
        }
        return $delta;
    }

    public function getName(): string
    {
        return 'cross_entropy';
    }

    public function getInfo(): array
    {
        return [
            'name' => 'Cross-Entropy',
            'abbreviation' => 'CE',
            'range' => [0, MAX_WEIGHT],
            'derivative_scale' => \mc\FIXED_ONE,
            'gradient_gain' => MAX_WEIGHT,
            // Subclasses may override derivative() and must opt in to fusion themselves.
            'softmax_gradient' => static::class === self::class ? $this->logitGradient(...) : null,
            'formula' => 'weighted mean of round(-16 * ln(max(p, 1) / 255))',
            'derivative_formula' => 'round(-65536 * 16 * target / (max(1, sum(target)) * max(p, 1)))',
        ];
    }
}
