<?php

namespace mc\nina\activation;

use const mc\MAX_WEIGHT;
use function mc\byte;
use function mc\rounded_div;

class Softmax implements ActivationFunction
{
    use ByteActivation;

    public function activate(int $x): int
    {
        return MAX_WEIGHT;
    }

    /** Allocate leftover units by largest remainder, breaking ties by input order. */
    public function activateVector(array $vector): array
    {
        if (!$vector) {
            return [];
        }
        $logits = [];
        foreach ($vector as $value) {
            if ((!is_int($value) && !is_float($value)) || !is_finite($value)) {
                throw new \InvalidArgumentException('Softmax requires finite logits');
            }
            $logits[] = byte($value);
        }
        $max = max($logits);
        $sum = 0;
        foreach ($logits as $i => $value) {
            $logits[$i] = self::decay($max - $value);
            $sum += $logits[$i];
        }
        $result = $remainders = [];
        $left = MAX_WEIGHT;
        foreach ($logits as $i => $weight) {
            $scaled = MAX_WEIGHT * $weight;
            $result[$i] = intdiv($scaled, $sum);
            $left -= $result[$i];
            $remainders[$i] = $scaled % $sum;
        }
        arsort($remainders, SORT_NUMERIC);
        foreach ($remainders as $i => $_) {
            if ($left-- === 0) {
                break;
            }
            ++$result[$i];
        }
        return $result;
    }

    public function derivative(int $x): int
    {
        return 0;
    }

    public static function coefficient(int $p, int $q, bool $diagonal): int
    {
        return byte(rounded_div($p * (($diagonal ? MAX_WEIGHT : 0) - $q), MAX_WEIGHT * self::SCALE));
    }

    public function derivativeVector(array $vector): array
    {
        $probabilities = $this->activateVector($vector);
        $jacobian = [];
        foreach ($probabilities as $i => $p) {
            foreach ($probabilities as $j => $q) {
                $jacobian[$i][$j] = self::coefficient($p, $q, $i === $j);
            }
        }
        return $jacobian;
    }

    public function getName(): string
    {
        return 'softmax';
    }
}
