<?php

namespace mc\nina\loss;

use mc\nina\exception\ValidationException;

trait ByteLoss
{
    private static function validateInputs(array $predicted, array $target): void
    {
        if (!$predicted || !array_is_list($predicted) || !array_is_list($target)) {
            throw ValidationException::invalidValue('loss inputs', 'invalid shape', 'non-empty lists');
        }
        if (count($predicted) !== count($target)) {
            throw ValidationException::invalidArraySize('target', count($target), count($predicted));
        }
        foreach (['predicted' => $predicted, 'target' => $target] as $field => $values) {
            foreach ($values as $i => $value) {
                if (!\mc\is_byte($value)) {
                    throw ValidationException::invalidValue("{$field}[$i]", get_debug_type($value), 'byte');
                }
            }
        }
    }

    public static function create(): static
    {
        return new static();
    }
}
