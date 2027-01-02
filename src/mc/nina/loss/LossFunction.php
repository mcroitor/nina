<?php

namespace mc\nina\loss;

require_once __DIR__ . '/../../lib.php';
require_once __DIR__ . '/ByteLoss.php';

/**
 * Integer loss and signed gradients for matching byte vectors.
 *
 * @author Mihail Croitor
 */
interface LossFunction
{
    /**
     * @param list<int> $predicted Predicted bytes
     * @param list<int> $target Target bytes
     * @return int Loss in the range specified by getInfo().
     * @throws \mc\nina\exception\ValidationException For invalid vectors in built-in losses.
     */
    public function calculate(array $predicted, array $target): int;

    /**
     * @param list<int> $predicted Predicted bytes
     * @param list<int> $target Target bytes
     * @return list<int> Signed partial derivatives (Q16 for CrossEntropy).
     * @throws \mc\nina\exception\ValidationException For invalid vectors in built-in losses.
     */
    public function derivative(array $predicted, array $target): array;

    public function getName(): string;

    /** @return array<string, mixed> Loss metadata such as range and formula. */
    public function getInfo(): array;
}
