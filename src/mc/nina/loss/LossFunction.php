<?php

namespace mc\nina\loss;

require_once __DIR__ . '/../../lib.php';
require_once __DIR__ . '/ByteLoss.php';

/**
 * Byte loss and signed gradients for matching output and target vectors.
 *
 * @author Mihail Croitor
 */
interface LossFunction
{
    /**
     * @param list<int> $predicted Predicted bytes
     * @param list<int> $target Target bytes
     * @return int Loss in [0, MAX_WEIGHT]
     * @throws \mc\nina\exception\ValidationException For invalid vectors in built-in losses.
     */
    public function calculate(array $predicted, array $target): int;

    /**
     * @param list<int> $predicted Predicted bytes
     * @param list<int> $target Target bytes
     * @return list<int> Signed partial derivatives with respect to predictions.
     * @throws \mc\nina\exception\ValidationException For invalid vectors in built-in losses.
     */
    public function derivative(array $predicted, array $target): array;

    public function getName(): string;

    /** @return array<string, mixed> Loss metadata such as range and formula. */
    public function getInfo(): array;
}
