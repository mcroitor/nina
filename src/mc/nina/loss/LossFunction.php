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
     * @return list<int> Signed partial derivatives in the units declared by getInfo().
     * @throws \mc\nina\exception\ValidationException For invalid vectors in built-in losses.
     */
    public function derivative(array $predicted, array $target): array;

    public function getName(): string;

    /**
     * Decorators must forward the gradient metadata together with derivative().
     * derivative_scale (positive int or callable(int $width): int, default 1)
     * is the denominator of the returned integers. By default it is retained
     * until the optimizer step. An explicit positive integer gradient_gain
     * requests conversion to those units after the output activation.
     * softmax_gradient optionally supplies already converted logit gradients.
     * @return array<string, mixed>
     */
    public function getInfo(): array;
}
