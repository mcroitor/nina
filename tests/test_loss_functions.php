<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\exception\ValidationException;
use mc\nina\loss\{CrossEntropy, MeanSquaredError};

$mse = new MeanSquaredError();
$ce = new CrossEntropy();
if ($mse->calculate([0, 5], [4, 3]) !== 10 || $mse->calculate([255], [0]) !== 65025
    || $mse->calculate([16], [0]) !== 256 || $mse->calculate([16, 0], [0, 0]) !== 128
    || $mse->derivative([0, 5], [4, 3]) !== [-4, 2]
    || $mse->derivative([2, 3, 4], [3, 3, 3]) !== [-2, 0, 2]
    || $mse->getInfo()['derivative_scale'](3) !== 3) {
    throw new RuntimeException('MSE or scaled signed derivative');
}
if ($ce->calculate([255, 0], [255, 0]) !== 0 || $ce->calculate([0, 255], [1, 0]) !== 89
    || $ce->categoricalCrossEntropy([128, 127], 0) !== 11
    || $ce->derivative([2, 253], [255, 0]) !== [-8 * \mc\FIXED_ONE, 0]
    || $ce->fromLogits([0, 0], [128, 127], [1, 0]) !== [11, [-127, 127]]
    || $ce->fromLogits([0, 0], [128, 127], [255, 0]) !== [11, [-127, 127]]) {
    throw new RuntimeException('Byte cross-entropy or fused derivative');
}
foreach ([$mse, $ce] as $loss) {
    if ($loss->getName() === '' || $loss->getInfo()['range'] !== [0, $loss === $mse ? 65025 : 255]) {
        throw new RuntimeException('Invalid loss metadata');
    }
    foreach ([[[], []], [[1], []], [[INF], [0]], [[0], [NAN]], [[256], [1]], [[0], [-1]]] as [$p, $t]) {
        foreach (['calculate', 'derivative'] as $method) {
            try {
                $loss->$method($p, $t);
                throw new RuntimeException("Invalid data accepted by $method");
            } catch (ValidationException) {
            }
        }
    }
}
try {
    $ce->categoricalCrossEntropy([255], 1);
    throw new RuntimeException('Invalid index accepted');
} catch (ValidationException) {
}
echo "PASS: byte losses, derivatives and validation\n";
