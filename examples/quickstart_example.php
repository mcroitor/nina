<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';
use mc\nina\activation\Sigmoid;
use mc\nina\serialization\BinaryModelSerializer;

// XOR is symmetric. Fit one shared weight using the wrapped sum of two inputs.
$data = [[[0, 0], 0], [[0, 1], 255], [[1, 0], 255], [[1, 1], 0]];
$cell = Cell::Create('xor', 2, 0, new Sigmoid());
$net = new Network('xor', [new Layer('out', [$cell])]);
$bestError = PHP_INT_MAX;
for ($w = 0; $w <= \mc\MAX_WEIGHT; ++$w) {
    $cell->setDna([$w, $w]);
    $error = 0;
    foreach ($data as [$input, $target]) {
        $error += ($net->Calculate($input)[0] - $target) ** 2;
    }
    if ($error < $bestError) {
        $bestError = $error;
        $best = $w;
    }
}
$cell->setDna([$best, $best]);
foreach ($data as [$input, $target]) {
    $score = $net->Calculate($input)[0];
    printf("%d XOR %d = %d (%d/255)\n", $input[0], $input[1], (int) ($score >= 128), $score);
    if (($score >= 128) !== ($target === 255)) {
        throw new RuntimeException('XOR failed');
    }
}
(new BinaryModelSerializer())->save($net, __DIR__ . '/demo_model.nina', true);
