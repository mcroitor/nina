<?php
declare(strict_types=1);

require_once __DIR__ . '/xor.php';
use mc\nina\serialization\BinaryModelSerializer;

[$trainer, $pairs] = xorExperiment();
$trainer->trainBatch($pairs, 100, null, 4);
$net = $trainer->getNetwork();
foreach ($pairs as [$input, $target]) {
    $score = $net->Calculate($input)[1];
    printf("%d XOR %d = %d (%d/255)\n", $input[0], $input[1], (int) ($score >= 128), $score);
    if (($score >= 128) !== ($target[1] === 255)) {
        throw new RuntimeException('XOR failed');
    }
}
$directory = __DIR__ . '/models';
if (!is_dir($directory)) {
    mkdir($directory, 0755, true);
}
(new BinaryModelSerializer())->save($net, $directory . '/demo_model.nina', true);
