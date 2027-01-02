<?php
declare(strict_types=1);

require_once __DIR__ . '/examples/xor.php';

[$trainer, $pairs] = xorExperiment();
echo "XOR: ReLU → Softmax, SGD, batch=4\n";
$losses = $trainer->trainBatch($pairs, 100, null, 4);
printf("CrossEntropy: %d → %d\n", $losses[0], end($losses));
foreach ($pairs as [$input, $target]) {
    $scores = $trainer->getNetwork()->Calculate($input);
    printf("%d XOR %d: [%d, %d]\n", ...[...$input, ...$scores]);
    if (($scores[1] >= 128) !== ($target[1] === 255)) {
        throw new RuntimeException('Incorrect prediction');
    }
}
