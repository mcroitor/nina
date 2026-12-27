<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\Cell;
use mc\nina\optimizer\{Adam, RMSprop, SGD};

$steps = [[0.5, -0.25, 0.0], [-0.1, 0.0, 0.1], [0.0, 0.2, -0.1]];
foreach ([new SGD(), new SGD(0.5, true), new RMSprop(momentum: 0.5), new Adam()] as $prototype) {
    foreach ([[0.0, 0.0], [0.1, 0.0], [0.0, 0.2], [0.1, 0.2]] as [$l1, $l2]) {
        $optimizer = clone $prototype;
        $optimizer->setL1($l1);
        $optimizer->setWeightDecay($l2);
        $reference = clone $optimizer;
        $free = new Cell('free', [-0.25, 0.5, 0.0]);
        $held = new Cell('held', [-0.25, 0.5, 0.0]);
        foreach ($steps as $step => $gradients) {
            $snapshot = $held->GetDna();
            $before = serialize($snapshot);
            $reference->update($held, $gradients, 0.01);
            $optimizer->update($free, $gradients, 0.01);
            if (serialize($snapshot) !== $before || $held->GetDna() === $snapshot
                || $free->GetDna() !== $held->GetDna()) {
                throw new RuntimeException("{$optimizer->getName()} step=$step L1=$l1 L2=$l2: snapshot or weights changed");
            }
        }
    }
}
echo "COW: identical updates with and without snapshots for all regularization modes\n";
