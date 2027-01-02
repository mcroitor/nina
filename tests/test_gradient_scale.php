<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\activation\Softmax;
use mc\nina\loss\LossFunction;
use mc\nina\vector\SparseVector;

function checkScale(bool $ok, string $message): void
{
    if (!$ok) {
        throw new RuntimeException($message);
    }
}

final class LossDecorator implements LossFunction
{
    public function __construct(private LossFunction $inner) {}
    public function getName(): string { return 'decorator'; }
    public function getInfo(): array { return $this->inner->getInfo(); }
    public function calculate(array $predicted, array $target): int
    {
        return $this->inner->calculate($predicted, $target);
    }
    public function derivative(array $predicted, array $target): array
    {
        return $this->inner->derivative($predicted, $target);
    }
}

foreach ([new CrossEntropy(), new LossDecorator(new CrossEntropy())] as $loss) {
    $net = new Network('sigmoid', [new Layer('out', [new Cell('c', [110], new Sigmoid())])]);
    $trainer = new BackpropagationTrainer($net, $loss, 0.01);
    $g = $trainer->computeParameterGradients([1], [255]);
    checkScale($g === ['weights' => [[[-193]]], 'biases' => [[-193]]], 'CE derivative scale');
    $trainer->trainSingle([1], [255]);
    checkScale($net->GetLayer(0)->GetCell(0)->getBias() === 2, 'Incorrect CE bias update');

    // Saturation makes the fused result distinguishable from the probability derivative.
    $net = new Network('softmax', [new Layer('out', [
        new Cell('a', [255], new Softmax()), new Cell('b', [0], new Softmax()),
    ])]);
    $trainer = new BackpropagationTrainer($net, $loss, 0.01);
    checkScale($trainer->computeParameterGradients([1], [0, 255])['biases'] === [[255, -255]],
        'Decorator lost fused Softmax gradient');
}

$target = array_fill(0, 1000, 0);
foreach ([false, true] as $sparse) {
    $cells = [];
    for ($i = 0; $i < 1000; ++$i) {
        $cells[] = new Cell("c$i", [50], bias: 50);
    }
    $net = new Network('wide', [new Layer('out', $cells)]);
    $loss = new MeanSquaredError();
    $trainer = new BackpropagationTrainer($net, $sparse ? new LossDecorator($loss) : $loss, 1);
    $trainer->setClipValue(1);
    $trainer->setClipNorm(1);
    $x = new SparseVector(1, [1]);
    $g = $sparse ? $trainer->computeSparseParameterGradients($x, $target)
        : $trainer->computeParameterGradients([1], $target);
    checkScale($trainer->getGradientScale() === 500 && $g['biases'][0] === array_fill(0, 1000, 100),
        'Expected 100/500 for each bias');
    // 0.2 per parameter and update: 0.4 still rounds to zero, 0.6 advances one unit.
    $curve = $sparse
        ? $trainer->trainSparseBatch([[$x, $target], [$x, $target]], 4, null, 2)
        : $trainer->trainBatch([[[1], $target]], 4);
    checkScale($curve === [10000, 10000, 10000, 9604], 'MSE scale, residual or batch averaging');
    checkScale($net->Calculate([1]) === array_fill(0, 1000, 98), 'Wide output did not improve');
}

foreach ([new SGD(momentum: 0.5), new Adam(), new RMSprop()] as $prototype) {
    foreach ([0.0, 0.01] as $decay) {
        $prototype->setWeightDecay($decay);
        $optimizer = clone $prototype;
        $a = new Cell('a', [40], bias: 40);
        $b = new Cell('b', [40], bias: 40);
        foreach ([3, -2, 0, 5, 1, -1] as $g) {
            $optimizer->updateWithBias($a, [$g], -$g, 0.5);
            $optimizer->updateWithBias($b, [500 * $g], -500 * $g, 0.5, 500);
            checkScale($a->GetDna() === $b->GetDna() && $a->getBias() === $b->getBias(),
                'Scaled optimizer mismatch: ' . $optimizer->getName());
        }
    }
}
echo "Loss decorators, wide MSE and optimizer scales passed\n";
