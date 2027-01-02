<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{BackpropagationTrainer, Cell, Layer, Network};
use mc\nina\exception\{SerializationException, ValidationException};
use mc\nina\initializer\{HeInitializer, XavierInitializer};
use mc\nina\loss\MeanSquaredError;
use mc\nina\optimizer\SGD;
use mc\nina\serialization\BinaryModelSerializer;
use mc\nina\vector\SparseVector;

function checkSigned(bool $ok, string $message): void
{
    if (!$ok) throw new RuntimeException($message);
}

foreach ([-129, 128, 0.5, '1', null] as $invalid) {
    try {
        Cell::fromSignedWeights('x', [$invalid]);
        throw new RuntimeException('Invalid signed coefficient accepted');
    } catch (ValidationException) {}
}
$w = -8;
$aliased = Cell::fromSignedWeights('ref', [&$w, &$w]);
checkSigned($w === -8 && $aliased->GetDna() === [120, 120] && $aliased->CalculateRaw([1, 1]) === -16,
    'Input references must not be encoded in place');
try {
    Cell::fromSignedWeights('invalid', [&$w, 128]);
    throw new RuntimeException('Invalid referenced weights accepted');
} catch (ValidationException) {
    checkSigned($w === -8, 'Failed encoding changed input');
}
foreach (range(-128, 127) as $w) {
    $cell = Cell::fromSignedWeights('x', [$w]);
    checkSigned($cell->GetDna() === [$w + 128] && $cell->CalculateRaw([255]) === $w * 255, 'decoding');
    checkSigned($cell->Calculate([255]) === ($w > 0 ? 255 : 0), 'activation saturation');
}
$cell = Cell::fromSignedWeights('x', [-2, 0, 2]);
(new SGD(weightDecay: 1, l1: 1))->update($cell, [0, 0, 0], 0.5);
checkSigned($cell->GetDna() === [128, 128, 128], 'L1 and L2 pull towards effective zero');
$cell->applyDeltas([-999, 0, 999]);
checkSigned($cell->GetDna() === [0, 128, 255], 'stored bounds');

$a = new Cell('a', [2], bias: 1);
$b = Cell::fromSignedWeights('b', [-4], bias: 30, shift: 1);
$net = new Network('mixed', [new Layer('first', [$a]), new Layer('last', [$b])]);
$x = new SparseVector(1, [3]);
checkSigned($net->Calculate([3]) === [16] && $net->calculateSparse($x) === [16], 'mixed network');
checkSigned($b->Born(0)->CalculateRaw([7]) === 16, 'inherit encoding and shift');
$trainer = new BackpropagationTrainer($net, new MeanSquaredError(), 0.1);
$g = $trainer->computeParameterGradients([3], [15]);
checkSigned($g['biases'][0] === [-4] && $g['biases'][1] === [2]
    && $g['weights'][0] === [[-12]] && $g['weights'][1] === [[7]], 'hidden gradient sign');
$sparse = $trainer->computeSparseParameterGradients($x, [15]);
$sparse['weights'][0][0] = $sparse['weights'][0][0]->toDense();
checkSigned($sparse === $g, 'sparse gradients');
checkSigned(Network::Load($net->Json())->toArray() === $net->toArray(), 'JSON mixed round trip');

$file = tempnam(sys_get_temp_dir(), 'signed');
try {
    $serializer = new BinaryModelSerializer();
    $serializer->save($net, $file, true);
    $bytes = file_get_contents($file);
    checkSigned(substr($bytes, 0, 6) === "NINA\2\2", 'binary version');
    checkSigned($serializer->load($file)->toArray() === $net->toArray(), 'binary mixed round trip');
    $body = substr($bytes, 0, -4);
    $body[5] = "\1";
    file_put_contents($file, $body . hash('crc32b', $body, true));
    try {
        $serializer->load($file);
        throw new RuntimeException('Signed flag accepted under 2.1');
    } catch (SerializationException) {}
    $custom = new class('custom', [new Cell('a', [1])]) extends Layer {
        public bool $visited = false;
        public function cellsInOrder(): iterable
        {
            $this->visited = true;
            yield from parent::cellsInOrder();
        }
    };
    $unsupported = new Network('invalid', [$custom]);
    $custom->visited = false;
    $original = file_get_contents($file);
    try {
        $serializer->save($unsupported, $file, true);
        throw new RuntimeException('Custom layer serialized');
    } catch (SerializationException $e) {
        checkSigned(str_contains($e->getMessage(), 'unsupported layer') && !$custom->visited
            && file_get_contents($file) === $original, 'Unsupported layer visited or original file overwritten');
    }
} finally {
    unlink($file);
}

mt_srand(97);
foreach ([new HeInitializer(), new XavierInitializer(false)] as $init) {
    $cell = Cell::fromSignedWeights('fan', array_fill(0, 256, 0));
    (new Network('fan', [new Layer('l', [$cell])]))->initializeWeights($init);
    checkSigned(min($cell->GetDna()) < 128 && max($cell->GetDna()) > 128, 'centered initialization');
}
$customInit = new class extends XavierInitializer {
    public int $calls = 0;
    public function initialize(int $size, int $fanIn = 0, int $fanOut = 0): array
    {
        ++$this->calls;
        return array_fill(0, $size, 128);
    }
};
$unsigned = new Cell('unsigned', [1, 1]);
$signed = Cell::fromSignedWeights('signed', [-1, 1]);
(new Network('init', [new Layer('l', [$unsigned, $signed])]))->initializeWeights($customInit);
checkSigned($customInit->calls === 2 && $unsigned->GetDna() === [128, 128] && $signed->GetDna() === [128, 128],
    'Overridden initialize() must run for both encodings');
$throwingInit = new class extends HeInitializer {
    public bool $fail = true;
    public function initialize(int $size, int $fanIn = 0, int $fanOut = 0): array
    {
        if ($this->fail) {
            throw new LogicException('initializer failure');
        }
        return parent::initialize($size, $fanIn, $fanOut);
    }
};
try {
    $throwingInit->initializeSigned(16, 256, 1);
    throw new RuntimeException('Signed dispatch bypassed the overridden method');
} catch (LogicException) {}
$throwingInit->fail = false;
checkSigned(max($throwingInit->initialize(16, 256, 1)) < 128, 'Exception leaked signed mode');
$fit = Cell::fromSignedWeights('fit', [0], bias: 80);
$net = new Network('fit', [new Layer('l', [$fit])]);
$trainer = new BackpropagationTrainer($net, new MeanSquaredError(), 0.01);
$sparseNet = Network::Load($net->Json());
$sparseTrainer = new BackpropagationTrainer($sparseNet, new MeanSquaredError(), 0.01);
$data = array_map(fn($i) => [[$i], [100 - 8 * $i]], range(0, 8, 2));
$trainer->trainBatch($data, 1000, null, 5);
$sparseTrainer->trainSparseBatch(array_map(fn($pair) => [SparseVector::fromDense($pair[0]), $pair[1]], $data),
    1000, null, 5);
checkSigned($sparseNet->Json() === $net->Json(), 'signed dense and sparse training');
checkSigned($fit->GetDna() === [120] && $fit->getBias() === 100, 'decreasing line learned');
echo "Signed weights OK\n";
