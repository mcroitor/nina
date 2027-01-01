<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{BackpropagationTrainer, Cell, Layer, Network};
use mc\nina\activation\{ReLU, Softmax};
use mc\nina\exception\{SerializationException, ValidationException, NetworkException};
use mc\nina\loss\{CrossEntropy, MeanSquaredError};
use mc\nina\optimizer\{Adam, RMSprop, SGD};
use mc\nina\serialization\BinaryModelSerializer;
use mc\nina\vector\SparseVector;

function checkByte(bool $ok, string $message): void
{
    if (!$ok) {
        throw new RuntimeException($message);
    }
}

$all = range(0, 255);
foreach ([PHP_INT_MIN => 0, -1 => 0, 256 => 255, PHP_INT_MAX => 255] as $value => $expected) {
    checkByte(\mc\saturate($value) === $expected, 'integer saturation');
    checkByte(Cell::Create('uniform', 2, $value)->GetDna() === [$expected, $expected], 'uniform saturation');
}
foreach ([fn() => Cell::Create('uniform', 1, 0.5), fn() => \mc\saturate(0.5)] as $call) {
    try {
        $call();
        throw new RuntimeException('Fractional value accepted in strict mode');
    } catch (TypeError) {
    }
}
foreach ([0.5, 1.0, '1', PHP_FLOAT_MAX] as $badWeight) {
    try {
        new Cell('bad', [$badWeight]);
        throw new RuntimeException('Accepted non-integer DNA');
    } catch (ValidationException) {
    }
}
foreach ([new HeInitializer(), new HeInitializer(false), new XavierInitializer(), new XavierInitializer(false),
    new RandomUniformInitializer(1, 254)] as $initializer) {
    mt_srand(97);
    $weights = $initializer->initialize(256, 16, 32);
    mt_srand(97);
    checkByte($weights === $initializer->initialize(256, 16, 32), 'seed reproducibility');
    checkByte(count($weights) === 256 && min($weights) < max($weights), 'initializer diversity');
    foreach ($weights as $w) {
        checkByte(is_int($w) && $w >= 0 && $w <= 255, 'initializer byte');
    }
}
checkByte(\mc\string2array(\mc\array2string($all)) === $all, 'binary string');
$cell = new Cell('c', [-1, 256, 513], null, -2);
checkByte($cell->GetDna() === [0, 255, 255] && $cell->getBias() === 0, 'parameter saturation');
$cell->setDna([255, 0, 1]);
$cell->setBias(254);
checkByte($cell->ForwardPass([255, 1, 2]) === 1 && $cell->getLastWeightedSum() === 1, 'wrapped sum');
checkByte($cell->Born(0)->GetDna() === $cell->GetDna(), 'mutation disabled');
$cell->applyDeltas([1, -1, -2]);
checkByte($cell->GetDna() === [255, 0, 0], 'delta saturation');
try {
    $cell->getLastActivation();
    throw new RuntimeException('Stale cache');
} catch (NetworkException) {
}
try {
    $cell->setDna([0, INF, 1]);
    throw new RuntimeException('Non-finite weight accepted');
} catch (ValidationException) {
}
$cell->setDna([255, 0, 1]);
$cell->updateWeights([255, 1, 0], 1);
checkByte($cell->GetDna() === [255, 0, 1], 'weight update');
foreach ($all as $w) {
    $probe = Cell::Create('step', 2, $w);
    $probe->applyDeltas([1, -1]);
    checkByte($probe->GetDna() === [min(255, $w + 1), max(0, $w - 1)], "unit steps at $w");
}
$probe->applyDeltas([PHP_INT_MIN, PHP_INT_MAX]);
checkByte($probe->GetDna() === [0, 255], 'large signed steps');
foreach ([0 => 1, 255 => 255] as $edge => $gradient) {
    foreach ([new SGD(), new Adam(), new RMSprop(), null] as $opt) {
        $probe = new Cell('edge', [$edge], null, $edge);
        if ($opt === null) {
            $probe->applySparseSgd([0 => $gradient], $gradient, 1);
        } else {
            $opt->updateWithBias($probe, [$gradient], $gradient, 1);
        }
        checkByte($probe->GetValue(0) === $edge && $probe->getBias() === $edge, "optimizer boundary $edge");
    }
}
checkByte(Cell::Create('c', 1)->getBias() === 0, 'default bias');
checkByte(Cell::Create('c', 1, bias: 256)->getBias() === 255, 'factory bias saturation');

$net = new Network('n', [new Layer('l', [new Cell('x', [2, 3], new ReLU(), 1)])]);
$copy = Network::Load($net->Json());
checkByte($net->toArray() === $copy->toArray(), 'JSON round trip');
$dense = new BackpropagationTrainer($net, new MeanSquaredError(), 0.25);
$sparse = new BackpropagationTrainer($copy, new MeanSquaredError(), 0.25);
$input = new SparseVector(2, [0 => 257, 1 => 256]);
checkByte($net->calculateSparse($input) === [3], 'sparse dot product');
$g = $dense->computeParameterGradients([1, 0], [5]);
$sg = $sparse->computeSparseParameterGradients($input, [5]);
checkByte($g === ['weights' => [[[252, 0]]], 'biases' => [[252]]], 'signed gradient');
checkByte($sg['weights'][0][0]->toDense() === [252, 0] && $sg['biases'] === [[252]], 'sparse gradient');
$losses = $dense->trainBatch([[[1, 0], [5]], [[1, 0], [5]]], 1, null, 2);
$sparseLosses = $sparse->trainSparseBatch([[$input, [5]], [$input, [5]]], 1, null, 2);
checkByte($losses === [4] && $losses === $sparseLosses, 'integer batch losses');
checkByte($net->Calculate([1, 0]) === [5] && $net->Json() === $copy->Json(), 'signed batch average');
checkByte($dense->trainSingle([1, 0], [5]) === 0 && $sparse->trainSparseSingle($input, [5]) === 0, 'single step');

$multi = new Network('m', [
    new Layer('a', [new Cell('a', [3])]),
    new Layer('b', [new Cell('b', [5])]),
]);
$trainer = new BackpropagationTrainer($multi, new MeanSquaredError(), 1);
$g = $trainer->computeGradients([2], [31]);
checkByte($g[0] === [[236]] && $g[1] === [[244]], 'hidden layer gradient');
$trainer->setClipValue(4);
$g = $trainer->computeGradients([2], [31]);
checkByte($g[0] === [[252]] && $g[1] === [[252]], 'signed clipping');

foreach ([new Adam(), new SGD(), new RMSprop()] as $optimizer) {
    $model = Network::Create('s', 1, 2, new Softmax());
    $trainer = new BackpropagationTrainer($model, new CrossEntropy(), 1, $optimizer);
    checkByte($trainer->forwardPass([1, 0]) === [128, 127], 'group probabilities');
    checkByte($trainer->trainSingle([1, 0], [255, 0]) === 11, 'fused loss');
    $trained = $model->GetLayer(0)->GetCell(0);
    checkByte($trained->GetValue(0) > 0 && $trained->getBias() === $trained->GetValue(0), 'optimizer step');
}

$dir = sys_get_temp_dir() . '/nina bytes ' . bin2hex(random_bytes(8));
mkdir($dir);
$path = $dir . '/model.nina';
try {
    $serializer = new BinaryModelSerializer();
    $binaryNet = new Network('n', [new Layer('l', [new Cell('c', $all, null, 255)])]);
    $serializer->save($binaryNet, $path);
    $bytes = file_get_contents($path);
    checkByte(str_starts_with($bytes, "NINA\x02\0\0\0"), 'binary version');
    checkByte(substr($bytes, -261, 257) === pack('C*', ...$all) . "\xff", 'one byte per parameter');
    checkByte($serializer->load($path)->toArray() === $binaryNet->toArray(), 'binary round trip');
    foreach ([0, 1] as $minor) {
        $body = "NINA\x01" . chr($minor) . "\0\0" . pack('V', 1)
            . pack('V', 1) . 'n' . pack('V', 1) . 'l' . pack('V', 1)
            . pack('V', 1) . 'c' . pack('CCV', 1, 2 * $minor, 2)
            . pack('e*', -1.0, 256.0) . ($minor ? pack('e', 3.0) : '');
        file_put_contents($path, $body . hash('crc32b', $body, true));
        try {
            $serializer->load($path);
            throw new RuntimeException("Accepted NINA 1.$minor");
        } catch (SerializationException) {
        }
    }
} finally {
    if (file_exists($path)) {
        unlink($path);
    }
    rmdir($dir);
}
echo "PASS: byte parameters, inference, training, optimizers and model persistence\n";
