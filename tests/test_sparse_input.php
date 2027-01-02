<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\{BackpropagationTrainer, Cell, Layer, Network};
use mc\nina\activation\{ReLU, Softmax, Tanh};
use mc\nina\exception\NinaException;
use mc\nina\loss\MeanSquaredError;
use mc\nina\serialization\BinaryModelSerializer;
use mc\nina\vector\SparseVector;

function checkSparse(bool $ok, string $why): void
{
    if (!$ok) {
        throw new RuntimeException($why);
    }
}

function rejectSparse(callable $call): void
{
    try {
        $call();
    } catch (InvalidArgumentException | NinaException) {
        return;
    }
    throw new RuntimeException('Invalid input accepted');
}

$v = new SparseVector(5, [4 => 255, 0 => 2, 2 => -0.0]);
checkSparse($v->entries() === [0 => 2, 4 => 255] && $v->nnz() === 2, 'SI-A entries');
$cell = new Cell('relu', [3, 1, 0, 2, 4], null, 3);
$net = new Network('test', [new Layer('first', [$cell])]);
checkSparse($net->calculateSparse($v) === [255], 'SI-A ReLU');
checkSparse($net->calculateSparse(new SparseVector(5, [])) === [3], 'SI-A bias');

rejectSparse(fn() => new SparseVector(0, []));
foreach ([[-1 => 0], [5 => 1], ['01' => 2], [-1], [256], [0.5], [NAN], [INF], [-INF], [true], ['1'], [null], [[]]] as $bad) {
    rejectSparse(fn() => new SparseVector(5, $bad));
}
foreach ([[], [1 => 2], [1 => 2, 0 => 1]] as $bad) {
    rejectSparse(fn() => SparseVector::fromDense($bad));
}
$a = 1;
$source = [&$a];
$copy = SparseVector::fromDense($source);
$source[0] = 9;
$entries = $copy->entries();
$entries[0] = 3;
checkSparse($copy->toDense() === [1], 'SI-B detached values');
rejectSparse(fn() => $net->calculateSparse($copy));
rejectSparse(fn() => $cell->setDna([1 => 1, 2, 3, 4, 5]));
checkSparse($cell->GetDna() === [3, 1, 0, 2, 4], 'Rejected DNA must preserve the previous row');
$cell->setDna([1, 2, 3, 4, 5]);
checkSparse($net->calculateSparse($v) === [255], 'updated weights');
checkSparse($net->calculateSparse(new SparseVector(5, [0 => 2])) === [5], 'updated unsaturated weights');
$custom = new class('custom', [1]) extends Cell {};
$layer = new class('custom', [$custom]) extends Layer {};
foreach ([$layer, new Layer('custom', [$custom]), new Layer('bad', [new Cell('x', [1]), $cell])] as $bad) {
    rejectSparse(fn() => (new Network('bad', [$bad]))->calculateSparse($copy));
}
$failing = new class extends ReLU {
    public function activate(int $x): int { throw new RuntimeException('activation failure'); }
};
rejectSparse(fn() => new Cell('nan', [NAN]));
$bad = new Cell('failure', [1], $failing);
rejectSparse(fn() => (new Network('bad', [new Layer('x', [$bad])]))->calculateSparse(new SparseVector(1, [2])));

mt_srand(97);
$dir = sys_get_temp_dir() . '/nina sparse ' . bin2hex(random_bytes(8));
mkdir($dir);
$path = "$dir/test.nina";
try {
    foreach ([0, 3] as $bias) {
        $first = new Layer('first', [
            new Cell('a', [1, 2, 3, 4, 5], new Softmax(), $bias),
            new Cell('b', [-1, 2, 0, 4, 2], new Tanh(), $bias),
            new Cell('c', [2, 3, -1, 4, 1], new Softmax(), $bias),
        ]);
        $last = new Layer('last', [
            new Cell('d', [1, 2, 3], new Softmax(), $bias),
            new Cell('e', [2, 0, 1], new Softmax(), $bias),
        ]);
        $net = new Network('mixed', [$first, $last]);
        $binary = new BinaryModelSerializer();
        $binary->save($net, $path);
        checkSparse(file_get_contents($path, false, null, 0, 6) === "NINA\x02\x01", 'SI-D version');
        $models = [new Network('one', [$first]), $net, Network::Load($net->Json()), $binary->load($path)];
        unlink($path);
        foreach ([0, 1, 2, 3, 4, 5] as $k) {
            $data = [];
            foreach (array_slice([4, 1, 3, 0, 2], 0, $k) as $i) {
                $data[$i] = mt_rand(1, 255);
            }
            $x = new SparseVector(5, $data);
            foreach ($models as $model) {
                checkSparse($model->Calculate($x->toDense()) === $model->calculateSparse($x), "SI-C/D K=$k");
            }
        }
        $control = Network::Load($net->Json());
        $before = $net->Json();
        foreach ([$control, $net] as $model) {
            $trainer = new BackpropagationTrainer($model, new \mc\nina\loss\CrossEntropy(), 1);
            $prediction = $trainer->forwardPass($v->toDense());
            if ($model === $net) {
                $model->calculateSparse($x);
            }
            $trainer->backwardPass($prediction, $prediction[0] > $prediction[1] ? [0, 255] : [255, 0]);
        }
        checkSparse($net->Json() !== $before && $net->Json() === $control->Json(), 'SI-D cache');
        checkSparse($net->Calculate($v->toDense()) === $net->calculateSparse($v), 'SI-D after training');
    }
} finally {
    if (file_exists($path)) {
        unlink($path);
    }
    rmdir($dir);
}

// SI-E: count executions at the product site in a temporary instrumented class.
// No counter or test hook is present in the production loop.
$code = file_get_contents(__DIR__ . '/../src/mc/nina/cell.php');
$code = preg_replace('/\bclass Cell\b/', 'class ProductProbe', $code);
$op = '$result += $value * ($this->dna[$i] - $zero);';
$code = str_replace($op, '++$GLOBALS["products"]; ' . $op, $code, $sites);
checkSparse($sites === 1, 'SI-E update instrumentation for the product loop');
$probe = tempnam(sys_get_temp_dir(), 'nina');
try {
    file_put_contents($probe, $code);
    require $probe;
} finally {
    unlink($probe);
}
$cells = [];
for ($i = 0; $i < 3; ++$i) {
    $cells[] = new mc\nina\ProductProbe("p$i", array_fill(0, 16, 1));
}
foreach ([0, 1, 5, 16] as $k) {
    $products = 0;
    mc\nina\ProductProbe::evaluateSparseCells($cells, new SparseVector(16, array_fill(0, $k, 1)), 'probe');
    checkSparse($products === 3 * $k, "SI-E products K=$k");
}
$wide = new Network('wide', [new Layer('first', [new Cell('x', array_fill(0, 131072, 1))])]);
$x = new SparseVector(131072, [131071 => 2]);
memory_reset_peak_usage();
$base = memory_get_usage();
checkSparse($wide->calculateSparse($x) === [2], 'SI-E wide input');
checkSparse(memory_get_peak_usage() - $base < 131072, 'SI-E unexpected dense allocation');
echo "SI-A through SI-E passed\n";
