<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

use mc\nina\exception\TrainingException;
use mc\nina\schedule\ConstantSchedule;
use mc\nina\vector\SparseVector;

function progress(bool $ok, string $message): void
{
    if (!$ok) throw new RuntimeException($message);
}

// Run the actual Installation example in a clean PHP process.
$root = dirname(__DIR__);
preg_match('/^## Installation\R.*?^```php\R(.*?)^```/ms', file_get_contents("$root/readme.md"), $code);
$proc = proc_open([PHP_BINARY, '-n'], [['pipe', 'r'], ['pipe', 'w'], 2 => STDERR], $pipes, $root);
fwrite($pipes[0], $code[1]);
fclose($pipes[0]);
$result = stream_get_contents($pipes[1]);
fclose($pipes[1]);
progress(proc_close($proc) === 0 && preg_match('/^MSE: (\d+) -> (\d+)\s*$/', $result, $m)
    && (int) $m[2] < (int) $m[1], "Installation: $result");

$ce = new CrossEntropy();
foreach (range(1, 255) as $p) {
    progress($ce->derivative([$p], [255]) === [(int) round(-16 * 65536 / $p)], "CE at $p");
}
foreach ([false, true] as $sparse) {
    $n = new Network('ce', [new Layer('out', [new Cell('c', [100], new Sigmoid())])]);
    $t = new BackpropagationTrainer($n, $ce, 0.01);
    $before = $n->Calculate([1]);
    progress($before === [38] && $t->computeGradients([1], [255]) === [[[-217]]], 'Sigmoid chain rule');
    $sparse ? $t->trainSparseBatch([[new SparseVector(1, [1]), [255]]], 200)
        : $t->trainBatch([[[1], [255]]], 200);
    $after = $n->Calculate([1]);
    progress($after[0] > 200 && $ce->calculate($after, [255]) < $ce->calculate($before, [255]), 'CE stalled');
}

$mse = new MeanSquaredError();
foreach ([1, 3] as $depth) {
    $net = Network::Create('defaults', $depth, 4);
    $trainer = new BackpropagationTrainer($net, $mse, 0.05);
    $input = [1, 0, 0, 0];
    $target = [20, 40, 60, 80];
    progress($net->Calculate($input) === [0, 0, 0, 0], 'Default ReLU output changed');
    $initial = $trainer->trainSingle($input, $target);
    progress($mse->calculate($net->Calculate($input), $target) < $initial, 'Default ReLU stalled');
    progress($net->Calculate($input) !== $net->Calculate([0, 0, 0, 0]), 'Only bias learned');
}
$uniform = new RandomUniformInitializer();
foreach ([false, true] as $signed) {
    $cell = new Cell('c', [0, 0, 0, 0], signed: $signed);
    $net = new Network('uniform', [new Layer('out', [$cell])]);
    $net->initializeWeights($uniform);
    foreach ($cell->GetDna() as $byte) {
        progress(in_array($byte - $cell->zeroPoint(), [1, 2, 3], true), 'Unsafe default uniform bounds');
    }
}
foreach ([1, 2] as $batch) {
    $n = new Network('mse', [new Layer('out', [new Cell('c', [25], bias: 25)])]);
    $t = new BackpropagationTrainer($n, $mse, 0.05, null, new PlateauSchedule(patience: 1));
    $losses = $t->trainBatch(array_fill(0, $batch, [[1], [0]]), 20, 1100, $batch);
    progress($losses === [2500, 1600, 1024] && $n->Calculate([1])[0] < 32, 'Wide MSE or early stop');
    progress($t->getLearningRate() === 0.05 && $t->getLossHistory() === ($batch === 1 ? $losses : []),
        'Plateau or history lost high losses');
}
$t->setLearningRateSchedule(new class extends ConstantSchedule {
    public function getLearningRate(int $epoch, float $baseLearningRate, ?float $currentLoss = null): float
    {
        return 5;
    }
});
$before = $n->Json();
try {
    $t->trainBatch([[[1], [0]]], 1);
    throw new RuntimeException('Invalid scheduled rate accepted');
} catch (TrainingException) {
    progress($n->Json() === $before && $t->getLearningRate() === 0.05, 'Invalid schedule changed state');
}
// Reproduce the letter demo without reading or writing any saved model.
require_once __DIR__ . '/../examples/letter_recognition/common_functions.php';
$config = loadConfig();
$config['output']['load_existing_model'] = false;
$net = createOrLoadNetwork($config, 'unused.json');
$samples = prepareTrainingDataFromConfig($config);
$threshold = $config['model']['output']['threshold'];
$initial = calculateAccuracy($net, $samples, $threshold);
$params = $config['backpropagation'];
$trainer = new BackpropagationTrainer($net, $mse, $params['learning_rate'], new Adam());
$curve = $trainer->trainBatch(prepareBackpropData($samples, 1), $params['max_epochs'],
    $params['target_loss'], $params['batch_size']);
$accuracy = calculateAccuracy($net, $samples, $threshold);
progress($accuracy > $initial && $accuracy >= 0.9 && end($curve) < $curve[0], 'Letter classifier stalled');
echo "Installation, CE, MSE, schedules and letter training passed\n";
