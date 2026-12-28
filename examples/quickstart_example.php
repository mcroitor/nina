<?php
declare(strict_types=1);

use mc\nina\activation\{Sigmoid, Tanh};
use mc\nina\initializer\XavierInitializer;
use mc\nina\loss\MeanSquaredError;
use mc\nina\optimizer\Adam;

require_once __DIR__ . '/../src/autoload.php';

// XOR: результат равен единице, когда входы различаются.
mt_srand(97);
$data = [[[0, 0], [0]], [[0, 1], [1]], [[1, 0], [1]], [[1, 1], [0]]];
$hidden = [];
for ($i = 0; $i < 4; ++$i) {
    $hidden[] = Cell::Create("h$i", 2, 0.0, new Tanh(), true);
}
$network = new Network('xor', [
    new Layer('hidden', $hidden),
    new Layer('output', [Cell::Create('result', 4, 0.0, new Sigmoid(), true)]),
]);
$network->initializeWeights(new XavierInitializer());
$trainer = new BackpropagationTrainer($network, new MeanSquaredError(), 0.05, new Adam());
$losses = $trainer->trainBatch($data, 1000, 0.001, 4);
printf("XOR 2 → 4 → 1, seed=97, MSE: %.6f → %.6f\n", $losses[0], end($losses));

$json = $network->Json();
$restored = Network::Load($json);
foreach ($data as [$input, $target]) {
    $prediction = $restored->Calculate($input)[0];
    printf("%d XOR %d = %d (%.4f)\n", $input[0], $input[1], (int)($prediction >= 0.5), $prediction);
    if (!is_finite($prediction) || (int)($prediction >= 0.5) !== $target[0]) {
        throw new RuntimeException('Ошибка классификации XOR');
    }
}
if (file_put_contents(__DIR__ . '/demo_model.json', $json) !== strlen($json)) {
    throw new RuntimeException('Ошибка записи demo_model.json');
}
