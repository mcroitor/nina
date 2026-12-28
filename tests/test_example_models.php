<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';
require_once __DIR__ . '/../examples/digit_recognition/common.php';
require_once __DIR__ . '/../examples/letter_recognition/common_functions.php';

// Test the shipped snapshots without running trainers or writing to examples/.
$models = [
    'demo_model' => [[2, 4, 1], 'sigmoid'],
    'simple/xoxo_model' => [[9, 18, 9], 'softmax'],
    'digit_recognition/digit_model' => [[35, 24, 10], 'softmax'],
    'letter_recognition/a_recognition_model' => [[64, 32, 16, 1], 'sigmoid'],
    'chess_fen/chess_fen_model' => [[67, 48, 24, 13], 'softmax'],
    'WAF/waf_model' => [[23, 32, 16, 5], 'softmax'],
];
foreach ($models as $file => [$widths, $output]) {
    $net = Network::Load(file_get_contents(__DIR__ . "/../examples/$file.json"));
    if ($net->GetNrLayers() !== count($widths) - 1) {
        throw new RuntimeException("$file: layer count");
    }
    foreach ($net->layersInOrder() as $i => $layer) {
        $activation = $i === count($widths) - 2 ? $output : 'tanh';
        if ($layer->GetSize() !== $widths[$i + 1]) {
            throw new RuntimeException("$file: layer $i width");
        }
        foreach ($layer->cellsInOrder() as $cell) {
            if ($cell->GetSize() !== $widths[$i] || $cell->getBias() === null ||
                $cell->GetActivationFunction()->getName() !== $activation) {
                throw new RuntimeException("$file: layer $i parameters");
            }
        }
    }
    $x = array_fill(0, $widths[0], 0.25);
    $p = $net->Calculate($x);
    if (!is_finite(array_sum($p)) || ($output === 'softmax' && abs(array_sum($p) - 1) > 1e-12)
        || (new BackpropagationTrainer($net, new MeanSquaredError(), 0.01))->forwardPass($x) !== $p) {
        throw new RuntimeException("$file: invalid prediction");
    }
    $loaded[$file] = $net;
}

foreach ([[0, 0], [0, 1], [1, 0], [1, 1]] as [$a, $b]) {
    if (($loaded['demo_model']->Calculate([$a, $b])[0] > 0.5) !== ($a !== $b)) {
        throw new RuntimeException("XOR $a $b");
    }
}
foreach (getBaseDigitPatterns() as $digit => $pixels) {
    $p = $loaded['digit_recognition/digit_model']->Calculate($pixels);
    if (array_search(max($p), $p, true) !== $digit) {
        throw new RuntimeException("Digit $digit");
    }
}
$letters = $loaded['letter_recognition/a_recognition_model'];
if ($letters->Calculate(createLetterA())[0] <= 0.5 || $letters->Calculate(createLetterB())[0] > 0.5) {
    throw new RuntimeException('Letter classification');
}
echo "Example models OK\n";
