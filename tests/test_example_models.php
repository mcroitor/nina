<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';
require_once __DIR__ . '/../examples/digit_recognition/common.php';
require_once __DIR__ . '/../examples/letter_recognition/common_functions.php';
require_once __DIR__ . '/../examples/WAF/waf_common.php';
require_once __DIR__ . '/../examples/simple/board.php';

// Test the shipped snapshots without running trainers or writing to examples/.
$models = [
    'demo_model' => [[2, 2, 2], 'softmax'],
    'simple/xoxo_model' => [[18, 9], 'softmax'],
    'digit_recognition/digit_model' => [[35, 10], 'softmax'],
    'letter_recognition/a_recognition_model' => [[64, 2], 'softmax'],
    'chess_fen/chess_fen_byte' => [[134, 13], 'softmax'],
    'WAF/waf_model' => [[92, 5], 'softmax'],
];
foreach ($models as $file => [$widths, $output]) {
    $path = __DIR__ . "/../examples/$file";
    $net = (new mc\nina\serialization\BinaryModelSerializer())->load($path . '.nina');
    if ($net->GetNrLayers() !== count($widths) - 1) {
        throw new RuntimeException("$file: layer count");
    }
    foreach ($net->layersInOrder() as $i => $layer) {
        $activation = $i === count($widths) - 2 ? $output : 'relu';
        if ($layer->GetSize() !== $widths[$i + 1]) {
            throw new RuntimeException("$file: layer $i width");
        }
        foreach ($layer->cellsInOrder() as $cell) {
            if ($cell->GetSize() !== $widths[$i] || !is_int($cell->getBias()) ||
                $cell->GetActivationFunction()->getName() !== $activation) {
                throw new RuntimeException("$file: layer $i parameters");
            }
        }
    }
    $x = array_fill(0, $widths[0], 1);
    $p = $net->Calculate($x);
    if (!is_finite(array_sum($p)) || ($output === 'softmax' && array_sum($p) !== \mc\MAX_WEIGHT)
        || (new BackpropagationTrainer($net, new MeanSquaredError(), 0.01))->forwardPass($x) !== $p) {
        throw new RuntimeException("$file: invalid prediction");
    }
    $loaded[$file] = $net;
}

foreach ([[0, 0], [0, 1], [1, 0], [1, 1]] as [$a, $b]) {
    if (($loaded['demo_model']->Calculate([$a, $b])[1] >= 128) !== ($a !== $b)) {
        throw new RuntimeException("XOR $a $b");
    }
}
foreach ([[[], 0], [[1], 4], [[0, 0, 1], 4]] as [$board, $move]) {
    $scores = $loaded['simple/xoxo_model']->Calculate(boardBits(array_pad($board, 9, 0)));
    if (array_search(max($scores), $scores, true) !== $move) {
        throw new RuntimeException("Opening move $move");
    }
}
mt_srand(98);
$flips = 0;
foreach (getBaseDigitPatterns() as $digit => $pixels) {
    if (addDigitNoise($pixels, 0) !== $pixels || addDigitNoise($pixels, 1) !== array_map(fn($p) => 1 - $p, $pixels)) {
        throw new RuntimeException('Pixel flip endpoints');
    }
    foreach (addDigitNoise($pixels, 0.15) as $i => $pixel) {
        if ($pixel !== 0 && $pixel !== 1) {
            throw new RuntimeException('Non-binary noisy digit');
        }
        $flips += (int) ($pixel !== $pixels[$i]);
    }
    $p = $loaded['digit_recognition/digit_model']->Calculate($pixels);
    if (array_search(max($p), $p, true) !== $digit) {
        throw new RuntimeException("Digit $digit");
    }
}
if ($flips < 25 || $flips > 80) {
    throw new RuntimeException("Unexpected number of flipped pixels: $flips of 350");
}
$letters = $loaded['letter_recognition/a_recognition_model'];
if ($letters->Calculate(createLetterA())[1] < 128 || $letters->Calculate(createLetterB())[1] >= 128) {
    throw new RuntimeException('Letter classification');
}
$waf = evaluateWafPerformance($loaded['WAF/waf_model'], getWafCorpus()['test']);
if ($waf['correct'] !== $waf['total']) {
    throw new RuntimeException('WAF fixture regression');
}
echo "Example models OK\n";
