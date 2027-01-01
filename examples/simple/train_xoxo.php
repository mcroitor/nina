<?php

require_once __DIR__ . '/../byte_classifier.php';
require_once __DIR__ . '/board.php';

use mc\nina\{Network, Trainer};
use mc\nina\serialization\BinaryModelSerializer;

$useGA = in_array('--ga', $argv, true) || in_array('--genetic', $argv, true);
mt_srand(97);
// 18 Canonical Tic-Tac-Toe Training Samples
// 0 = Empty, 1 = X (Player), 2 = O (Opponent)
$TRAIN_DATA = [
    [
        'input'  => [0, 0, 0, 0, 0, 0, 0, 0, 0],
        'target' => [1, 0, 0, 0, 0, 0, 0, 0, 0] // Opening: take top-left corner
    ],
    [
        'input'  => [1, 0, 0, 0, 0, 0, 0, 0, 0],
        'target' => [1, 0, 0, 0, 2, 0, 0, 0, 0] // O response: take center against corner opening
    ],
    [
        'input'  => [0, 0, 1, 0, 0, 0, 0, 0, 0],
        'target' => [0, 0, 1, 0, 2, 0, 0, 0, 0] // O response: take center against corner opening
    ],
    [
        'input'  => [0, 0, 0, 0, 0, 0, 1, 0, 0],
        'target' => [0, 0, 0, 0, 2, 0, 1, 0, 0] // O response: take center against corner opening
    ],
    [
        'input'  => [0, 0, 0, 0, 0, 0, 0, 0, 1],
        'target' => [0, 0, 0, 0, 2, 0, 0, 0, 1] // O response: take center against corner opening
    ],
    [
        'input'  => [1, 2, 0, 0, 0, 0, 0, 0, 0],
        'target' => [1, 2, 0, 1, 0, 0, 0, 0, 0] // Take middle-left
    ],
    [
        'input'  => [1, 0, 2, 0, 0, 0, 0, 0, 0],
        'target' => [1, 0, 2, 1, 0, 0, 0, 0, 0] // Take middle-left
    ],
    [
        'input'  => [1, 0, 0, 2, 0, 0, 0, 0, 0],
        'target' => [1, 1, 0, 2, 0, 0, 0, 0, 0] // Take top-center
    ],
    [
        'input'  => [1, 0, 0, 0, 2, 0, 0, 0, 0],
        'target' => [1, 0, 0, 1, 2, 0, 0, 0, 0] // Respond to center
    ],
    [
        'input'  => [1, 0, 0, 0, 0, 2, 0, 0, 0],
        'target' => [1, 0, 1, 0, 0, 2, 0, 0, 0] // Take top-right
    ],
    [
        'input'  => [1, 0, 0, 0, 0, 0, 2, 0, 0],
        'target' => [1, 1, 0, 0, 0, 0, 2, 0, 0] // Take top-center
    ],
    [
        'input'  => [1, 0, 0, 0, 0, 0, 0, 2, 0],
        'target' => [1, 0, 1, 0, 0, 0, 0, 2, 0] // Take top-right
    ],
    [
        'input'  => [1, 0, 0, 0, 0, 0, 0, 0, 2],
        'target' => [1, 0, 0, 0, 0, 0, 1, 0, 2] // Take bottom-left
    ],
    [
        'input'  => [1, 2, 0, 1, 0, 0, 2, 0, 0],
        'target' => [1, 2, 0, 1, 1, 0, 2, 0, 0] // Take center
    ],
    [
        'input'  => [1, 2, 0, 1, 1, 0, 2, 0, 2],
        'target' => [1, 2, 0, 1, 1, 1, 2, 0, 2] // Complete row (winning move)
    ],
    [
        'input'  => [1, 2, 0, 1, 1, 0, 2, 2, 0],
        'target' => [1, 2, 0, 1, 1, 0, 2, 2, 1] // Complete column (winning move)
    ],
    [
        'input'  => [0, 0, 0, 0, 0, 0, 1, 0, 0],
        'target' => [0, 0, 0, 0, 2, 0, 1, 0, 0] // O response: take center against corner opening
    ],
    [
        'input'  => [0, 0, 0, 0, 0, 2, 1, 0, 0],
        'target' => [0, 0, 0, 0, 1, 2, 1, 0, 0] // X response: seize center when O plays edge
    ],
];

$NET_FILE = __DIR__ . '/xoxo_model.nina';
$serializer = new BinaryModelSerializer();
try {
    $network = in_array('--resume', $argv, true)
        ? $serializer->load($NET_FILE) : byteClassifier('moves', 18, 9);
    $pairs = $samples = [];
    foreach ($TRAIN_DATA as $sample) {
        $target = array_map(static fn($before, $after) => $before === 0 && $after !== 0 ? 255 : 0,
            $sample['input'], $sample['target']);
        if (array_sum($target) !== 255) {
            throw new RuntimeException('Expected one new move');
        }
        $input = boardBits($sample['input']);
        $pairs[] = [$input, $target];
        $samples[] = [$input, array_search(255, $target, true)];
    }
    $startTime = microtime(true);
    if (!$useGA) {
        $bestNetwork = fitByteClassifier($network, $samples, 200);
    } else {
        // =========================================================================
        // GENETIC ALGORITHM TRAINING (Evolutionary)
        // =========================================================================
        $populationSize = 100;
        $mutationRate = 10;
        $maxGenerations = 1000;
        $targetAccuracy = 1.0;

        echo "Configuring Genetic Algorithm Trainer (pop={$populationSize}, mut={$mutationRate}%)...\n";
        $trainer = new Trainer($network, $populationSize, $mutationRate);

        echo "Starting evolutionary training (max {$maxGenerations} generations)...\n";
        $bestNetwork = $network;
        $bestAcc = evaluateMoveAccuracy($network, $TRAIN_DATA) / count($TRAIN_DATA);

        for ($gen = 1; $gen <= $maxGenerations; $gen++) {
            // Trainer screens the first eight pairs. Rotate the subset across generations.
            shuffle($pairs);
            $trainer->TrainBatch($pairs);

            // Periodically evaluate move accuracy
            if ($gen % 25 === 0 || $gen === 1 || $gen === $maxGenerations) {
                $candidate = $trainer->getBestNetwork();
                $correct = evaluateMoveAccuracy($candidate, $TRAIN_DATA);
                $acc = $correct / count($TRAIN_DATA);

                if ($acc > $bestAcc) {
                    $bestAcc = $acc;
                    $bestNetwork = $candidate;
                }

                echo "Generation {$gen}: accuracy = " . round($acc * 100, 1) . "% (best: " . round($bestAcc * 100, 1) . "%)\n";

                if ($acc >= $targetAccuracy) {
                    echo "🎯 Target accuracy reached at generation {$gen}!\n";
                    break;
                }
            }
        }

        $trainingTime = microtime(true) - $startTime;
        echo "✓ Evolution finished in " . round($trainingTime, 3) . "s\n\n";
    }

    // =========================================================================
    // FINAL EVALUATION
    // =========================================================================
    echo "=========================================\n";
    echo "          Final Move Evaluation          \n";
    echo "=========================================\n";

    $correctMoves = 0;
    foreach ($TRAIN_DATA as $idx => $sample) {
        $normInput = boardBits( $sample['input']);
        $scores = $bestNetwork->Calculate($normInput);

        // Find top predicted move among empty cells
        $bestPos = -1;
        $bestScore = -INF;
        for ($i = 0; $i < 9; $i++) {
            if ($sample['input'][$i] === 0 && $scores[$i] > $bestScore) {
                $bestScore = $scores[$i];
                $bestPos = $i;
            }
        }

        // Expected move position
        $expectedPos = -1;
        for ($i = 0; $i < 9; $i++) {
            if ($sample['input'][$i] === 0 && $sample['target'][$i] !== 0) {
                $expectedPos = $i;
                break;
            }
        }

        $isMatch = ($bestPos === $expectedPos);
        if ($isMatch) {
            $correctMoves++;
        }

        $status = $isMatch ? "✓ PASS" : "✗ FAIL";
        echo sprintf("Sample %2d: Expected pos %d, Got pos %d  [%s]\n", $idx + 1, $expectedPos + 1, $bestPos + 1, $status);
    }

    $finalAccuracy = ($correctMoves / count($TRAIN_DATA)) * 100;
    echo "\n🎯 Move Accuracy: " . round($finalAccuracy, 1) . "% ({$correctMoves}/" . count($TRAIN_DATA) . ")\n\n";

    if ($correctMoves !== count($TRAIN_DATA)) {
        throw new RuntimeException('Missed training moves; model unchanged');
    }
    $serializer->save($bestNetwork, $NET_FILE, true);
    echo "\n🎉 Model is ready! You can test it by running:\n";
    echo "   php examples/simple/xoxo.php\n\n";

} catch (Exception $e) {
    fwrite(STDERR, "Error: " . $e->getMessage() . "\n");
    fwrite(STDERR, "File: " . $e->getFile() . ":" . $e->getLine() . "\n");
    exit(1);
}

/**
 * Evaluates move accuracy for a network against training data
 */
function evaluateMoveAccuracy(Network $network, array $trainData): int
{
    $correct = 0;
    foreach ($trainData as $sample) {
        $normInput = boardBits( $sample['input']);
        $scores = $network->Calculate($normInput);

        $bestPos = -1;
        $bestScore = -INF;
        for ($i = 0; $i < 9; $i++) {
            if ($sample['input'][$i] === 0 && $scores[$i] > $bestScore) {
                $bestScore = $scores[$i];
                $bestPos = $i;
            }
        }

        $expectedPos = -1;
        for ($i = 0; $i < 9; $i++) {
            if ($sample['input'][$i] === 0 && $sample['target'][$i] !== 0) {
                $expectedPos = $i;
                break;
            }
        }

        if ($bestPos === $expectedPos) {
            $correct++;
        }
    }
    return $correct;
}
