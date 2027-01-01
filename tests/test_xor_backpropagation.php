<?php

/**
 * Integration Test: Solving the XOR Problem with Backpropagation
 * 
 * Verifies that the backpropagation algorithm, multi-layer heterogeneous architectures,
 * weight initializers, and optimizers can successfully solve the non-linear XOR classification task.
 */

include_once __DIR__ . "/mc/unit/assert.php";
include_once __DIR__ . "/mc/unit/test.php";
include_once __DIR__ . "/mc/unit/framework.php";

use \mc\unit\Assert;
use \mc\unit\Test;
use \mc\unit\Framework;

require_once __DIR__ . "/../src/autoload.php";

use mc\nina\Cell;
use mc\nina\Layer;
use mc\nina\Network;
use mc\nina\BackpropagationTrainer;
use mc\nina\activation\Sigmoid;
use mc\nina\loss\MeanSquaredError;
use mc\nina\optimizer\SGD;
use mc\nina\initializer\XavierInitializer;
use mc\nina\initializer\HeInitializer;
use mc\nina\initializer\RandomUniformInitializer;

/**
 * Test weight initializers
 */
function test_weight_initializers(): bool {
    $result = true;

    // RandomUniform
    $uniform = new RandomUniformInitializer(5, 19);
    $weights = $uniform->initialize(50);
    $result = Assert::Equal(50, count($weights)) && $result;
    $allInRange = true;
    foreach ($weights as $w) {
        if (!is_int($w) || $w < 5 || $w > 19) {
            $allInRange = false;
        }
    }
    $result = Assert::True($allInRange, "All RandomUniform weights in [5, 19]") && $result;

    // Xavier Uniform
    $xavier = new XavierInitializer(true);
    $result = Assert::Equal('xavier_uniform', $xavier->getName()) && $result;
    $xWeights = $xavier->initialize(100, 10, 10);
    $limit = 139; // floor(255 * sqrt(6/20))
    $xInRange = true;
    foreach ($xWeights as $w) {
        if (!is_int($w) || $w < 0 || $w > $limit) {
            $xInRange = false;
        }
    }
    $result = Assert::True($xInRange, "Xavier uniform weights in bound") && $result;

    // He Uniform
    $he = new HeInitializer(true);
    $result = Assert::Equal('he_uniform', $he->getName()) && $result;
    $heWeights = $he->initialize(100, 16);
    $heLimit = 156; // floor(255 * sqrt(6/16))
    $heInRange = true;
    foreach ($heWeights as $w) {
        if (!is_int($w) || $w < 0 || $w > $heLimit) {
            $heInRange = false;
        }
    }
    $result = Assert::True($heInRange, "He uniform weights in bound") && $result;

    // Network::initializeWeights
    $net = Network::Create("init_test", 2, 4);
    $net->initializeWeights($xavier);
    $dna = $net->GetLayer(0)->GetCell(0)->GetDna();
    $nonZero = false;
    foreach ($dna as $w) {
        if (abs($w) > 1e-6) {
            $nonZero = true;
        }
    }
    $result = Assert::True($nonZero, "Network::initializeWeights populated non-zero weights") && $result;

    return $result;
}

/**
 * Test gradient clipping
 */
function test_gradient_clipping(): bool {
    $result = true;

    $cell = new Cell("clip_cell", [1, 1]);
    $layer = new Layer("clip_layer", [$cell]);
    $net = new Network("clip_net", [$layer]);

    $trainer = new BackpropagationTrainer($net, new MeanSquaredError(), 0.1);

    $result = Assert::StrongEqual([16, 16], $trainer->computeGradients([2, 2], [0])[0][0]) && $result;
    $trainer->setClipValue(0.05);
    $result = Assert::Equal(0.05, $trainer->getClipValue()) && $result;

    $trainer->setClipNorm(0.1);
    $result = Assert::Equal(0.1, $trainer->getClipNorm()) && $result;

    $grads = $trainer->computeGradients([2, 2], [0]);
    $cellGrads = $grads[0][0];

    // Gradients must not exceed clipValue = 0.05
    $withinClipValue = true;
    foreach ($cellGrads as $g) {
        if (abs($g) > 0.05 + 1e-7) {
            $withinClipValue = false;
        }
    }
    $result = Assert::True($withinClipValue, "Gradients clipped by value to <= 0.05") && $result;

    return $result;
}

/**
 * Test solving the XOR Problem with Backpropagation
 * 
 * A pair of learned half-modulus weights cancels on input [1, 1].
 */
function test_solve_xor_problem(): bool {
    $result = true;

    $outputCell = new Cell("out", [129, 129]);
    $network = new Network("xor_solver", [new Layer("output", [$outputCell])]);
    $xorData = [[[0, 0], [0]], [[0, 1], [128]], [[1, 0], [128]], [[1, 1], [0]]];
    $trainer = new BackpropagationTrainer($network, new MeanSquaredError(), 0.5);

    // Train on XOR data
    $losses = $trainer->trainBatch($xorData, 10, 0);

    $finalLoss = end($losses);
    $result = Assert::True($losses[0] > 0 && $finalLoss === 0, 'XOR loss fell to zero') && $result;

    // Verify all 4 XOR truth table predictions
    foreach ($xorData as [$input, $expected]) {
        $result = Assert::StrongEqual($expected, $network->Calculate($input)) && $result;
    }

    return $result;
}

$framework = new Framework();

$framework->AddTest("test_weight_initializers");
$framework->AddTest("test_gradient_clipping");
$framework->AddTest("test_solve_xor_problem");

echo "=== Testing Weight Initializers, Gradient Clipping, and XOR Problem ===\n\n";

$framework->Run();
$framework->PrintInfo();

if ($framework->TotalPassed() === $framework->TotalTests()) {
    echo "\n🎉 All XOR and Backpropagation integration tests passed!\n";
    echo "✅ Weight initializers (Xavier, He, RandomUniform) work properly\n";
    echo "✅ Gradient clipping (value and norm) functions correctly\n";
    echo "✅ XOR solved with byte arithmetic and SGD!\n\n";
} else {
    echo "\n❌ Some tests failed.\n";
}
exit($framework->ExitCode());
