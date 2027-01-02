<?php

/**
 * Unit tests for Neural Network Optimizers, Regularization, and Learning Rate Schedules
 * 
 * Tests SGD, Adam, RMSprop optimizers, L1/L2 regularization,
 * learning rate decay schedules, and their integration with BackpropagationTrainer.
 */

// include unit test framework
include_once __DIR__ . "/mc/unit/assert.php";
include_once __DIR__ . "/mc/unit/test.php";
include_once __DIR__ . "/mc/unit/framework.php";

use \mc\unit\Assert;
use \mc\unit\Test;
use \mc\unit\Framework;

// include autoloader
require_once __DIR__ . "/../src/autoload.php";

use mc\nina\Cell;
use mc\nina\Network;
use mc\nina\BackpropagationTrainer;
use mc\nina\activation\Sigmoid;
use mc\nina\loss\MeanSquaredError;
use mc\nina\optimizer\SGD;
use mc\nina\optimizer\Adam;
use mc\nina\optimizer\RMSprop;
use mc\nina\schedule\ConstantSchedule;
use mc\nina\schedule\StepDecaySchedule;
use mc\nina\schedule\ExponentialSchedule;
use mc\nina\schedule\PlateauSchedule;
use mc\nina\exception\ValidationException;
use mc\nina\exception\ComputationException;

/**
 * Test Vanilla SGD and validation
 */
function test_sgd_basic_and_validation(): bool {
    $result = true;

    $sgd = new SGD();
    $result = Assert::Equal('sgd', $sgd->getName()) && $result;
    $result = Assert::Equal(0.0, $sgd->getMomentum()) && $result;
    $result = Assert::Equal(false, $sgd->isNesterov()) && $result;

    // Test parameter validation
    try {
        new SGD(-0.1);
        $result = false;
        Assert::True(false, "", "Should reject negative momentum");
    } catch (ValidationException $e) {
        Assert::True(true, "Correctly rejects negative momentum");
    }

    try {
        new SGD(1.0);
        $result = false;
        Assert::True(false, "", "Should reject momentum >= 1.0");
    } catch (ValidationException $e) {
        Assert::True(true, "Correctly rejects momentum >= 1.0");
    }

    // Test vanilla weight update: w_new = w_old - lr * g
    $cell = new Cell("sgd_cell_1", [1, 2]);
    $gradients = [10, -10];
    $lr = 0.1;

    $sgd->update($cell, $gradients, $lr);
    $dna = $cell->GetDna();

    $expected0 = 0;
    $expected1 = 3;

    $result = Assert::True(abs($dna[0] - $expected0) < 1e-10, "Weight[0] matches SGD formula") && $result;
    $result = Assert::True(abs($dna[1] - $expected1) < 1e-10, "Weight[1] matches SGD formula") && $result;

    return $result;
}

/**
 * Test SGD with Momentum and Nesterov
 */
function test_sgd_momentum_and_nesterov(): bool {
    $result = true;

    $cell = new Cell("momentum_cell", [50]);
    $sgd = new SGD(0.9, false);

    // Step 1: v_0 = 0.9 * 0 + 0.1 = 0.1, delta = -0.1 * 0.1 = -0.01, w = 0.49
    $sgd->update($cell, [10], 0.1);
    $dna1 = $cell->GetDna();
    $result = Assert::True($dna1[0] === 49, "Momentum step 1 matches") && $result;

    // Step 2: v_1 = 0.9 * 0.1 + 0.1 = 0.19, delta = -0.1 * 0.19 = -0.019, w = 0.49 - 0.019 = 0.471
    $sgd->update($cell, [10], 0.1);
    $dna2 = $cell->GetDna();
    $result = Assert::True($dna2[0] === 47, "Momentum step 2 accumulates") && $result;

    // Test reset clears velocity
    $sgd->reset();
    $cell->setDna([50]);
    $sgd->update($cell, [10], 0.1);
    $dnaAfterReset = $cell->GetDna();
    $result = Assert::True($dnaAfterReset[0] === 49, "Reset cleared velocity") && $result;

    // Test Nesterov momentum
    $cellNesterov = new Cell("nesterov_cell", [50]);
    $sgdN = new SGD(0.9, true);
    $result = Assert::True($sgdN->isNesterov(), "Nesterov flag is true") && $result;
    // Step 1: v = 0.9*0 + 0.1 = 0.1, step = 0.9*0.1 + 0.1 = 0.19, delta = -0.1 * 0.19 = -0.019
    $sgdN->update($cellNesterov, [10], 0.1);
    $dnaN = $cellNesterov->GetDna();
    $result = Assert::True($dnaN[0] === 48, "Nesterov step matches formula") && $result;

    return $result;
}

/**
 * Test L1 and L2 Regularization (Weight Decay)
 */
function test_regularization(): bool {
    $result = true;

    // L2 regularization: g_reg = g + lambda * w
    $cell = new Cell("reg_cell_l2", [200]);
    $sgd = new SGD(0.0, false, 0.01); // weightDecay = 0.01
    $result = Assert::Equal(0.01, $sgd->getWeightDecay()) && $result;

    // Gradient = 0.1. g_reg = 0.1 + 0.01 * 2.0 = 0.12. Update = -0.1 * 0.12 = -0.012. w = 1.988
    $sgd->update($cell, [1], 1);
    $dna = $cell->GetDna();
    $result = Assert::True($dna[0] === 197, "L2 weight decay correctly penalizes large weights") && $result;

    // L1 regularization: g_reg = g + l1 * sign(w)
    $cellL1 = new Cell("reg_cell_l1", [2]);
    $sgdL1 = new SGD(0.0, false, 0.0, 1);
    $result = Assert::Equal(1.0, $sgdL1->getL1()) && $result;

    // Gradient = 0.1. g_reg = 0.1 + 0.05 * 1.0 = 0.15. Update = -0.1 * 0.15 = -0.015. w = 1.985
    $sgdL1->update($cellL1, [1], 1);
    $dnaL1 = $cellL1->GetDna();
    $result = Assert::True($dnaL1[0] === 0, "L1 regularization correctly applies sign penalty") && $result;

    return $result;
}

/**
 * Test Adam optimizer
 */
function test_adam_optimizer(): bool {
    $result = true;

    $adam = new Adam(0.9, 0.999, 1e-8);
    $result = Assert::Equal('adam', $adam->getName()) && $result;
    $result = Assert::Equal(0.9, $adam->getBeta1()) && $result;
    $result = Assert::Equal(0.999, $adam->getBeta2()) && $result;
    $result = Assert::Equal(1e-8, $adam->getEpsilon()) && $result;

    // Test parameter validation
    try {
        new Adam(0.0);
        $result = false;
        Assert::True(false, "", "Should reject beta1 <= 0");
    } catch (ValidationException $e) {
        Assert::True(true, "Correctly rejects invalid beta1");
    }

    try {
        new Adam(0.9, 1.0);
        $result = false;
        Assert::True(false, "", "Should reject beta2 >= 1");
    } catch (ValidationException $e) {
        Assert::True(true, "Correctly rejects invalid beta2");
    }

    // Step 1 update verification
    $cell = new Cell("adam_cell", [1]);
    $g = 2;
    $lr = 1;

    // m = (1-0.9)*0.2 = 0.02, m_hat = 0.02 / (1-0.9) = 0.2
    // v = (1-0.999)*(0.2^2) = 0.00004, v_hat = 0.00004 / (1-0.999) = 0.04
    // step = lr * m_hat / (sqrt(v_hat) + eps) = 0.01 * 0.2 / (0.2 + 1e-8) ≈ 0.01
    // w_new ≈ 1.0 - 0.01 = 0.99
    $adam->update($cell, [$g], $lr);
    $dna = $cell->GetDna();
    $result = Assert::True($dna[0] === 0, "Adam step 1 computes normalized update") && $result;

    // Test Adam reset
    $adam->reset();
    $cell->setDna([1]);
    $adam->update($cell, [$g], $lr);
    $dnaReset = $cell->GetDna();
    $result = Assert::True($dnaReset[0] === 0, "Adam reset re-initializes step count and moments") && $result;

    return $result;
}

/**
 * Test RMSprop optimizer
 */
function test_rmsprop_optimizer(): bool {
    $result = true;

    $rmsprop = new RMSprop(0.9, 1e-8, 0.0);
    $result = Assert::Equal('rmsprop', $rmsprop->getName()) && $result;
    $result = Assert::Equal(0.9, $rmsprop->getAlpha()) && $result;
    $result = Assert::Equal(1e-8, $rmsprop->getEpsilon()) && $result;

    // Test parameter validation
    try {
        new RMSprop(1.0);
        $result = false;
        Assert::True(false, "", "Should reject alpha >= 1");
    } catch (ValidationException $e) {
        Assert::True(true, "Correctly rejects invalid alpha");
    }

    // Step 1 update verification:
    // v = 0.9 * 0 + 0.1 * (0.4^2) = 0.016
    // normG = 0.4 / (sqrt(0.016) + 1e-8) = 0.4 / 0.1264911 = 3.1622776
    // delta = -0.01 * 3.1622776 = -0.0316228
    // w = 1.0 - 0.0316228 = 0.968377
    $cell = new Cell("rmsprop_cell", [1]);
    $rmsprop->update($cell, [4], 1);
    $dna = $cell->GetDna();
    $expected = 0; // 1 - round(4 / sqrt(0.1 * 16)) saturates at zero.
    $result = Assert::True(abs($dna[0] - $expected) < 1e-5, "RMSprop step matches expected value: {$dna[0]} ≈ {$expected}") && $result;

    return $result;
}

/**
 * Test Learning Rate Schedules
 */
function test_learning_rate_schedules(): bool {
    $result = true;

    // ConstantSchedule
    $const = new ConstantSchedule();
    $result = Assert::Equal(0.05, $const->getLearningRate(0, 0.05)) && $result;
    $result = Assert::Equal(0.05, $const->getLearningRate(100, 0.05)) && $result;

    // StepDecaySchedule: stepSize = 5, gamma = 0.5
    $step = new StepDecaySchedule(5, 0.5);
    $result = Assert::Equal(0.1, $step->getLearningRate(0, 0.1)) && $result;
    $result = Assert::Equal(0.1, $step->getLearningRate(4, 0.1)) && $result;
    $result = Assert::Equal(0.05, $step->getLearningRate(5, 0.1)) && $result;
    $result = Assert::Equal(0.025, $step->getLearningRate(10, 0.1)) && $result;

    // ExponentialSchedule: gamma = 0.9
    $exp = new ExponentialSchedule(0.9);
    $result = Assert::Equal(0.1, $exp->getLearningRate(0, 0.1)) && $result;
    $result = Assert::True(abs($exp->getLearningRate(1, 0.1) - 0.09) < 1e-10, "Exponential decay at epoch 1") && $result;
    $result = Assert::True(abs($exp->getLearningRate(2, 0.1) - 0.081) < 1e-10, "Exponential decay at epoch 2") && $result;

    // PlateauSchedule: patience = 2, factor = 0.5
    $plateau = new PlateauSchedule(0.5, 2, 0.01);
    $lr0 = $plateau->getLearningRate(0, 0.1, 1.0); // best = 1.0
    $result = Assert::Equal(0.1, $lr0) && $result;

    $lr1 = $plateau->getLearningRate(1, 0.1, 0.995); // improved by < 0.01 (wait=1)
    $result = Assert::Equal(0.1, $lr1) && $result;

    $lr2 = $plateau->getLearningRate(2, 0.1, 0.993); // wait=2 -> triggers decay!
    $result = Assert::Equal(0.05, $lr2) && $result;

    return $result;
}

/**
 * Test BackpropagationTrainer integration with Adam, RMSprop, Schedulers, and Mini-batching
 */
function test_backprop_trainer_full_integration(): bool {
    $result = true;

    $network = Network::Create("integration_net", 2, 2);
    $network->GetLayer(1)->GetCell(0)->setBias(1);
    $network->GetLayer(1)->GetCell(1)->setBias(1);
    $adam = new Adam(0.9, 0.999);
    $stepSchedule = new StepDecaySchedule(2, 0.5);

    $trainer = new BackpropagationTrainer(
        $network,
        new MeanSquaredError(),
        1,
        $adam,
        $stepSchedule
    );

    $result = Assert::Equal('adam', $trainer->getOptimizer()->getName()) && $result;
    $result = Assert::True($trainer->getLearningRateSchedule() instanceof StepDecaySchedule, "Schedule is StepDecay") && $result;

    // Test computeGradients method without updating weights
    $initialWeights = $network->GetLayer(0)->GetCell(0)->GetDna();
    $grads = $trainer->computeGradients([0.5, 0.5], [1.0, 0.0]);
    $weightsAfterGrad = $network->GetLayer(0)->GetCell(0)->GetDna();

    $result = Assert::Equal(count($grads), 2) && $result; // 2 layers
    $result = Assert::Equal($initialWeights, $weightsAfterGrad) && $result; // Weights unchanged

    // Test mini-batch training (batchSize = 2)
    $trainingData = [
        [[1, 2], [5, 6]],
        [[4, 5], [6, 5]],
        [[7, 1], [6, 6]],
        [[3, 8], [5, 5]],
    ];

    $losses = $trainer->trainBatch($trainingData, 4, null, 2); // 4 epochs, batchSize = 2
    $result = Assert::Equal(4, count($losses)) && $result;
    $lossDecreasedAdam = end($losses) < $losses[0];
    $result = Assert::True($lossDecreasedAdam, "Loss decreased with Adam and mini-batching", "Adam loss did not decrease: " . end($losses) . " >= " . $losses[0]) && $result;

    // Test learning rate decay during training
    // At epoch 0, 1: lr = 1. At epoch 2, 3: lr = 0.5.
    $currentLr = $trainer->getLearningRate();
    $result = Assert::True($currentLr === 0.5, "Learning rate scheduled down correctly") && $result;

    // Test RMSprop integration
    $networkRMS = Network::Create("rmsprop_net", 2, 2);
    $networkRMS->GetLayer(1)->GetCell(0)->setBias(1);
    $networkRMS->GetLayer(1)->GetCell(1)->setBias(1);
    $trainerRMS = new BackpropagationTrainer($networkRMS, new MeanSquaredError(), 0.5);
    $trainerRMS->setOptimizer(new RMSprop(0.95));
    $trainerRMS->setWeightDecay(0.001);
    $result = Assert::Equal('rmsprop', $trainerRMS->getOptimizer()->getName()) && $result;
    $result = Assert::Equal(0.001, $trainerRMS->getWeightDecay()) && $result;

    $lossesRMS = $trainerRMS->trainBatch($trainingData, 10);
    $lossDecreasedRMS = end($lossesRMS) < $lossesRMS[0];
    $result = Assert::True($lossDecreasedRMS, "Loss decreased with RMSprop", "RMSprop loss did not decrease: " . end($lossesRMS) . " >= " . $lossesRMS[0]) && $result;

    return $result;
}

$framework = new Framework();

$framework->AddTest("test_sgd_basic_and_validation");
$framework->AddTest("test_sgd_momentum_and_nesterov");
$framework->AddTest("test_regularization");
$framework->AddTest("test_adam_optimizer");
$framework->AddTest("test_rmsprop_optimizer");
$framework->AddTest("test_learning_rate_schedules");
$framework->AddTest("test_backprop_trainer_full_integration");

echo "=== Testing Neural Network Optimizers, Regularization, and Schedules ===\n\n";

$framework->Run();
$framework->PrintInfo();

if ($framework->TotalPassed() === $framework->TotalTests()) {
    echo "\n🎉 All Optimizer and Schedule tests passed!\n";
    echo "✅ SGD with momentum and Nesterov works correctly\n";
    echo "✅ L1 and L2 weight decay regularizations function properly\n";
    echo "✅ Adam optimizer computes adaptive moments correctly\n";
    echo "✅ RMSprop optimizer adapts learning rates accurately\n";
    echo "✅ Constant, StepDecay, Exponential, and Plateau schedules work\n";
    echo "✅ Mini-batch gradient accumulation and full integration verified\n\n";
} else {
    echo "\n❌ Some optimizer tests failed.\n";
}
exit($framework->ExitCode());
