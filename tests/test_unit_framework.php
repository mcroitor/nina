<?php
declare(strict_types=1);

require_once __DIR__ . '/mc/unit/assert.php';
require_once __DIR__ . '/mc/unit/test.php';
require_once __DIR__ . '/mc/unit/framework.php';

use mc\unit\{Assert, Framework};

// Check the runner independently of its own assertions.
function verifyRunner(bool $ok, string $message): void
{
    if (!$ok) {
        throw new RuntimeException($message);
    }
}

function runnerPass(): bool
{
    return Assert::IsNull(null);
}

function runnerIgnoredFailures(): bool
{
    Assert::IsNull(0);
    Assert::IsNull(false);
    Assert::IsNull('');
    return true;
}

function runnerError(): bool
{
    throw new TypeError('intentional test error');
}

function runnerFalse(): bool
{
    return false;
}

// Expected failures must not appear as failures of the outer test script.
ob_start();
try {
    $suite = new Framework();
    verifyRunner($suite->ExitCode() === 1, 'An empty suite reported success');
    $suite->AddTest('runnerPass');
    for ($i = 0; $i < 2; ++$i) {
        $suite->Run();
        verifyRunner($suite->ExitCode() === 0 && $suite->TotalPassed() === 1
            && $suite->TotalFailed() === 0 && Assert::Total() === 1, 'Repeated run accumulated results');
    }
    $suite->RunTest('runnerPass');
    verifyRunner($suite->TotalPassed() === 1, 'A repeated case was counted twice');
    $suite->RunTest('unknownCase');
    verifyRunner($suite->ExitCode() === 1, 'Unknown test accepted');
    $suite->Run();
    verifyRunner($suite->ExitCode() === 0, 'New run retained a previous error');

    $suite = new Framework();
    foreach (['runnerIgnoredFailures', 'runnerError', 'runnerFalse', 'missingTestFunction', 'runnerPass'] as $name) {
        $suite->AddTest($name);
    }
    $suite->Run();
    verifyRunner(Assert::Total() === 4 && Assert::Failed() === 3, 'Strict null comparison or assertion count');
    verifyRunner($suite->TotalPassed() === 1 && $suite->TotalFailed() === 4
        && $suite->ExitCode() === 1, 'Failure accounting or continuation after TypeError');
} finally {
    ob_end_clean();
}
echo "Unit framework: strict null, repeated runs, failures and exit codes passed\n";
