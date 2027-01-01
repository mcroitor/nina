<?php

namespace mc\unit;

class Framework {
    /**
     * List of tests
     * @var array<Test>
     */
    private array $tests = [];
    private bool $unknownTest = false;

    public function Reset() {
        $this->unknownTest = false;
        foreach ($this->tests as $test) {
            $test->Reset();
        }
        Assert::Reset();
    }

    public function AddTest(string $testName): void {
        $this->tests[$testName] = new Test($testName);
    }

    public function RunTest($testName): void {
        if(empty($this->tests[$testName])){
            $this->unknownTest = true;
            echo "[WARN] test {$testName} was not found." . PHP_EOL;
            return;
        }
        $this->tests[$testName]->Run();
    }

    public function Run(): void {
        $this->Reset();
        foreach($this->tests as $testName => $test){
            $this->RunTest($testName);
        }
    }

    public function TotalTests(): int {
        return count($this->tests);
    }

    public function TotalPassed(): int {
        return count(array_filter($this->tests, static fn(Test $test) => $test->IsPassed()));
    }

    public function TotalFailed(): int {
        return $this->TotalTests() - $this->TotalPassed();
    }

    public function ExitCode(): int {
        return $this->tests && !$this->unknownTest && $this->TotalFailed() === 0 && Assert::Failed() === 0 ? 0 : 1;
    }

    public function PrintInfo(): void {
        echo "=============== TESTS ================" . PHP_EOL;
        echo "total: {$this->TotalTests()}, passed: {$this->TotalPassed()}, failed: {$this->TotalFailed()}" . PHP_EOL;
        echo "============== ASSERTS ===============" . PHP_EOL;
        echo "total: " . Assert::Total() . ", passed: " . Assert::Passed() . ", failed: " . Assert::Failed() . PHP_EOL;
    }
}
