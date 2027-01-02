<?php

namespace mc\unit;

class Test{
    private string $function = "";
    private bool $result = false;
    private bool $done = false;

    public function __construct(string $function) {
        $this->function = $function;
    }

    public function Reset(): void {
        $this->done = false;
        $this->result = false;
    }

    public function Run(): bool {
        $this->done = true;
        $this->result = false;
        if (!function_exists($this->function)) {
            echo "[WARN] function {$this->function} is not defined." . PHP_EOL;
            return false;
        }
        $failedBefore = Assert::Failed();
        try {
            $functionName = $this->function;
            $passed = $functionName();
            $this->result = (bool) $passed && Assert::Failed() === $failedBefore;
        }
        catch(\Throwable $e) {
            echo "[WARN] {$this->function}: " . $e::class . ': ' . $e->getMessage()
                . " ({$e->getFile()}:{$e->getLine()})" . PHP_EOL;
            return false;
        }
        if (!$this->result) {
            echo "[WARN] test {$this->function} failed." . PHP_EOL;
        }
        return $this->result;
    }

    public function IsPassed(): bool {
        return $this->result;
    }
    
    public function IsInvoked(): bool {
        return $this->done;
    }
}
