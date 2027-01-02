<?php

namespace mc\unit;

class Assert {
    private static $total_asserts = 0;
    private static $failed_asserts = 0;

    public static function Reset(): void {
        Assert::$failed_asserts = 0;
        Assert::$total_asserts = 0;
    }

    public static function Total(): int {
        return Assert::$total_asserts;
    }

    public static function Passed(): int {
        return Assert::Total() - Assert::Failed();
    }

    public static function Failed(): int {
        return Assert::$failed_asserts;
    }

    public static function True(bool $expression, string $pass = "PASS", string $fail = "FAIL"): bool {
        ++ Assert::$total_asserts;
        if($expression) {
            echo "[INFO] {$pass}" . PHP_EOL;
        }
        else {
            ++ Assert::$failed_asserts;
            echo "[WARN] {$fail}" . PHP_EOL;
        }
        return $expression;
    }

    public static function Equal($left, $right): bool {
        return Assert::True(
            $left == $right, 
            "PASS", 
            "FAIL, '" . Assert::dump($left) . "' != '" . Assert::dump($right) . "'");
    }

    public static function StrongEqual($left, $right): bool {
        return Assert::True(
            $left === $right, 
            "PASS", 
            "FAIL, '" . Assert::dump($left) . "' !== '" . Assert::dump($right) . "'");
    }

    public static function IsNull($param): bool {
        return Assert::True(
            $param === null,
            "PASS", 
            "FAIL, " . var_export($param, true) . " !== null");
    }
    public static function IsEmpty($param): bool {
        return Assert::True(
            empty($param), 
            "PASS", 
            "FAIL, '" . Assert::dump($param) . "' is not empty");
    }

    public static function Less($left, $right): bool {
        return Assert::True(
            $left < $right, 
            "PASS", 
            "FAIL, '" . Assert::dump($left) . "' is not less than '" . Assert::dump($right) . "'");
    }

    public static function LessOrEqual($left, $right): bool {
        return Assert::True(
            $left <= $right, 
            "PASS", 
            "FAIL, '" . Assert::dump($left) . "' is not less or equal to '" . Assert::dump($right) . "'");
    }

    public static function NotEqual($left, $right): bool {
        return Assert::True(
            $left != $right, 
            "PASS", 
            "FAIL, '" . Assert::dump($left) . "' == '" . Assert::dump($right) . "'");
    }

    private static function dump($var): string {
        if (is_array($var) || is_object($var)) {
            return json_encode($var, JSON_PRETTY_PRINT);
        }
        return (string) $var;
    }
}
