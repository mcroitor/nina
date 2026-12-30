<?php
declare(strict_types=1);

namespace mc\nina\text;

use InvalidArgumentException;

/** Overlapping windows of raw bytes, including NUL and incomplete UTF-8. */
final readonly class NGramEncoder
{
    public function __construct(private int $n = 3)
    {
        if ($n < 1 || $n > 8) {
            throw new InvalidArgumentException('n must be between 1 and 8 bytes');
        }
    }

    /** @return iterable<int,string> Byte offset => n-gram */
    public function grams(string $text): iterable
    {
        $last = strlen($text) - $this->n;
        for ($i = 0; $i <= $last; ++$i) {
            yield $i => substr($text, $i, $this->n);
        }
    }
}
