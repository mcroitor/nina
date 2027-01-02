<?php
declare(strict_types=1);

namespace mc\nina\text;

use InvalidArgumentException;
use mc\nina\vector\SparseVector;

final readonly class HashingEncoder implements TextEncoder
{
    private const FORMAT = [
        'type' => 'hashing',
        'version' => 'byte-ngram-v2',
        'unit' => 'byte',
        'hash' => 'crc32-low-bits',
    ];

    private NGramEncoder $grams;

    public function __construct(
        private int $dimension = 4096,
        private int $n = 3,
        private string $normalization = 'l2'
    ) {
        if ($dimension < 2 || $dimension > (1 << 24) || ($dimension & ($dimension - 1)) !== 0) {
            throw new InvalidArgumentException('dimension must be a power of two between 2 and 16777216');
        }
        if (!in_array($normalization, ['none', 'l2'], true)) {
            throw new InvalidArgumentException('normalization must be none or l2');
        }
        $this->grams = new NGramEncoder($n);
    }

    public function encode(string $text): SparseVector
    {
        $mask = $this->dimension - 1;
        $counts = [];
        foreach ($this->grams->grams($text) as $gram) {
            $index = crc32($gram) & $mask;
            $counts[$index] = ($counts[$index] ?? 0) + 1;
        }

        // Normalize after merging repetitions and collisions in the same bucket.
        if ($counts && $this->normalization === 'l2') {
            $squares = 0.0;
            foreach ($counts as $count) {
                $squares += $count * $count;
            }
            $norm = sqrt($squares);
            foreach ($counts as $index => $count) {
                $counts[$index] = \mc\byte(\mc\MAX_WEIGHT * $count / $norm);
            }
        } else {
            foreach ($counts as $index => $count) {
                $counts[$index] = \mc\byte($count);
            }
        }
        return new SparseVector($this->dimension, $counts);
    }

    public function toArray(): array
    {
        return self::FORMAT + [
            'n' => $this->n,
            'dimension' => $this->dimension,
            'normalization' => $this->normalization,
        ];
    }

    public static function fromArray(array $config): self
    {
        foreach (self::FORMAT as $key => $expected) {
            if (($config[$key] ?? null) !== $expected) {
                throw new InvalidArgumentException("Missing or unsupported encoder field: $key");
            }
        }
        if (count($config) !== count(self::FORMAT) + 3
            || !is_int($config['dimension'] ?? null)
            || !is_int($config['n'] ?? null)
            || !is_string($config['normalization'] ?? null)) {
            throw new InvalidArgumentException('Expected only the format fields, integer dimension and n, and string normalization');
        }
        return new self($config['dimension'], $config['n'], $config['normalization']);
    }
}
