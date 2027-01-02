<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\text\{HashingEncoder, TextEncoder};
use mc\nina\vector\SparseVector;

/** Research-only concatenation of separately normalized, disjoint hash spaces. */
final readonly class CombinedEncoder implements TextEncoder
{
    private array $encoders;

    /** @param array<int,int> $widths n => number of buckets */
    public function __construct(private array $widths)
    {
        if (!$widths) {
            throw new \InvalidArgumentException('Expected at least one n-gram size');
        }
        $encoders = [];
        foreach ($widths as $n => $width) {
            $encoders[] = new HashingEncoder($width, $n, 'l2');
        }
        $this->encoders = $encoders;
    }

    public function encode(string $text): SparseVector
    {
        $offset = $active = 0;
        $values = [];
        foreach ($this->encoders as $encoder) {
            $block = $encoder->encode($text);
            if ($block->nnz()) {
                ++$active;
                foreach ($block->entries() as $index => $value) {
                    $values[$offset + $index] = $value;
                }
            }
            $offset += $block->dimension();
        }
        if ($active > 1) {
            $scale = 1 / sqrt($active);
            foreach ($values as $index => $value) {
                $values[$index] = (int) round($value * $scale);
            }
        }
        return new SparseVector($offset, $values);
    }

    public function toArray(): array
    {
        return ['type' => 'combined-byte-ngram-v1', 'dimension' => array_sum($this->widths),
            'widths' => $this->widths, 'normalization' => 'l2-blocks-then-l2'];
    }
}
