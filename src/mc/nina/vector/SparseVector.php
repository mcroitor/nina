<?php
declare(strict_types=1);

namespace mc\nina\vector;

use InvalidArgumentException;

final readonly class SparseVector
{
    /** @var array<int,int> Input bytes or signed gradient coordinates, in index order. */
    private array $entries;

    public function __construct(private int $dimension, array $values, private bool $gradient = false)
    {
        if ($dimension < 1) {
            throw new InvalidArgumentException('Dimension must be positive');
        }
        $entries = [];
        foreach ($values as $index => $value) {
            if (!is_int($index) || $index < 0 || $index >= $dimension) {
                throw new InvalidArgumentException("Invalid index for dimension $dimension: $index");
            }
            if ((!is_int($value) && !is_float($value)) || !is_finite($value)) {
                throw new InvalidArgumentException("Expected a finite number at index $index");
            }
            if (!$gradient && !\mc\is_byte($value)) {
                throw new InvalidArgumentException("Expected a whole number in [0,255] at index $index");
            }
            $value = $gradient ? \mc\gradient($value) : (int) $value;
            if ($value !== 0) {
                $entries[$index] = $value;
            }
        }
        ksort($entries, SORT_NUMERIC);
        $this->entries = $entries;
    }

    public function dimension(): int
    {
        return $this->dimension;
    }

    public function nnz(): int
    {
        return count($this->entries);
    }

    public function entries(): array
    {
        return $this->entries;
    }

    /** @internal Signed gradient coordinates must never bypass byte conversion. */
    public function inputEntries(): array
    {
        if ($this->gradient) {
            throw new InvalidArgumentException('A gradient vector cannot be used as input');
        }
        return $this->entries;
    }

    public static function fromDense(array $values): self
    {
        if (!$values || !array_is_list($values)) {
            throw new InvalidArgumentException('Expected a non-empty dense list');
        }
        return new self(count($values), $values);
    }

    public function toDense(): array
    {
        $dense = array_fill(0, $this->dimension, 0);
        foreach ($this->entries as $index => $value) {
            $dense[$index] = $value;
        }
        return $dense;
    }
}
