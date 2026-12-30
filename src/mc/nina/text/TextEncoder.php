<?php
declare(strict_types=1);

namespace mc\nina\text;

use mc\nina\vector\SparseVector;

interface TextEncoder
{
    public function encode(string $text): SparseVector;

    public function toArray(): array;
}
