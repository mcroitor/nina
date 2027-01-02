<?php
declare(strict_types=1);

namespace mc\nina\initializer;

/** Optional initializer for signed cells. Both methods return stored bytes. */
interface SignedInitializer extends Initializer
{
    public function initializeSigned(int $size, int $fanIn, int $fanOut): array;
}
