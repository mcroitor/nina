<?php
declare(strict_types=1);

namespace mc\nina\initializer;

class HeInitializer extends FanInitializer
{
    public function getName(): string
    {
        return $this->uniform ? 'he_uniform' : 'he_normal';
    }

    protected function denominator(int $in, int $out): int
    {
        return $in;
    }
}
