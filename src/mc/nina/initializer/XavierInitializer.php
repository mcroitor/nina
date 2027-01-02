<?php
declare(strict_types=1);

namespace mc\nina\initializer;

class XavierInitializer extends FanInitializer
{
    public function getName(): string
    {
        return $this->uniform ? 'xavier_uniform' : 'xavier_normal';
    }

    protected function denominator(int $in, int $out): int
    {
        return $in > PHP_INT_MAX - $out ? PHP_INT_MAX : $in + $out;
    }
}
