<?php
declare(strict_types=1);

/** Independent occupancy bits for X and O. */
function boardBits(array $board): array
{
    $bits = [];
    foreach ($board as $mark) {
        $bits[] = (int) ($mark === 'X' || $mark === 1);
        $bits[] = (int) ($mark === 'O' || $mark === 2);
    }
    return $bits;
}
