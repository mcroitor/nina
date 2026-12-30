<?php
declare(strict_types=1);

function parcelCost(int $grams): int
{
    $boxes = (int)ceil($grams / 500);
    return 120 + 35 * $boxes;
}
