<?php
declare(strict_types=1);

function hexColor(int $red, int $green, int $blue): string
{
    return sprintf('#%02x%02x%02x', $red, $green, $blue);
}
