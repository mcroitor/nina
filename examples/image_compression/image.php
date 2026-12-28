<?php
declare(strict_types=1);

namespace NinaImage;

require_once __DIR__ . '/common.php';

const MAX_PIXELS = 16_000_000;

function dimensions(int $w, int $h): void
{
    check($w > 0 && $h > 0 && $w <= intdiv(MAX_PIXELS, $h), 'Недопустимый размер изображения');
}

/** Rasters are byte strings, never PHP arrays of all pixels. */
function readPgm(string $path): array
{
    check(is_file($path), "Файл не найден: $path");
    $file = @file_get_contents($path, false, null, 0, 65536);
    check($file !== false, "Ошибка чтения: $path");
    $offset = 0;
    $tokens = [];
    for ($i = 0; $i < 4; ++$i) {
        if ($i > 0) {
            while (true) {
                $offset += strspn($file, " \t\r\n\v\f", $offset);
                if (($file[$offset] ?? '') !== '#') {
                    break;
                }
                $offset += strcspn($file, "\r\n", $offset);
            }
        }
        $length = strcspn($file, " \t\r\n\v\f#", $offset);
        check($length > 0 && $length <= 10 && $offset + $length < 65536, 'Ошибка заголовка PGM');
        $tokens[] = substr($file, $offset, $length);
        $offset += $length;
    }
    [$magic, $width, $height, $max] = $tokens;
    check($magic === 'P5' && $max === '255' && preg_match('/^\d+$/D', $width) &&
        preg_match('/^\d+$/D', $height), 'Ожидается PGM P5 с Maxval 255');
    $w = (int)$width;
    $h = (int)$height;
    dimensions($w, $h);
    check(isset($file[$offset]) && str_contains(" \t\r\n\v\f", $file[$offset]), 'Нет разделителя PGM');
    ++$offset; // The next byte can be whitespace or '#'.
    check(filesize($path) - $offset === $w * $h, 'Неверная длина растра PGM');
    $pixels = strlen($file) === $offset + $w * $h ? substr($file, $offset)
        : @file_get_contents($path, false, null, $offset, $w * $h + 1);
    check($pixels !== false && strlen($pixels) === $w * $h, "Ошибка чтения растра: $path");
    return [$w, $h, $pixels];
}

function pgm(int $w, int $h, string $pixels): string
{
    dimensions($w, $h);
    check(strlen($pixels) === $w * $h, 'Неверная длина растра');
    return "P5\n$w $h\n255\n" . $pixels;
}

function blocks(int $w, int $h, string $pixels, int $b): \Generator
{
    for ($y = 0; $y < $h; $y += $b) {
        for ($x = 0; $x < $w; $x += $b) {
            $block = [];
            for ($j = 0; $j < $b; ++$j) {
                $row = min($h - 1, $y + $j) * $w;
                for ($i = 0; $i < $b; ++$i) {
                    $block[] = ord($pixels[$row + min($w - 1, $x + $i)]) / 255.0;
                }
            }
            yield $block;
        }
    }
}

function quantize(float $v): int
{
    check(is_finite($v), 'Неконечное значение');
    return (int)round(255 * max(0, min(1, $v)), 0, PHP_ROUND_HALF_UP);
}

function assemble(int $w, int $h, int $b, iterable $blocks): string
{
    dimensions($w, $h);
    $pixels = str_repeat("\0", $w * $h);
    $x = $y = 0;
    foreach ($blocks as $block) {
        check($y < $h && count($block) === $b * $b, 'Некорректный блок');
        foreach ($block as $i => $v) {
            $px = $x + $i % $b;
            $py = $y + intdiv($i, $b);
            $byte = chr(quantize($v));
            if ($px < $w && $py < $h) {
                $pixels[$py * $w + $px] = $byte;
            }
        }
        $x += $b;
        if ($x >= $w) {
            $x = 0;
            $y += $b;
        }
    }
    check($y >= $h, 'Недостаточно блоков');
    return $pixels;
}
