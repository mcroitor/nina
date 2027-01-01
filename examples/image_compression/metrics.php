<?php
declare(strict_types=1);

namespace NinaImage;

require_once __DIR__ . '/codec.php';

function squaredError(string $original, string $decoded): int
{
    check(strlen($original) === strlen($decoded), 'Разные размеры растров');
    $sum = 0;
    for ($i = 0; $i < strlen($original); ++$i) {
        $sum += (ord($original[$i]) - ord($decoded[$i])) ** 2;
    }
    return $sum;
}

function quality(int $sum, int $pixels): array
{
    $mse = $sum / $pixels;
    return [
        'sse' => $sum, 'mse' => $mse,
        'psnr_db' => $sum === 0 ? null : 10 * log10(255 ** 2 / $mse),
        'exact' => $sum === 0,
    ];
}

function ratios(array $bytes, int $modelBytes): array
{
    return [
        'raster_to_container' => $bytes['raster'] / $bytes['container'],
        'raster_to_container_and_model' => $bytes['raster'] / ($bytes['container'] + $modelBytes),
        'pgm_to_container' => $bytes['pgm'] / $bytes['container'],
    ];
}

function referenceBlocks(Codec $codec, array $image, bool $mean): \Generator
{
    [$w, $h, $pixels] = $image;
    foreach (blocks($w, $h, $pixels, $codec->b) as $block) {
        if ($mean) {
            $sum = 0;
            foreach ($block as $v) {
                $sum += $v;
            }
            yield array_fill(0, count($block), \mc\rounded_div($sum, count($block)));
        } else {
            yield $codec->decodeBlock($codec->encodeBlock($block));
        }
    }
}

function evaluateFile(Codec $codec, string $path): array
{
    $image = readPgm($path);
    [$w, $h, $pixels] = $image;
    $sums = [];
    foreach (['mean', 'float'] as $method) {
        $decoded = assemble($w, $h, $codec->b, referenceBlocks($codec, $image, $method === 'mean'));
        $sums[$method] = squaredError($pixels, $decoded);
        unset($decoded);
    }

    $stream = tmpfile();
    check($stream !== false, 'Не создать временный контейнер');
    try {
        $start = hrtime(true);
        $file = $codec->encode(...$image);
        $length = strlen($file);
        check(fwrite($stream, $file) === $length && fflush($stream), 'Ошибка записи контейнера');
        $encoded = hrtime(true) - $start;
        unset($file);
        check(rewind($stream), 'Ошибка перемотки контейнера');
        $start = hrtime(true);
        $file = stream_get_contents($stream);
        check($file !== false && strlen($file) === $length, 'Ошибка чтения контейнера');
        [, , $restored] = $codec->decode($file);
        $decoded = hrtime(true) - $start;
    } finally {
        fclose($stream);
    }
    $sums['nina'] = squaredError($pixels, $restored);
    $bytes = ['pgm' => filesize($path), 'raster' => $w * $h, 'payload' => $length - 48, 'container' => $length];
    return [
        'file' => basename($path), 'width' => $w, 'height' => $h,
        'bytes' => $bytes, 'ratios' => ratios($bytes, $codec->modelBytes),
        'quality' => array_map(fn($sum) => quality($sum, $w * $h), $sums),
        'encode_ns' => $encoded, 'decode_ns' => $decoded,
    ];
}

function summary(array $rows, int $modelBytes): array
{
    $bytes = $sums = [];
    foreach ($rows as $row) {
        foreach ($row['bytes'] as $key => $amount) {
            $bytes[$key] = ($bytes[$key] ?? 0) + $amount;
        }
        foreach ($row['quality'] as $method => $metrics) {
            $sums[$method] = ($sums[$method] ?? 0) + $metrics['sse'];
        }
    }
    return [
        'file' => 'TOTAL', 'bytes' => $bytes, 'ratios' => ratios($bytes, $modelBytes),
        'quality' => array_map(fn($sum) => quality($sum, $bytes['raster']), $sums),
        'encode_ns' => array_sum(array_column($rows, 'encode_ns')),
        'decode_ns' => array_sum(array_column($rows, 'decode_ns')),
    ];
}
