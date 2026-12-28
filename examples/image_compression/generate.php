<?php
declare(strict_types=1);

namespace NinaImage;

require_once __DIR__ . '/image.php';

function pattern(int $kind): string
{
    $a = mt_rand(0, 100);
    $b = mt_rand(150, 255);
    $period = mt_rand(3, 10);
    $dx = mt_rand(1, 15);
    $dy = mt_rand(1, 15);
    $transpose = mt_rand(0, 1);
    $pixels = '';
    for ($row = 0; $row < 32; ++$row) {
        for ($col = 0; $col < 32; ++$col) {
            [$x, $y] = $transpose ? [$row, $col] : [$col, $row];
            $stripe = intdiv($x + $dx, $period) % 2;
            $rect = $x >= $dx && $x < $dx + 14 && $y >= $dy && $y < $dy + 14;
            $t = match ($kind) {
                0 => ($x + $y * $dy / 15) / (31 * (1 + $dy / 15)),
                1 => $stripe,
                2 => (int)$rect,
                3 => intdiv($x + $y + $dy, $period) % 2,
                4 => ($stripe + $y / 31 + (int)$rect) / 3,
            };
            $pixels .= chr((int)round($a + ($b - $a) * $t));
        }
    }
    return $pixels;
}

const DEMO_COUNTS = ['train' => 32, 'validation' => 8, 'test' => 8];
const EXPANDED_COUNTS = ['train' => 256, 'validation' => 32, 'test' => 32];
const EXTRA_COUNTS = ['solid' => 256, 'shape' => 64, 'gradient' => 64, 'stripe' => 64, 'checker' => 64];
const REBALANCED_COUNTS = ['solid' => 32, 'shape' => 64, 'gradient' => 64, 'stripe' => 64, 'checker' => 32];

/** Deterministic edge cases. Do not advance the PRNG used by the original splits. */
function edgePattern(string $kind, int $index, int $shift = 0): string
{
    if ($kind === 'solid') {
        return str_repeat(chr($index), 1024);
    }
    $width = 2 + $index % 8;
    $variant = intdiv($index, 8);
    $pixels = '';
    for ($row = 0; $row < 32; ++$row) {
        $y = ($row + intdiv($shift, 32)) % 32;
        for ($col = 0; $col < 32; ++$col) {
            $x = ($col + $shift) % 32;
            $u = ($variant & 1) ? 31 - $x : $x;
            $v = ($variant & 2) ? 31 - $y : $y;
            $value = match ($kind) {
                'shape' => 255 * (int)($index % 2 === 0
                    ? ($u - 10) ** 2 + ($v - 11) ** 2 <= $width ** 2
                    : max(abs($u - 10), abs($v - 11)) <= $width),
                'gradient' => (int)round(255 * (17 * $u + $width * $v) / (31 * (17 + $width))),
                'stripe' => 255 * (intdiv(match ($variant % 4) {
                    0 => $x, 1 => $y, 2 => $x + $y, 3 => $x + 31 - $y,
                }, $width) % 2),
                'checker' => 255 * ((intdiv($x + ($variant & 1), $width)
                    + intdiv($y + (($variant >> 1) & 1), $width)) % 2),
            };
            if ($kind === 'gradient' && ($variant & 4)) {
                $value = (int)round($value * $value / 255);
            } elseif ($variant & 4) {
                $value = 255 - $value;
            }
            $pixels .= chr($value);
        }
    }
    return $pixels;
}

function nextPattern(int $index, array &$seen): string
{
    do {
        $pixels = pattern($index % 5);
    } while (isset($seen[$pixels]));
    $seen[$pixels] = true;
    return $pixels;
}

command('Генерация PGM: 32/8/8, --expanded 256/32/32, --augmented или --rebalanced 768/32/32 + 32 holdout',
    ['out' => null, 'seed' => 97, 'expanded' => false, 'augmented' => false, 'rebalanced' => false, 'force' => false],
    function (array $args): void {
        mt_srand($args['seed'], MT_RAND_MT19937);
        $dir = $args['out'];
        $manifest = ['seed' => $args['seed'], 'files' => []];
        $files = $seen = [];
        $counts = DEMO_COUNTS;
        $rebalanced = $args['rebalanced'];
        $large = $args['augmented'] || $rebalanced;
        if ($args['expanded'] || $large) {
            $mode = $rebalanced ? 'rebalanced' : ($large ? 'augmented' : 'expanded');
            if (is_file("$dir/manifest.json")) {
                $previous = json_decode(readFileLimited("$dir/manifest.json", 65536), true, 8, JSON_THROW_ON_ERROR);
                check(($previous['dataset'] ?? null) === $mode, "Для --$mode укажите отдельный каталог");
            }
            // Reserve the exact legacy sequence, including any duplicate retries.
            foreach (DEMO_COUNTS as $count) {
                for ($i = 0; $i < $count; ++$i) {
                    nextPattern($i, $seen);
                }
            }
            $counts = EXPANDED_COUNTS;
            $manifest['dataset'] = $mode;
            if ($large) {
                $counts['holdout'] = 32;
            }
        }
        foreach ($counts as $split => $count) {
            check(!is_link("$dir/$split"), "Каталог-ссылка: $split");
            for ($i = 0; $i < $count; ++$i) {
                $name = $split === 'test' && $i === 0 ? 'demo.pgm' : sprintf('%02d.pgm', $i);
                $pixels = nextPattern($i, $seen);
                $manifest['files'][$split][] = $name;
                $files["$dir/$split/$name"] = pgm(32, 32, $pixels);
            }
        }
        if ($large) {
            $manifest['extra_train'] = $rebalanced ? REBALANCED_COUNTS : EXTRA_COUNTS;
            foreach ($manifest['extra_train'] as $kind => $count) {
                for ($i = 0; $i < $count; ++$i) {
                    $index = $kind === 'solid' ? (int)round(255 * $i / ($count - 1)) : $i;
                    // Preserve the palette if a random image matches a fixed pattern.
                    $shift = 0;
                    do {
                        $pixels = edgePattern($kind, $index, $shift++);
                    } while (isset($seen[$pixels]) && $shift < 1024 && $kind !== 'solid');
                    check(!isset($seen[$pixels]), "Повторный растр: $kind/$i");
                    $seen[$pixels] = true;
                    $name = sprintf('%s-%03d.pgm', $kind, $index);
                    $manifest['files']['train'][] = $name;
                    $files["$dir/train/$name"] = pgm(32, 32, $pixels);
                }
            }
        }
        // Continue the original sequence only after reserving all evaluation images and fixed patterns.
        if ($rebalanced) {
            $manifest['extra_train']['pattern'] = 256;
            for ($i = 256; $i < 512; ++$i) {
                $name = "$i.pgm";
                $manifest['files']['train'][] = $name;
                $files["$dir/train/$name"] = pgm(32, 32, nextPattern($i, $seen));
            }
        }
        foreach ($manifest['files'] as $split => $names) {
            if (is_dir("$dir/$split")) {
                foreach (new \FilesystemIterator("$dir/$split") as $item) {
                    if (strtolower($item->getExtension()) === 'pgm') {
                        check(in_array($item->getFilename(), $names, true),
                            "Лишний PGM в $split: " . $item->getFilename());
                    }
                }
            }
        }
        $files["$dir/manifest.json"] = jsonText($manifest);
        publish($files, [], $args['force']);
        echo (count($files) - 1) . " PGM: $dir/manifest.json\n";
    });
