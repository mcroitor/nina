<?php
declare(strict_types=1);

use NinaImage\Codec;
use function NinaImage\{check, pgmFiles, readPgm, squaredError};

require_once __DIR__ . '/../examples/image_compression/metrics.php';

// Run once per seed and mode in a separate process. Results go to a private directory.
if ($argc !== 4 || !in_array($argv[3], ['on', 'off'], true) || !in_array($argv[2], ['97', '42', '43', '44'], true)) {
    fwrite(STDERR, "php benchmarks/image-bias.php ROOT 97|42|43|44 on|off\n");
    exit(2);
}
[, $root, $seed, $mode] = $argv;
$base = "$root/$seed-$mode";
$data = "$root/data";
$manifest = json_decode(file_get_contents("$data/manifest.json"), true, 16, JSON_THROW_ON_ERROR);
check($manifest['dataset'] === 'rebalanced' && in_array($manifest['seed'], [97, 42], true),
    'Expected rebalanced data with seed 97 or historical seed 42');
$model = "$base.nina";
foreach (['.json', '.nina', '.history.json', '.log'] as $extension) {
    check(!file_exists($base . $extension) && !is_link($base . $extension), "Occupied: $base$extension");
}
$command = [PHP_BINARY, '-d', 'opcache.enable_cli=1', '-d', 'opcache.jit=tracing', '-d', 'opcache.jit_buffer_size=64M',
    __DIR__ . '/../examples/image_compression/train.php', "--data=$data", "--model=$model", '--profile=wide-24',
    "--seed=$seed", '--epochs=100', '--batch=16', '--rate=0.001'];
if ($mode === 'on') {
    $command[] = '--bias';
}
$start = hrtime(true);
$process = proc_open($command, [1 => ['file', "$base.log", 'x']], $pipes);
check(is_resource($process) && proc_close($process) === 0, 'Training failed');
$seconds = (hrtime(true) - $start) / 1e9;
$history = json_decode(file_get_contents("$base.history.json"), true, 32, JSON_THROW_ON_ERROR);
$values = array_column($history['epochs'], 'validation_mse');
$codec = Codec::load($model);
check(count($values) === 100 && $history['best_epoch'] === array_search(min($values), $values) + 1
    && $history['parameters']['bias'] === ($mode === 'on') && $history['blocks'] === 12288
    && hash_file('sha256', $model) === $history['model_sha256'], 'History mismatch');
$json = $codec->network->Json();
check(file_put_contents("$base.json", $json) === strlen($json), 'JSON export');
$other = Codec::load("$base.json");
$known = [];
foreach (pgmFiles("$data/train") as $path) {
    [$w, $h, $pixels] = readPgm($path);
    foreach (tiles($pixels) as $tile) {
        $known[$tile] = true;
    }
}

function tiles(string $pixels): Generator
{
    for ($y = 0; $y < 32; $y += 8) {
        for ($x = 0; $x < 32; $x += 8) {
            $tile = '';
            for ($j = 0; $j < 8; ++$j) {
                $tile .= substr($pixels, 32 * ($y + $j) + $x, 8);
            }
            yield $tile;
        }
    }
}

$stats = [];
foreach (['validation', 'test'] as $split) {
    foreach (pgmFiles("$data/$split") as $path) {
        [$w, $h, $pixels] = readPgm($path);
        $file = $codec->encode($w, $h, $pixels);
        $second = $other->encode($w, $h, $pixels);
        $decoded = $codec->decode($file);
        check(strlen($file) === 432 && substr($file, 48) === substr($second, 48)
            && $decoded === $other->decode($second), 'Format mismatch');
        $restored = iterator_to_array(tiles($decoded[2]));
        foreach (tiles($pixels) as $i => $tile) {
            $kind = strlen(count_chars($tile, 3)) === 1 ? 'solid' : 'nonuniform';
            foreach ($split === 'test' ? ['test', $kind] : ['validation'] as $key) {
                $stats[$key] ??= ['blocks' => 0, 'matches' => 0, 'sse' => 0];
                ++$stats[$key]['blocks'];
                $stats[$key]['matches'] += (int)isset($known[$tile]);
                $stats[$key]['sse'] += squaredError($tile, $restored[$i]);
            }
        }
    }
}
foreach ($stats as &$group) {
    $group += NinaImage\quality($group['sse'], 64 * $group['blocks']);
}
unset($group);
check($stats['validation']['mse'] == min($values) && $stats['validation']['mse'] == $history['best_validation_mse'], 'Best validation');
$result = compact('seed', 'mode', 'seconds', 'stats') + ['data_seed' => $manifest['seed'], 'peak_bytes' => $history['peak_php_bytes'],
    'nina_bytes' => filesize($model), 'json_bytes' => strlen($json), 'nimg_bytes' => strlen($file),
    'best_epoch' => $history['best_epoch'], 'sha256' => $history['model_sha256']];
echo json_encode($result, JSON_THROW_ON_ERROR), "\n";
