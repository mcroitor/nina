<?php
declare(strict_types=1);

namespace NinaBench;

use mc\nina\{Cell, Layer, Network};
use mc\nina\serialization\{BinaryModelSerializer, ModelFile};
use NinaImage\Codec;

require_once __DIR__ . '/metrics.php';

function ensure(bool $ok, string $message): void
{
    if (!$ok) {
        throw new \RuntimeException($message);
    }
}

function sample(callable $operation, mixed &$result): array
{
    memory_reset_peak_usage();
    $start = memory_get_usage();
    $t = hrtime(true);
    $result = $operation();
    $ns = hrtime(true) - $t;
    $peak = memory_get_peak_usage();
    return [$ns, $peak, $peak - $start];
}

function fingerprint(Network $net, int $width, int &$size): string
{
    $hash = hash_init('sha256');
    $size = 20 + strlen($net->GetName());
    hash_update($hash, $net->GetName());
    for ($i = 0; $i < $net->GetNrLayers(); ++$i) {
        $layer = $net->GetLayer($i);
        $size += 8 + strlen($layer->GetName());
        hash_update($hash, serialize([$layer->GetName(), $layer->GetSize()]));
        for ($j = 0; $j < $layer->GetSize(); ++$j) {
            $cell = $layer->GetCell($j);
            $size += 10 + strlen($cell->GetName()) + (defined('mc\MAX_WEIGHT') ? 1 : 8) * ($cell->GetSize() + (int) ($cell->getBias() !== null));
            hash_update($hash, serialize([$cell->getBias(), $cell->shift ?? 0, $cell->signed ?? false]));
            hash_update($hash, serialize([$cell->GetName(), $cell->GetActivationFunction()::class, $cell->GetSize()]));
            hash_update($hash, pack('e*', ...$cell->GetDna()));
        }
    }
    // Exercise bias, nonzero inputs and individual coordinates even with byte quantization.
    $probe = array_fill(0, $width, 0);
    hash_update($hash, pack('e*', ...$net->Calculate($probe)));
    $probe[0] = 3;
    hash_update($hash, pack('e*', ...$net->Calculate($probe)));
    for ($i = 0; $i < $width; ++$i) {
        $probe[$i] = ($i * 37 + 1) % 256;
    }
    hash_update($hash, pack('e*', ...$net->Calculate($probe)));
    return hash_final($hash);
}

function worker(string $root, string $variant, string $profile, string $seed = '97'): array
{
    require_once $root . '/examples/image_compression/codec.php';
    if ($profile === 'dense') {
        mt_srand((int)$seed);
        $layers = [];
        for ($i = 0; $i < 3; ++$i) {
            $cells = [];
            for ($j = 0; $j < 256; ++$j) {
                $dna = [];
                for ($k = 0; $k < 256; ++$k) {
                    $dna[] = mt_rand(0, 255);
                }
                $cells[] = new Cell("C$j", $dna);
            }
            $layers[] = new Layer("L$i", $cells);
        }
        $net = new Network('dense', $layers);
        unset($cells, $layers, $dna);
    } else {
        $net = \NinaImage\buildNetwork($profile, (int)$seed);
    }
    $width = $profile === 'tiny' ? 64 : 256;
    $expected = 0;
    $fingerprint = fingerprint($net, $width, $expected);
    $binary = $variant === 'nina' ? new BinaryModelSerializer() : null;
    $path = $binary ? 'model.nina' : 'model.json';
    // Use the identical publication policy for both JSON implementations.
    require_once __DIR__ . '/../src/mc/nina/serialization/ModelFile.php';
    $save = sample(static function () use ($binary, $net, $path) {
        if ($binary) {
            $binary->save($net, $path, true);
        } else {
            ModelFile::write($path, true, static function ($stream) use ($net) {
                $json = $net->Json();
                ensure(fwrite($stream, $json) === strlen($json), 'write');
            });
        }
    }, $unused);
    unset($net);
    clearstatcache();
    $bytes = filesize($path);
    ensure(!$binary || $bytes === $expected, 'NINA size');
    $load = sample(static fn() => $binary ? $binary->load($path) : Network::Load(file_get_contents($path)), $copy);
    ensure(fingerprint($copy, $width, $expected) === $fingerprint, 'Round trip');
    unset($copy);
    $result = compact('fingerprint', 'bytes', 'save', 'load');
    if ($profile !== 'dense') {
        $codec = Codec::load($path);
        $pixels = str_repeat("\x11\xaa", 512);
        $result['series8'] = sample(static function () use ($codec, $pixels) {
            for ($i = 0; $i < 8; ++$i) {
                $container = $codec->encode(32, 32, $pixels);
                $image = $codec->decode($container);
            }
            return hash('sha256', substr($container, 48) . $image[2]);
        }, $result['pixels']);
    }
    return $result;
}

function process(array $args): string
{
    $child = proc_open([PHP_BINARY, '-n', ...$args], [1 => ['pipe', 'w']], $pipes);
    $out = stream_get_contents($pipes[1]);
    fclose($pipes[1]);
    ensure(proc_close($child) === 0, 'Worker failed: ' . $out);
    return $out;
}

if (realpath($_SERVER['SCRIPT_FILENAME']) !== __FILE__) {
    return;
}
if (($argv[1] ?? '') === 'worker') {
    echo json_encode(worker(...array_slice($argv, 2)), JSON_THROW_ON_ERROR);
    exit;
}
if (PHP_VERSION_ID < 80300 || !in_array($argc, [2, 3], true) || !is_dir($argv[1])
    || !preg_match('/^--seed=([0-9]{1,9})$/D', $argv[2] ?? '--seed=97', $match)) {
    fwrite(STDERR, "PHP 8.3+: php -n benchmarks/serialization.php BASELINE_DIR [--seed=97] > measurements.json\n");
    exit(2);
}
$seed = $match[1];
$roots = ['base' => realpath($argv[1]), 'json' => dirname(__DIR__), 'nina' => dirname(__DIR__)];
$cwd = getcwd();
$dir = sys_get_temp_dir() . '/nina-bench-' . bin2hex(random_bytes(10));
ensure(mkdir($dir, 0700) && chdir($dir), 'Temporary directory');
try {
    file_put_contents('input.pgm', "P5\n32 32\n255\n" . str_repeat("\x11\xaa", 512));
    file_put_contents('peak.php', <<<'PHP'
<?php
$initial = memory_get_usage();
register_shutdown_function(static function () use ($initial) {
    $peak = memory_get_peak_usage();
    file_put_contents('peak.json', json_encode([$peak, $peak - $initial]));
});
PHP);
    $rows = $summaries = [];
    foreach (['tiny', 'deep', 'dense'] as $profile) {
        $reference = [];
        $series = [];
        // Warm-up, five A/A controls, five interleaved triples in alternating order.
        for ($round = -5; $round <= 5; ++$round) {
            $order = $round <= 0 ? ['base', 'base'] : ['base', 'json', 'nina'];
            if ($round === -5) {
                $order = array_keys($roots);
            } elseif ($round % 2 === 0) {
                $order = array_reverse($order);
            }
            foreach ($order as $variant) {
                $root = $roots[$variant];
                $row = json_decode(process([__FILE__, 'worker', $root, $variant, $profile, $seed]), true, 8, JSON_THROW_ON_ERROR);
                if ($profile !== 'dense') {
                    $path = $variant === 'nina' ? 'model.nina' : 'model.json';
                    $t = hrtime(true);
                    process(['-d', 'auto_prepend_file=peak.php', "$root/examples/image_compression/encode.php", "--model=$path",
                        '--input=input.pgm', '--output=cold.img']);
                    $row['cold'] = [hrtime(true) - $t, ...json_decode(file_get_contents('peak.json'), true)];
                    unlink('peak.json');
                    $row['code'] = hash('sha256', substr(file_get_contents('cold.img'), 48));
                    unlink('cold.img');
                }
                $signature = [$row['fingerprint'], $row['pixels'] ?? null, $row['code'] ?? null];
                $reference[$root] ??= $signature;
                ensure($signature === $reference[$root], 'Different model or prediction within one revision');
                $rows[] = [$profile, $round, $variant, $row];
                if ($round === -5) {
                    continue;
                }
                foreach (['save', 'load', 'cold', 'series8'] as $op) {
                    foreach ($row[$op] ?? [] as $idx => $value) {
                        $series[$op . ['_ns', '_peak', '_delta'][$idx]][$round > 0 ? $variant : 'aa'][] = $value;
                    }
                }
            }
        }
        foreach ($series as $metric => $values) {
            foreach (['json', 'nina'] as $variant) {
                $summaries[$profile][$metric][$variant] = compare(array_chunk($values['aa'], 2),
                    array_map(null, $values['base'], $values[$variant]), 1);
            }
        }
    }
    echo json_encode(['php' => PHP_VERSION, 'os' => PHP_OS, 'memory_limit' => ini_get('memory_limit'),
        'rows' => $rows, 'summary' => $summaries], JSON_THROW_ON_ERROR), "\n";
} finally {
    chdir($cwd);
    foreach (new \FilesystemIterator($dir) as $item) {
        unlink($item->getPathname());
    }
    rmdir($dir);
}
