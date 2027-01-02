<?php
declare(strict_types=1);

namespace NinaBench;

require __DIR__ . '/metrics.php';

function command(array $args): string
{
    $proc = proc_open($args, [1 => ['pipe', 'w'], 2 => STDERR], $pipes);
    if (!$proc) {
        throw new \RuntimeException("Cannot launch {$args[0]}");
    }
    $output = stream_get_contents($pipes[1]);
    fclose($pipes[1]);
    if (proc_close($proc) !== 0) {
        throw new \RuntimeException("Command failed: {$args[0]}");
    }
    return trim($output);
}

function revision(string $root): array
{
    if (!is_file("$root/src/autoload.php")) {
        throw new \InvalidArgumentException("Missing src/autoload.php in $root");
    }
    if (!file_exists("$root/.git")) {
        return ['commit' => null, 'source_dirty' => null];
    }
    return [
        'commit' => command(['git', '-C', $root, 'rev-parse', 'HEAD']),
        'source_dirty' => command(['git', '-C', $root, 'status', '--porcelain', '--', 'src']) !== '',
    ];
}

function worker(string $root, array $config): array
{
    $args = [PHP_BINARY];
    foreach (['memory_limit', 'opcache.enable', 'opcache.enable_cli', 'opcache.jit', 'opcache.jit_buffer_size'] as $key) {
        if (ini_get($key) !== false) {
            array_push($args, '-d', "$key=" . ini_get($key));
        }
    }
    $args[] = __DIR__ . '/worker.php';
    $args[] = json_encode(['root' => $root] + $config, JSON_THROW_ON_ERROR);
    return json_decode(command($args), true, 512, JSON_THROW_ON_ERROR);
}

function report(array $config, string $a, string $b, int $pairs): array
{
    $cpu = getenv('PROCESSOR_IDENTIFIER') ?: php_uname('m');
    if (is_readable('/proc/cpuinfo') && preg_match('/^model name\s*:\s*(.+)$/m', file_get_contents('/proc/cpuinfo'), $m)) {
        $cpu = trim($m[1]);
    }
    $out = [
        'schema' => 1, 'cpu' => $cpu, 'config' => $config,
        'revisions' => ['A' => revision($a), 'B' => revision($b)],
        'pairs_per_phase' => $pairs,
        'runtime' => [
            'php' => PHP_VERSION, 'os' => PHP_OS_FAMILY, 'memory_limit' => ini_get('memory_limit'),
            'jit' => function_exists('opcache_get_status') && (opcache_get_status(false)['jit']['on'] ?? false),
        ],
    ];
    if ($config['mode'] === 'diagnose' || $config['mode'] === 'cow') {
        $out['config'] = ['mode' => $config['mode'], 'fixture' => 'fixed-v1'];
    }
    if (!$pairs) {
        $out['sample'] = worker($b, $config);
        return $out;
    }

    $data = [];
    $reference = null;
    foreach (['AA' => $a, 'AB' => $b] as $phase => $right) {
        for ($i = 0; $i < $pairs; ++$i) {
            $order = $i % 2 ? [1, 0] : [0, 1];
            $pair = [];
            foreach ($order as $side) {
                $run = worker($side ? $right : $a, $config);
                if ($config['mode'] === 'cow') {
                    $run = ['metrics' => $run];
                } else {
                    $reference ??= $run;
                    $kind = $run['arithmetic'];
                    $byArithmetic[$kind] ??= $run['work'];
                    $out['arithmetic'][$kind] = $byArithmetic[$kind];
                    $work = ['units', 'epochs', 'updates'];
                    if ($byArithmetic[$kind] !== $run['work'] || $reference['runtime'] !== $run['runtime']
                        || array_intersect_key($reference['work'], array_flip($work)) !== array_intersect_key($run['work'], array_flip($work))) {
                        throw new \RuntimeException('Different work, predictions, loss or runtime across runs');
                    }
                }
                $pair[$side] = $run;
            }
            $out['raw'][$phase][] = ['order' => $order, 'left' => $pair[0], 'right' => $pair[1]];
            foreach (array_intersect_key($pair[0]['metrics'], $pair[1]['metrics']) as $key => $value) {
                $data[$key][$phase][] = [$value, $pair[1]['metrics'][$key]];
            }
        }
    }
    foreach ($data as $metric => $rows) {
        if (count($rows['AA'] ?? []) !== $pairs || count($rows['AB'] ?? []) !== $pairs) {
            continue; // Never draw conclusions from partial energy measurements.
        }
        $units = $reference['work']['units'] ?? 1;
        $resolution = match ($metric) {
            'ns_per_weight_averaged' => 1 / ($units * $config['width']),
            'ns_per_weight_updated' => 1 / ($reference['work']['updates'] * $config['width']
                * ($config['mode'] === 'train' ? $config['width'] * $config['depth'] : 1)),
            'peak_mib' => 1 / 1048576,
            'us_per_unit' => 0.001 / $units,
            'units_per_s' => 1e9 * $units / max(1, $reference['metrics']['ns'] ** 2),
            'joules', 'j_to_target' => $config['quantum'] * 1e-6,
            'j_per_1000' => $config['quantum'] * 0.001 / $units,
            'j_per_epoch' => $config['quantum'] * 1e-6 / $reference['work']['epochs'],
            default => 1,
        };
        $out['comparison'][$metric] = compare($rows['AA'], $rows['AB'], $resolution, $metric === 'units_per_s');
    }
    return $out;
}

function main(array $args): void
{
    $mode = array_shift($args);
    if (!$mode || $mode === '--help') {
        echo "php benchmarks/run.php train|predict|layer|forward|backward|update|average|diagnose|cow\n";
        echo "  [--width=N --depth=N --samples=N --epochs=N --batch=N --seed=N --rate=F]\n";
        echo "  [--optimizer=adam|sgd|rmsprop --l1=F --l2=F --clip=F --target=F --strings (update only)]\n";
        echo "  [--pairs=5 --against=BASE_ROOT --whole --energy --quantum=MICROJOULES --out=FILE]\n";
        echo "  [--format=json|table] (default: json)\n";
        return;
    }
    if (!in_array($mode, ['train','predict','layer','forward','backward','update','average','diagnose','cow'], true)) {
        throw new \InvalidArgumentException("Unknown mode: $mode");
    }
    $cfg = [
        'mode' => $mode, 'width' => 16, 'depth' => 3, 'samples' => 32, 'epochs' => 1,
        'batch' => 2, 'seed' => 97, 'rate' => 0.00001, 'optimizer' => 'adam',
        'l1' => 0.0, 'l2' => 0.0, 'clip' => null, 'target' => null,
        'whole' => false, 'energy' => false, 'strings' => false, 'quantum' => 1,
    ];
    $b = dirname(__DIR__);
    $base = null;
    $file = null;
    $format = 'json';
    $pairs = 0;
    foreach ($args as $arg) {
        if (!preg_match('/^--([a-z0-9]+)(?:=(.+))?$/D', $arg, $m)) {
            throw new \InvalidArgumentException("Invalid option: $arg");
        }
        $key = $m[1];
        $value = $m[2] ?? null;
        if (in_array($key, ['whole', 'strings', 'energy'], true) && $value === null) {
            $cfg[$key] = true;
        } elseif ($key === 'format' && in_array($value, ['json', 'table'], true)) {
            $format = $value;
        } elseif ($key === 'out' && $value !== null) {
            $file = $value;
        } elseif ($key === 'against' && $value !== null && realpath($value)) {
            $base = realpath($value);
        } elseif ($key === 'pairs' && $value !== null && ctype_digit($value) && (int) $value >= 5) {
            $pairs = (int) $value;
        } elseif (is_int($cfg[$key] ?? null) && $value !== null && ctype_digit($value) && (int) $value > 0) {
            $cfg[$key] = (int) $value;
        } elseif (in_array($key, ['rate','l1','l2','clip','target'], true) && is_numeric($value)
            && is_finite((float) $value) && (float) $value >= 0) {
            $cfg[$key] = (float) $value;
        } elseif ($key === 'optimizer' && in_array($value, ['adam','sgd','rmsprop'], true)) {
            $cfg[$key] = $value;
        } else {
            throw new \InvalidArgumentException("Invalid option: $arg");
        }
    }
    if (($cfg['strings'] && $mode !== 'update') || ($cfg['clip'] !== null && $cfg['clip'] < 1)
        || ($base && !$pairs) || ($pairs && $mode === 'diagnose') || ($cfg['target'] !== null && $mode !== 'train')
        || ($cfg['energy'] && in_array($mode, ['cow','diagnose'], true))) {
        throw new \InvalidArgumentException('Incompatible options; see benchmarks/README.md');
    }
    if (in_array($mode, ['cow', 'diagnose'], true)) {
        foreach ($args as $arg) {
            if (!preg_match('/^--(pairs|against|out|format)=/', $arg)) {
                throw new \InvalidArgumentException("Fixed fixture does not support $arg");
            }
        }
    }
    $result = report($cfg, $base ?? $b, $b, $pairs);
    if ($format === 'table') {
        require_once __DIR__ . '/table.php';
        $output = renderTable($result);
    } else {
        $output = json_encode($result, JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR | JSON_UNESCAPED_SLASHES) . PHP_EOL;
    }
    if ($file === null) {
        echo $output;
    } elseif (file_put_contents($file, $output) === false) {
        throw new \RuntimeException("Cannot write $file");
    }
}

try {
    main(array_slice($argv, 1));
} catch (\Throwable $error) {
    fwrite(STDERR, $error->getMessage() . PHP_EOL);
    exit(1);
}
