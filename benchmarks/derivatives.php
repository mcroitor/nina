<?php
declare(strict_types=1);

// PHP 8.3+. Use the dataset seed for initialization and shuffling.
require_once __DIR__ . '/metrics.php';

if ($argc !== 4 || PHP_VERSION_ID < 80300) {
    fwrite(STDERR, "PHP 8.3+: php benchmarks/derivatives.php T1 T2 DATA\n");
    exit(2);
}
if ($argv[1] === 'worker') {
    require_once $argv[2] . '/examples/image_compression/codec.php';
    $manifest = json_decode(file_get_contents($argv[3] . '/manifest.json'), true, 16, JSON_THROW_ON_ERROR);
    $seed = $manifest['seed'];
    $pairs = [];
    foreach (NinaImage\pgmFiles($argv[3] . '/train') as $file) {
        foreach (NinaImage\blocks(...[...NinaImage\readPgm($file), 8]) as $block) {
            $pairs[] = [$block, $block];
        }
    }
    mt_srand($seed);
    for ($i = count($pairs) - 1; $i > 0; --$i) {
        $j = mt_rand(0, $i);
        [$pairs[$i], $pairs[$j]] = [$pairs[$j], $pairs[$i]];
    }
    foreach (['chain', 'wide-24'] as $profile) {
        $samples = $pairs;
        if ($profile === 'chain') {
            $layers = [];
            for ($i = 0; $i < 8; ++$i) {
                $cells = [];
                for ($j = 0; $j < 16; ++$j) {
                    $activation = $i % 2 ? new Sigmoid() : new Tanh();
                    $cells[] = defined('mc\MODEL_FORMAT')
                        ? new Cell("C$i-$j", array_fill(0, 16, 1), $activation, 0, 4)
                        : new Cell("C$i-$j", array_fill(0, 16, defined('mc\MAX_WEIGHT') ? 1 : 0.05), $activation);
                }
                $layers[] = new Layer("L$i", $cells);
            }
            $network = new Network('chain', $layers);
            $samples = array_map(fn($pair) => [array_slice($pair[0], 0, 16), array_slice($pair[1], 0, 16)], $pairs);
        } else {
            $network = NinaImage\buildNetwork($profile, $seed);
        }
        $trainer = new BackpropagationTrainer($network, new MeanSquaredError(), 0.001, new Adam());
        $trainer->forwardPass($samples[0][0]);
        $flat = [];
        foreach ($network->layersInOrder() as $layer) {
            foreach ($layer->cellsInOrder() as $cell) {
                $flat[] = $cell;
            }
        }
        foreach (['derivatives', 'epoch'] as $op) {
            memory_reset_peak_usage();
            $mem = memory_get_usage();
            $start = hrtime(true);
            if ($op === 'epoch') {
                $value = $trainer->trainBatch($samples, 1, null, 16)[0];
            } else {
                $value = 0.0;
                foreach ($samples as $_) {
                    foreach ($flat as $cell) {
                        $value += $cell->getActivationDerivative();
                    }
                }
            }
            $ns = hrtime(true) - $start;
            $delta = memory_get_peak_usage() - $mem;
            $result["$profile/$op"] = [$ns / count($samples), $delta, hash('sha256', pack('e', $value) . $network->Json())];
        }
    }
    echo json_encode($result, JSON_THROW_ON_ERROR);
    exit;
}
$ref = [];
for ($i = -1; $i < 10; ++$i) {
    $order = $i < 0 ? [1, 2] : ($i < 5 ? [1, 1] : ($i % 2 ? [1, 2] : [2, 1]));
    foreach ($order as $index) {
        $proc = proc_open([PHP_BINARY, '-n', __FILE__, 'worker', $argv[$index], $argv[3]], [1 => ['pipe', 'w']], $pipes);
        $out = stream_get_contents($pipes[1]);
        fclose($pipes[1]);
        if (proc_close($proc) !== 0) {
            throw new RuntimeException($out);
        }
        $row = json_decode($out, true, 10, JSON_THROW_ON_ERROR);
        foreach ($row as $key => [$time, $memory, $hash]) {
            $ref[$key] ??= $hash;
            if ($ref[$key] !== $hash) {
                throw new RuntimeException("Numerical difference: $key");
            }
            if ($i >= 0) {
                $runs[$key][$i < 5 ? 'aa' : "T$index"][] = [$time, $memory];
            }
        }
    }
}
foreach ($runs as $key => $data) {
    foreach (['ns_per_example', 'peak_delta'] as $i => $metric) {
        $summary[$key][$metric] = NinaBench\compare(array_chunk(array_column($data['aa'], $i), 2),
            array_map(null, array_column($data['T1'], $i), array_column($data['T2'], $i)), 1);
    }
}
echo json_encode(compact('runs', 'summary', 'ref'), JSON_THROW_ON_ERROR), "\n";
