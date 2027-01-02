<?php
declare(strict_types=1);

namespace NinaBench;

use mc\nina\{BackpropagationTrainer, Cell, Layer, Network};
use mc\nina\loss\MeanSquaredError;
use mc\nina\optimizer\{Adam, RMSprop, SGD};

require __DIR__ . '/metrics.php';
$config = json_decode($argv[1], true, 512, JSON_THROW_ON_ERROR);
$mode = $config['mode'];
if ($mode === 'diagnose' || $mode === 'cow') {
    require __DIR__ . '/probes.php';
}
require $config['root'] . '/src/autoload.php';
if ($mode === 'diagnose' || $mode === 'cow') {
    require __DIR__ . '/diagnostics.php';
    echo json_encode($mode === 'cow' ? cowSuite() : diagnose(), JSON_THROW_ON_ERROR);
    exit;
}

function makeNetwork(int $width, int $depth): Network
{
    $layers = [];
    for ($l = 0; $l < $depth; ++$l) {
        $cells = [];
        for ($c = 0; $c < $width; ++$c) {
            $weights = [];
            for ($w = 0; $w < $width; ++$w) {
                $weights[] = mt_rand(1, max(1, intdiv(255, $width)));
            }
            $cells[] = new Cell("$l:$c", $weights, null, 0);
        }
        $layers[] = new Layer("l$l", $cells);
    }
    return new Network('benchmark', $layers);
}

function run(array $cfg): array
{
    $mode = $cfg['mode'];
    $n = $cfg['width'];
    $count = $cfg['samples'];
    $batch = $cfg['batch'];
    $rate = $cfg['rate'];
    $limit = $cfg['epochs'];
    $target = $cfg['target'];
    mt_srand($cfg['seed'], MT_RAND_MT19937);
    $opt = match ($cfg['optimizer']) {
        'adam' => new Adam(),
        'sgd' => new SGD(),
        'rmsprop' => new RMSprop(),
    };
    $opt->setWeightDecay($cfg['l2']);
    $opt->setL1($cfg['l1']);
    $input = array_fill(0, $n, $cfg['strings'] ? '2' : 2);
    $expected = array_fill(0, $n, 64);
    $loss = null;
    $epochs = 0;
    if ($mode === 'average') {
        // Bind once outside the timer. Before OPT-07 the loop was inline in trainBatch().
        if (method_exists(BackpropagationTrainer::class, 'averageGradients')) {
            $average = (new \ReflectionMethod(BackpropagationTrainer::class, 'averageGradients'))->getClosure();
            $kernel = 'trainer';
        } else {
            $average = static function (array &$row, int $batchCount): void {
                $row = array_map(function ($g) use ($batchCount) {
                    return $g / $batchCount;
                }, $row);
            };
            $kernel = 'legacy_array_map_fixture';
        }
        $warmup = array_fill(0, $n, 5);
        $average($warmup, $batch);
        unset($warmup);
        $rows = [];
        for ($i = 0; $i < $count; ++$i) {
            // As in writeGradientsFromCache(), rows have already been accessed by reference.
            $row = &$rows[$i];
            $row = array_fill(0, $n, $i % 2 ? -5 : 5);
            unset($row);
        }
    } elseif ($mode === 'update') {
        $cell = new Cell('update', array_fill(0, $n, 64));
        $opt->update($cell, $input, $rate);
    } else {
        $network = makeNetwork($n, $cfg['depth']);
        $layer = $network->GetLayer(0);
        $trainer = new BackpropagationTrainer($network, new MeanSquaredError(), $rate, $opt);
        $trainer->setClipNorm($cfg['clip']);
        if ($mode === 'train') {
            $data = array_fill(0, $count, [$input, $expected]);
        }
        // The measured batch starts with initialized optimizer state and caches.
        switch ($mode) {
            case 'train':
                $trainer->trainBatch(array_slice($data, 0, min($count, $batch)), 1, null, $batch);
                break;
            case 'predict':
                $network->Calculate($input);
                break;
            case 'layer':
                $layer->Calculate($input);
                break;
            case 'forward':
                $trainer->forwardPass($input);
                break;
            case 'backward':
                $trainer->backwardPass($trainer->forwardPass($input), $expected);
                $prediction = $trainer->forwardPass($input);
                break;
        }
    }

    $paths = $cfg['energy'] ? packages('/sys/class/powercap') : [];
    $startEnergy = readings($paths);
    $section = !$cfg['whole'] && function_exists('memory_reset_peak_usage');
    if ($section) {
        memory_reset_peak_usage();
    }
    $base = memory_get_usage(false);
    $elapsed = 0;
    if ($mode === 'backward') {
        // Cache refresh must be outside each timed backward pass.
        for ($i = 0; $i < $count; ++$i) {
            if ($i) {
                $prediction = $trainer->forwardPass($input);
            }
            $start = hrtime(true);
            $trainer->backwardPass($prediction, $expected);
            $elapsed += hrtime(true) - $start;
        }
    } else {
        $start = hrtime(true);
        if ($mode === 'average') {
            for ($i = 0; $i < $count; ++$i) {
                $average($rows[$i], $batch);
            }
        } elseif ($mode === 'train') {
            $losses = $trainer->trainBatch($data, $limit, $target, $batch);
            $epochs = count($losses);
            $loss = end($losses);
        } else {
            for ($i = 0; $i < $count; ++$i) {
                switch ($mode) {
                    case 'predict':
                        $prediction = $network->Calculate($input);
                        break;
                    case 'layer':
                        $prediction = $layer->Calculate($input);
                        break;
                    case 'forward':
                        $prediction = $trainer->forwardPass($input);
                        break;
                    case 'update':
                        $opt->update($cell, $input, $rate);
                        break;
                }
            }
        }
        $elapsed = hrtime(true) - $start;
    }
    $peak = memory_get_peak_usage(false);
    $endEnergy = readings($paths);
    $power = $cfg['energy'] ? energy($startEnergy, $endEnergy)
        : ['status' => 'not_run', 'reason' => 'V4 not requested'];
    $units = $count * max(1, $epochs);
    $metrics = [
        'ns' => $elapsed, 'us_per_unit' => $elapsed / 1000 / $units,
        'units_per_s' => 1e9 * $units / max(1, $elapsed),
        'base_bytes' => $base, 'peak_bytes' => $peak, 'peak_mib' => $peak / 1048576,
    ];
    if ($section) {
        $metrics['growth_bytes'] = $peak - $base;
    }
    if ($mode === 'average') {
        $metrics['ns_per_weight_averaged'] = $elapsed / ($count * $n);
    }
    if ($epochs || $mode === 'update') {
        $weightsUpdated = $epochs ? (int) ceil($count / $batch) * $epochs * $cfg['depth'] * $n * $n : $count * $n;
        $metrics['ns_per_weight_updated'] = $elapsed / $weightsUpdated;
    }
    if (isset($power['joules'])) {
        $metrics['joules'] = $power['joules'];
        $metrics['j_per_1000'] = 1000 * $power['joules'] / $units;
        if ($epochs) {
            $metrics['j_per_epoch'] = $power['joules'] / $epochs;
            if ($target !== null && $loss <= $target) {
                $metrics['j_to_target'] = $power['joules'];
            }
        }
    }
    $output = match ($mode) {
        'average' => $rows,
        'update' => $cell->GetDna(),
        'train', 'backward' => $network->Calculate($input),
        default => $prediction,
    };
    return [
        'arithmetic' => defined('mc\MODEL_FORMAT') ? \mc\MODEL_FORMAT : (defined('mc\MAX_WEIGHT') ? 'byte-modular' : 'float'),
        ...(isset($kernel) ? ['averaging_kernel' => $kernel] : []),
        'metrics' => $metrics, 'energy' => $power, 'peak_scope' => $section ? 'section' : 'process',
        'work' => [
            'units' => $units, 'epochs' => $epochs, 'loss' => $loss,
            'updates' => match ($mode) {
                'train' => (int) ceil($count / $batch) * $epochs,
                'update', 'backward' => $count,
                default => 0,
            },
            'target_reached' => $target === null ? null : $loss <= $target,
            'output_digest' => hash('sha256', serialize($output)),
        ],
    ];
}

$status = function_exists('opcache_get_status') ? opcache_get_status(false) : false;
$result = run($config);
$result['runtime'] = [
    'php' => PHP_VERSION, 'os' => php_uname('s') . ' ' . php_uname('r') . ' ' . php_uname('m'),
    'memory_limit' => ini_get('memory_limit'),
    'opcache' => $status['opcache_enabled'] ?? false, 'jit' => $status['jit']['on'] ?? false,
    'jit_config' => ini_get('opcache.jit'),
];
echo json_encode($result, JSON_THROW_ON_ERROR);
