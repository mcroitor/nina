<?php
declare(strict_types=1);

use function NinaBench\{compare, energy, median, packages};

require __DIR__ . '/../benchmarks/metrics.php';
require __DIR__ . '/../benchmarks/table.php';

function checkBench(bool $pass, string $message): void
{
    if (!$pass) {
        throw new RuntimeException($message);
    }
}

function benchOutput(string ...$args): string
{
    $cmd = [PHP_BINARY, __DIR__ . '/../benchmarks/run.php', ...$args];
    $proc = proc_open($cmd, [1 => ['pipe', 'w'], 2 => STDERR], $pipes);
    $raw = stream_get_contents($pipes[1]);
    fclose($pipes[1]);
    checkBench(proc_close($proc) === 0, implode(' ', $cmd));
    return $raw;
}

function bench(string ...$args): array
{
    return json_decode(benchOutput(...$args), true, 512, JSON_THROW_ON_ERROR);
}

$proc = proc_open([PHP_BINARY, __DIR__ . '/../benchmarks/derivatives.php'],
    [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes);
checkBench(stream_get_contents($pipes[1]) === '' && str_contains(stream_get_contents($pipes[2]), 'T1 T2 DATA'),
    'Derivative usage streams');
fclose($pipes[1]);
fclose($pipes[2]);
checkBench(proc_close($proc) === 2, 'Derivative usage status');
checkBench(median([3, 1, 7, 2]) === 2.5, 'even median');
$aa = [[10, 11], [12, 10], [9, 9]];
$ab = [[10, 7], [20, 16], [30, 22]];
$r = compare($aa, $ab, 1);
checkBench($r['paired_delta'] == -4 && $r['percent'] == -20 && $r['threshold'] == 2, 'paired deltas');
checkBench($r['result'] === 'gain' && compare($aa, $ab, 1, true)['result'] === 'regression', 'direction');
checkBench(compare($aa, [[0, 2]], 1)['result'] === 'inconclusive', 'boundary');
checkBench(compare($aa, [[0, 2]], 1)['percent'] === null, 'zero baseline');
checkBench(energy([10, 5], [1000010, 500005])['joules'] == 1.5, 'package sum');
checkBench(energy([20], [10])['status'] === 'failed', 'wrapped counter');
checkBench(energy([], [])['status'] === 'not_run' && !packages(__DIR__ . '/absent'), 'no counters');

foreach (['layer', 'predict', 'forward', 'backward', 'update', 'train', 'average'] as $mode) {
    $r = bench($mode, '--width=3', '--samples=5', '--batch=3')['sample'];
    checkBench($r['work']['units'] === 5 && $r['metrics']['ns'] > 0, $mode);
    checkBench($r['energy']['status'] === 'not_run', "$mode: no V4 required");
    checkBench(!isset($r['training']), 'diagnostics disabled');
    if ($mode === 'train') {
        checkBench($r['work']['updates'] === 2, 'incomplete batch');
    } elseif ($mode === 'average') {
        checkBench($r['averaging_kernel'] === 'trainer', 'Missing trainer averaging kernel');
        checkBench($r['metrics']['ns_per_weight_averaged'] == $r['metrics']['ns'] / 15, 'Averaging units');
        $rows = array_map(static fn($v) => array_fill(0, 3, $v / 3), [0.5, -0.5, 0.5, -0.5, 0.5]);
        checkBench($r['work']['output_digest'] === hash('sha256', serialize($rows)), 'Averaged rows');
    }
}
$r = bench('train', '--epochs=2', '--target=0', '--whole', '--optimizer=sgd')['sample'];
checkBench($r['work']['target_reached'] === false && $r['peak_scope'] === 'process', 'epoch limit');
$r = bench('train', '--target=1', '--epochs=2', '--optimizer=rmsprop')['sample'];
checkBench($r['work']['target_reached'] && $r['work']['epochs'] === 1, 'early stopping');
$r = bench('train', '--width=2', '--samples=3', '--pairs=5');
checkBench(count($r['raw']['AA']) === 5 && count($r['raw']['AB']) === 5, 'pair count');
checkBench($r['raw']['AB'][1]['order'] === [1, 0] && isset($r['comparison']['ns']), 'alternating order');
checkBench(str_contains(NinaBench\renderTable($r), 'Median B'), 'comparison table');
checkBench(str_contains(benchOutput('train', '--format=table'), 'peak_mib'), 'metrics table');
checkBench(str_contains(benchOutput('diagnose', '--format=table'), 'regularization'), 'diagnostics table');
echo "V1: passed\n";

$r = bench('diagnose')['sample'];
checkBench($r['training']['forward'] >= 10 && $r['layer']['numeric'] >= 2, 'forward probe');
checkBench($r['training']['clear'] === 0, 'Successful training cleared cell caches');
checkBench($r['training']['zero_vectors'] === 2, 'Expected one accumulation buffer per cell across six batches');
checkBench($r['training']['chunks'] === 0, 'Training allocated a collection of batches');
checkBench($r['training']['maps'] === 0, 'Training averaged gradients via array_map');
checkBench($r['training']['regularization'] === 0, 'Adam called regularization with L1 and L2 disabled');
checkBench($r['probe_control']['regularization'] === 4, 'Adam skipped an enabled L1 adjustment');
foreach ($r['probe_control'] as $key => $calls) {
    checkBench($calls > 0 && isset($r['training'][$key]), "missing counter: $key");
}
if (function_exists('memory_reset_peak_usage')) {
    $average = bench('average', '--width=1024', '--samples=8', '--batch=32')['sample'];
    checkBench($average['metrics']['growth_bytes'] < 1024 * 8, 'Averaging allocated a second gradient vector');
    $r = bench('cow')['sample'];
    checkBench(str_contains(benchOutput('cow', '--format=table'), 'Held (B)'), 'COW table');
    checkBench(count($r) === 24, 'COW matrix');
    foreach ([4096, 32768, 65536] as $n) {
        $free = $r["direct.$n.free"];
        $held = $r["direct.$n.held"];
        checkBench($held > $free, 'COW controls');
        // CI detects a full extra vector. The paired benchmark uses A/A thresholds.
        $cutoff = ($free + $held) / 2;
        $path = $n === 4096 ? 'trainer' : 'update';
        foreach (['SGD', 'RMSprop', 'Adam'] as $name) {
            checkBench($r["$path.$n.free.$name"] < $cutoff, "$path $name copied $n unshared weights");
            checkBench($r["$path.$n.held.$name"] > $cutoff, "$path $name missing snapshot copy for $n weights");
        }
    }
    echo "V2: passed\n";
} else {
    echo "V2: not_run (partial diagnostics only; COW requires PHP >= 8.2)\n";
}
