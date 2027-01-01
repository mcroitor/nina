<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\{Cell, Layer, Network};
use mc\nina\activation\Softmax;
use mc\nina\vector\SparseVector;
use RuntimeException;

require __DIR__ . '/cli.php';
require __DIR__ . '/metrics.php';
require __DIR__ . '/research/CombinedEncoder.php';
require __DIR__ . '/research/sgd.php';

function check(bool $ok, string $message): void
{
    if (!$ok) {
        throw new RuntimeException($message);
    }
}

/** Execute the actual entry point outside the checkout. */
function invoke(string $script, array $args, int $expected = 0, string $stdin = ''): array
{
    $cmd = [PHP_BINARY, '-n', __DIR__ . "/$script.php", ...$args];
    $process = proc_open($cmd, [['pipe', 'r'], ['pipe', 'w'], ['pipe', 'w']], $pipes);
    check(is_resource($process), "Cannot launch $script");
    fwrite($pipes[0], $stdin);
    fclose($pipes[0]);
    $out = stream_get_contents($pipes[1]);
    $err = stream_get_contents($pipes[2]);
    fclose($pipes[1]);
    fclose($pipes[2]);
    $status = proc_close($process);
    check($status === $expected, "$script exit $status instead of $expected: $err");
    if ($expected) {
        check($out === '' && $err !== '', "$script error streams");
        return [];
    }
    check($err === '' && $out !== '', "$script success streams: $err");
    if ($args === ['--help']) {
        check(str_contains($out, 'Usage:'), 'help');
        return [];
    }
    return json_decode($out, true, 32, JSON_THROW_ON_ERROR);
}

function removeFixture(string $dir): void
{
    foreach (new \FilesystemIterator($dir) as $entry) {
        if ($entry->isDir() && !$entry->isLink()) {
            removeFixture($entry->getPathname());
        } else {
            unlink($entry->getPathname());
        }
    }
    rmdir($dir);
}

function checkWeightSteps(): void
{
    $weights = array_fill(0, 3, array_fill(0, 7, 100));
    $biases = [128, 128, 128];
    $net = weightNetwork(['a', 'b', 'c'], $weights, $biases);
    $trainer = new \mc\nina\BackpropagationTrainer($net, new \mc\nina\loss\CrossEntropy(), 1.0);
    foreach ([[0, [0 => 0.6, 6 => 0.8]], [2, [6 => 1.0]], [1, [2 => 0.8, 6 => 0.6]]] as [$target, $values]) {
        $x = new SparseVector(7, $values);
        $expected = array_fill(0, 3, 0);
        $expected[$target] = 255;
        $trainer->backwardPass($trainer->forwardPass($x->toDense()), $expected);
        weightStep($weights, $biases, $x, $target);
        foreach ($weights as $j => $row) {
            $dense = $net->GetLayer(0)->GetCell($j)->GetDna();
            check($net->GetLayer(0)->GetCell($j)->getBias() === $biases[$j], 'SGD bias mismatch');
            foreach ($row as $i => $weight) {
                check(abs($dense[$i] - $weight) < 1e-12, 'Sparse and dense SGD disagree');
            }
        }
    }
}

function checkCombined(): void
{
    $encoder = new CombinedEncoder([3 => 16, 4 => 8, 5 => 8]);
    check($encoder->encode('ab')->entries() === [], 'empty input');
    check($encoder->encode('abc')->entries() === [2 => 255], 'only one active block');
    foreach (['abcd', 'ababa', "x\0a\r\nb\xff"] as $text) {
        $vector = $encoder->encode($text);
        check($vector->dimension() === 32, 'combined dimension');
        $dense = $vector->toDense();
        foreach ([[0, 16], [16, 8], [24, 8]] as $i => [$offset, $size]) {
            $part = array_slice($dense, $offset, $size);
            $energy = array_sum(array_map(fn($x) => $x * $x, $part));
            $expected = strlen($text) >= 5 ? 1 / 3 : ($i === 2 ? 0 : 0.5);
            check(abs($energy / (255 ** 2) - $expected) < 0.01, 'equal energy per active block');
        }
    }
}

function checkScores(): void
{
    $net = new Network('orthogonal', [new Layer('scores', [
        new Cell('a', [1, 0], new Softmax()), new Cell('b', [0, 1], new Softmax()),
    ])]);
    $labels = ['a', 'b'];
    $scores = classify($net, $labels, new SparseVector(2, [255]), 10)['candidates'];
    check(array_column($scores, 'score') === [183, 72], 'CL-A score');
    $tie = classify($net, $labels, new SparseVector(2, [180, 180]), 2);
    check(array_column($tie['candidates'], 'index') === [0, 1], 'CL-A tie order');
    $stats = metrics($labels, [[1, 0, 1], [0, 0, 0]]);
    check($stats['accuracy'] === 0.5 && $stats['macro_f1'] === 1 / 3, 'unknown and missing support');
}

function checkCorpus(): void
{
    mkdir('data');
    $rows = [];
    foreach (['a', 'b'] as $label) {
        foreach (SPLITS as $split) {
            $project = "$label-$split";
            $path = "$project.txt";
            file_put_contents("data/$path", "$project:" . str_repeat($label, 1030));
            $rows[] = compact('label', 'project', 'split', 'path');
        }
    }
    $write = static function (array $list): void {
        file_put_contents('data/list.jsonl', implode("\n", array_map('json_encode', $list)));
    };
    $args = ['--method=centroid', '--manifest=data/list.jsonl', '--out=custom'];
    file_put_contents('outside', 'outside corpus');
    foreach ([['project' => 'a-train'], ['path' => '../outside'], ['path' => 'b-train.txt']] as $change) {
        $bad = $rows;
        $bad[1] = $change + $bad[1];
        $write($bad);
        invoke('train', $args, 1);
    }
    $write(array_slice($rows, 1));
    invoke('train', $args, 1);
    $write($rows);
    $study = invoke('study', ['--manifest=data/list.jsonl']);
    check(array_column($study['cases'], 'status') === array_fill(0, 6, 'ok'), 'six exact windows');
    file_put_contents('data/a-train.txt', '');
    invoke('train', $args, 1);
    file_put_contents('data/a-train.txt', 'x');
    invoke('train', $args, 1);
    check(!file_exists('custom'), 'zero centroid left output');
    $rows[] = ['label' => 'a', 'project' => 'extra', 'split' => 'train', 'path' => 'extra.php'];
    file_put_contents('data/extra.php', '<?php file_put_contents("executed", "bad");');
    file_put_contents('data/b-test.txt', 'xy');
    $write($rows);
    $meta = invoke('train', $args);
    check($meta['skipped_empty'] === [1, 0] && !file_exists('executed'), 'skip empty and never execute');
    $eval = ['--model=custom', '--manifest=data/list.jsonl', '--split=test'];
    $result = invoke('evaluate', $eval);
    check($result['centroid']['confusion']['counts'][1][2] === 1, 'unknown column');
    file_put_contents('data/b-test.txt', 'changed');
    invoke('evaluate', $eval, 1);

    // Two different training vectors with equal weight despite unequal raw counts.
    file_put_contents('data/a-train.txt', 'aaaaaa');
    file_put_contents('data/extra.php', 'bbb');
    invoke('train', ['--method=centroid', '--manifest=data/list.jsonl', '--out=paired']);
    [$net] = loadModel('paired');
    $weights = $net->GetLayer(0)->GetCell(0)->GetDna();
    foreach (['aaa', 'bbb'] as $gram) {
        check($weights[crc32($gram) & 4095] === 11, 'byte centroid');
    }
}

function checkSgd(): void
{
    $manifest = '--manifest=' . __DIR__ . '/fixtures/corpus.jsonl';
    $args = ['--method=sgd', $manifest];
    invoke('train', [...$args, '--out=bad'], 2);
    invoke('train', [...$args, '--out=bad', '--input-mode=other'], 2);
    invoke('train', [...$args, '--out=bad', '--input-mode=dense', '--hidden=1'], 2);
    foreach ([0, 32] as $hidden) {
        $hashes = [];
        foreach (['dense', 'sparse'] as $mode) {
            $dir = "sgd $hidden $mode";
            $meta = invoke('train', [...$args, "--input-mode=$mode", "--hidden=$hidden", "--out=$dir"]);
            $hashes[] = $meta['sha256'];
            $scores = array_column($meta['history'], 'validation_macro_f1');
            check(count($scores) === 10 && $meta['best_epoch'] === 1 + array_search(max($scores), $scores, true),
                'first validation maximum');
            $result = invoke('evaluate', ["--model=$dir", $manifest, '--split=test']);
            check(isset($result['sgd']['macro_f1']) && $result['fragments'] === 3, 'SGD evaluation');
            invoke('predict', ["--model=$dir", '--input=' . __DIR__ . '/fixtures/php/sample01.php']);
        }
        check($hashes[0] === $hashes[1], "SGD FP64 mismatch: $hidden");
    }
}

function checkBundle(): void
{
    $manifest = '--manifest=' . __DIR__ . '/fixtures/corpus.jsonl';
    $train = ['--method=centroid', $manifest, '--out=first model'];
    $meta = invoke('train', $train);
    check($meta['labels'] === ['json', 'markdown', 'php'], 'label order');
    invoke('train', $train, 1);
    check(hash_file('sha256', 'first model/model.nina') === $meta['sha256'], 'existing model preserved');
    $file = __DIR__ . '/fixtures/php/sample01.php';
    $first = invoke('predict', ['--model=first model', "--input=$file", '--top=3']);
    check($first['label'] === 'php', 'example prediction');
    rename('first model', 'moved model');
    copy($file, 'no extension');
    $model = '--model=moved model';
    $input = [$model, '--input=no extension'];
    check(invoke('predict', $input) === $first, 'CL-B relocation');
    check(invoke('predict', [$model, '--input=-'], 0, file_get_contents($file)) === $first, 'stdin');
    check(invoke('predict', [$model, '--input=-'], 0, 'xy') === ['label' => 'unknown', 'candidates' => []], 'short');
    invoke('predict', [...$input, '--top=0'], 2);
    invoke('predict', [...$input, '--top=2', '--top=1'], 2);
    $eval = invoke('evaluate', [$model, $manifest, '--split=test']);
    check($eval['fragments'] === 3 && $eval['baseline']['accuracy'] === 1 / 3, 'baseline');
    check($eval['centroid']['accuracy'] == 1 && $eval['centroid']['macro_f1'] == 1, 'fixture metrics');
    [$net, $encoder] = loadModel('moved model');
    foreach (corpus(__DIR__ . '/fixtures/corpus.jsonl')['rows'] as $row) {
        $x = $encoder->encode(substr(file_get_contents($row['path']), 0, 256));
        check($net->Calculate($x->toDense()) === $net->calculateSparse($x), 'CL-C prediction mismatch');
    }
    foreach ([
        ['labels' => ['json', 'json', 'php']], ['dimension' => 16], ['sha256' => str_repeat('0', 64)],
        ['encoder' => ['dimension' => 16] + $meta['encoder']], ['method' => 'other'],
        ['encoder' => ['version' => 'other'] + $meta['encoder']],
    ] as $change) {
        file_put_contents('moved model/manifest.json', json_encode($change + $meta, JSON_THROW_ON_ERROR));
        invoke('predict', $input, 1);
    }
    file_put_contents('moved model/manifest.json', json_encode($meta, JSON_THROW_ON_ERROR));
    file_put_contents('moved model/model.nina', 'bad');
    invoke('predict', $input, 1);
}

cli('test.php', [], [], function (): array {
    $cwd = getcwd();
    $tmp = sys_get_temp_dir() . '/nina languages ' . bin2hex(random_bytes(12));
    check(mkdir($tmp, 0700) && chdir($tmp), 'Cannot create test workspace');
    try {
        foreach (['train', 'predict', 'evaluate', 'study', 'benchmark'] as $script) {
            invoke($script, ['--help']);
            invoke($script, [], 2);
        }
        checkWeightSteps();
        checkCombined();
        checkScores();
        checkBundle();
        checkSgd();
        checkCorpus();
        return ['status' => 'ok', 'php' => PHP_VERSION, 'nina' => NINA_VERSION];
    } finally {
        chdir($cwd);
        removeFixture($tmp);
    }
});
