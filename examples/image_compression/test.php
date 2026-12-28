<?php
declare(strict_types=1);

namespace NinaImage;

use mc\nina\serialization\BinaryModelSerializer;

require_once __DIR__ . '/metrics.php';
require_once __DIR__ . '/best_model.php';

/** Black-box tests use a private working directory and separate streams. */
function invoke(string $script, array $args, int $status = 0, string $memory = '128M'): string
{
    $cmd = [PHP_BINARY, '-n', '-d', "memory_limit=$memory", __DIR__ . "/$script.php", ...$args];
    $process = proc_open($cmd, [
        0 => ['pipe', 'r'], 1 => ['file', 'stdout.txt', 'w'], 2 => ['file', 'stderr.txt', 'w'],
    ], $pipes);
    check(is_resource($process), "Не запустить $script");
    fclose($pipes[0]);
    $actual = proc_close($process);
    $out = file_get_contents('stdout.txt');
    $err = file_get_contents('stderr.txt');
    check($actual === $status && ($status === 0 ? $err === '' && $out !== '' : $err !== '' && $out === ''),
        implode(' ', $cmd) . ": expected $status, got $actual; stdout=$out stderr=$err");
    return $out;
}

function removeFixture(string $dir): void
{
    foreach (new \FilesystemIterator($dir) as $item) {
        if (!$item->isLink() && $item->isDir()) {
            removeFixture($item->getPathname());
        } else {
            unlink($item->getPathname());
        }
    }
    rmdir($dir);
}

function checkImages(): void
{
    foreach ([0, 10, 32, 35] as $first) {
        file_put_contents('first.pgm', "P5 #comment\n1\t1\n255\n" . chr($first));
        check(readPgm('first.pgm') === [1, 1, chr($first)], 'First pixel');
    }
    foreach ([[1, 1, 56], [8, 8, 56], [13, 17, 96], [32, 32, 176]] as [$w, $h, $size]) {
        $pixels = '';
        for ($i = 0; $i < $w * $h; ++$i) {
            $pixels .= chr($i % 256);
        }
        $parts = iterator_to_array(blocks($w, $h, $pixels, 8));
        check(assemble($w, $h, 8, $parts) === $pixels, 'Raster mismatch');
        check(quantize(end($parts)[63]) === ord($pixels[-1]), 'Padding');
        if ($w === 13) {
            check(count($parts) === 6 && quantize($parts[1][0]) === 8 &&
                quantize($parts[2][0]) === 104, 'Block order');
        }
        $codec = Codec::load('base.json');
        $file = $codec->encode($w, $h, $pixels);
        check(strlen($file) === $size && substr($file, 0, 16) ===
            "NIMG\x01\x08\x00\x08" . pack('NN', $w, $h), 'Container header');
        check(substr($file, 16, 32) === hash_file('sha256', 'base.json', true), 'Model digest');
        check(strlen($codec->decode($file)[2]) === $w * $h, 'Decoded size');
    }
    check([quantize(0), quantize(0.5), quantize(1)] === [0, 128, 255], 'Rounding');
    for ($i = 0; $i <= 255; ++$i) {
        check(quantize($i / 255) === $i, 'Quantization');
    }
    $unit = quality(squaredError("\x01\x03", "\x02\x02"), 2);
    check($unit['mse'] == 1 && abs($unit['psnr_db'] - 48.1308) < 0.0001, 'PSNR');
    $exact = quality(0, 1);
    check($exact['exact'] && $exact['psnr_db'] === null, 'Exact PSNR');
    $row = fn($n, $sse) => ['quality' => ['nina' => quality($sse, $n)],
        'bytes' => ['pgm' => $n + 11, 'raster' => $n, 'container' => 56], 'encode_ns' => 1, 'decode_ns' => 1];
    $total = summary([$row(1, 0), $row(3, 12)], 48);
    check($total['quality']['nina']['mse'] == 3 && $total['ratios']['raster_to_container_and_model'] === 4 / 160,
        'Weighted MSE and model cost');
}

function checkNetworks(): void
{
    $profiles = [
        // Weights, block side, code length and container bytes for 32×32.
        'tiny' => [4608, 8, 8, 176],
        'small' => [5120, 8, 16, 304],
        'balanced' => [8448, 8, 24, 432],
        'wide-16' => [10240, 8, 16, 304],
        'wide-24' => [11264, 8, 24, 432],
        'wide' => [12288, 8, 32, 560],
        'deep' => [86016, 16, 32, 176],
    ];
    foreach ($profiles as $profile => [$expected, $b, $k, $size]) {
        $net = buildNetwork($profile, 97);
        $json = $net->Json();
        check($json === buildNetwork($profile, 97)->Json(), "Initialization: $profile");
        file_put_contents("$profile.json", $json);
        $codec = Codec::load("$profile.json");
        $weights = 0;
        for ($i = 0; $i < $net->GetNrLayers(); ++$i) {
            $layer = $net->GetLayer($i);
            $weights += $layer->GetSize() * $layer->GetCell(0)->GetSize();
        }
        check($weights === $expected && $codec->profile === $profile, "Topology: $profile");
        check($codec->b === $b && $codec->k === $k, "B/K: $profile");
        // CR-002: edge replication can make a narrow raster larger than 2 bytes per pixel.
        $maxLength = 48 + intdiv(16_000_000, $b) * $k;
        foreach ([[1, 16_000_000], [16_000_000, 1]] as [$w, $h]) {
            check($codec->containerSize($w, $h) === $maxLength, "Narrow raster: $profile");
        }
        $file = $codec->encode(32, 32, str_repeat("\x10\xff", 512));
        (new BinaryModelSerializer())->save($net, "$profile.nina");
        $binary = Codec::load("$profile.nina");
        $second = $binary->encode(32, 32, str_repeat("\x10\xff", 512));
        check($binary->profile === $profile && $codec->digest !== $binary->digest &&
            $binary->digest === hash_file('sha256', "$profile.nina", true) &&
            substr($file, 48) === substr($second, 48) && $codec->decode($file) === $binary->decode($second),
            "Binary round trip: $profile");
        check(strlen($file) === $size && strlen($codec->decode($file)[2]) === 1024, "Container: $profile");
        file_put_contents('narrow.nimg', $codec->encode(1, 17, str_repeat("\x7f", 17)));
        check(strlen($codec->decodeFile('narrow.nimg')[2]) === 17, "Narrow decode: $profile");
        $block = array_map(fn($i) => $i / 255, range(0, $codec->b ** 2 - 1));
        $code = $codec->encodeBlock($block);
        $split = $codec->decodeBlock($code);
        foreach ($net->Calculate($block) as $i => $v) {
            check(abs($split[$i] - $v) <= 1e-12, "Split or JSON: $profile");
        }
        foreach ($code as $v) {
            check(abs($v - quantize($v) / 255) <= 1 / 510 + 1e-15, 'Code error');
        }
    }
    // B and K alone cannot distinguish models with different hidden layers.
    foreach (['wide-16' => 'small', 'wide-24' => 'balanced'] as $profile => $other) {
        $codec = Codec::load("$profile.json");
        file_put_contents('same-size.nimg', $codec->encode(8, 8, str_repeat("\x80", 64)));
        invoke('decode', ["--model=$other.json", '--input=same-size.nimg', '--output=wrong.pgm'], 1);
        check(!file_exists('wrong.pgm') && str_contains(file_get_contents('stderr.txt'), 'SHA-256'),
            "Wrong model accepted: $other for $profile");
    }
    copy('tiny.json', 'base.json');
}

function checkRebalanced(array $seen, array $hashes): void
{
    invoke('generate', ['--out=augmented data', '--rebalanced', '--force'], 1);
    invoke('generate', ['--out=rebalanced data', '--rebalanced']);
    invoke('generate', ['--out=rebalanced data', '--augmented', '--force'], 1);
    $manifest = json_decode(file_get_contents('rebalanced data/manifest.json'), true, 8, JSON_THROW_ON_ERROR);
    $counts = ['solid' => 32, 'shape' => 64, 'gradient' => 64, 'stripe' => 64, 'checker' => 32, 'pattern' => 256];
    check($manifest['dataset'] === 'rebalanced' && $manifest['extra_train'] === $counts, 'Rebalanced metadata');
    $expected = [];
    foreach (['train' => 768, 'validation' => 32, 'test' => 32, 'holdout' => 32] as $split => $count) {
        check(count(pgmFiles("rebalanced data/$split")) === $count, "Rebalanced count: $split");
        foreach ($manifest['files'][$split] as $name) {
            $path = "$split/$name";
            $expected[$path] = hash_file('sha256', "rebalanced data/$path");
            if (isset($hashes[$path])) {
                check($expected[$path] === $hashes[$path], "Changed: $path");
                if (str_contains($name, '-')) {
                    --$counts[explode('-', $name)[0]];
                }
                continue;
            }
            [$w, $h, $pixels] = readPgm("rebalanced data/$path");
            check($split === 'train' && $w === 32 && $h === 32 && !isset($seen[$pixels]), "Invalid: $path");
            $seen[$pixels] = true;
            --$counts['pattern'];
        }
    }
    check(count($expected) === 864 && !array_filter($counts), 'Rebalanced coverage');
    for ($i = 0; $i < 32; ++$i) {
        check(isset($expected[sprintf('train/solid-%03d.pgm', round(255 * $i / 31))]), 'Missing gray level');
    }
    invoke('generate', ['--out=rebalanced data', '--rebalanced', '--seed=97', '--force']);
    foreach ($expected as $path => $hash) {
        check(hash_file('sha256', "rebalanced data/$path") === $hash, "Unstable: $path");
    }
    removeFixture('rebalanced data');
}

function checkAugmented(array $seen): void
{
    invoke('generate', ['--out=expanded data', '--augmented', '--force'], 1);
    invoke('generate', ['--out=augmented data', '--augmented']);
    $manifest = json_decode(file_get_contents('augmented data/manifest.json'), true, 8, JSON_THROW_ON_ERROR);
    check($manifest['dataset'] === 'augmented' && $manifest['seed'] === 97, 'Augmented metadata');
    $categories = ['solid' => 256, 'shape' => 64, 'gradient' => 64, 'stripe' => 64, 'checker' => 64];
    check($manifest['extra_train'] === $categories, 'Augmentation counts');
    $remaining = $categories;
    $hashes = [];
    foreach (['train' => 768, 'validation' => 32, 'test' => 32, 'holdout' => 32] as $split => $count) {
        $names = $manifest['files'][$split];
        check(count($names) === $count && count(pgmFiles("augmented data/$split")) === $count,
            "Augmented count: $split");
        foreach ($names as $name) {
            $path = "$split/$name";
            $hashes[$path] = hash_file('sha256', "augmented data/$path");
            if (is_file("expanded data/$path")) {
                check($hashes[$path] === hash_file('sha256', "expanded data/$path"), "Changed: $path");
                continue;
            }
            [$w, $h, $pixels] = readPgm("augmented data/$path");
            check($w === 32 && $h === 32 && !isset($seen[$pixels]), "Duplicate or invalid: $path");
            $seen[$pixels] = true;
            if ($split === 'holdout') {
                continue;
            }
            [$kind, $index] = explode('-', $name, 2);
            check($split === 'train' && isset($remaining[$kind]), "Unexpected pattern: $path");
            --$remaining[$kind];
            if ($kind === 'solid') {
                check($pixels === str_repeat(chr((int)$index), 1024), "Wrong gray level: $path");
            } else {
                $levels = count_chars($pixels, 3);
                check($levels[0] === "\0" && $levels[-1] === "\xff" &&
                    ($kind === 'gradient' ? strlen($levels) > 2 : strlen($levels) === 2), "Palette: $path");
            }
        }
    }
    check(count($seen) === 912 && !array_filter($remaining), 'Augmented coverage');
    invoke('generate', ['--out=augmented data', '--augmented', '--seed=97', '--force']);
    foreach ($hashes as $path => $hash) {
        check($hash === hash_file('sha256', "augmented data/$path"), "Unstable: $path");
    }
    checkRebalanced($seen, $hashes);
    removeFixture('augmented data');
}

function checkExpanded(array $seen, bool $full): void
{
    $original = file_get_contents('data set/test/demo.pgm');
    invoke('generate', ['--out=data set', '--expanded', '--force'], 1);
    check(file_get_contents('data set/test/demo.pgm') === $original, 'Control image overwritten');
    invoke('generate', ['--out=expanded data', '--expanded']);
    invoke('generate', ['--out=expanded copy', '--expanded', '--seed=97']);
    $json = file_get_contents('expanded data/manifest.json');
    check($json === file_get_contents('expanded copy/manifest.json'), 'Expanded manifest mismatch');
    $manifest = json_decode($json, true, 8, JSON_THROW_ON_ERROR);
    check($manifest['seed'] === 97 && $manifest['dataset'] === 'expanded', 'Expanded dataset metadata');
    check(in_array('demo.pgm', $manifest['files']['test'], true), 'Missing expanded demo');
    foreach (['train' => 256, 'validation' => 32, 'test' => 32] as $split => $count) {
        $names = $manifest['files'][$split];
        check(count($names) === $count && count(pgmFiles("expanded data/$split")) === $count,
            "Expanded count: $split");
        foreach ($names as $name) {
            [$w, $h, $pixels] = readPgm("expanded data/$split/$name");
            check($w === 32 && $h === 32 && !isset($seen[$pixels]), "Duplicate or invalid: $split/$name");
            check($pixels === readPgm("expanded copy/$split/$name")[2], "Unstable: $split/$name");
            $seen[$pixels] = true;
        }
    }
    check(count($seen) === 368, 'Overlap between datasets');
    if ($full) {
        checkAugmented($seen);
    }
    removeFixture('expanded data');
    removeFixture('expanded copy');
}

function checkSnapshots(): void
{
    foreach (['json', 'nina'] as $ext) {
        $model = "best.$ext";
        $network = buildNetwork('tiny', 97);
        $cell = $network->GetLayer(0)->GetCell(0);
        $best = new BestModel($model);
        foreach ([3, 1, 1, 2] as $i => $mse) {
            $cell->setDna(array_fill(0, 64, $i + 1));
            $best->consider($network, $i + 1, $mse);
        }
        publish([$model => $best, "$model.history.json" => jsonText($best->metadata())], [], false);
        $meta = json_decode(file_get_contents("$model.history.json"), true, 8, JSON_THROW_ON_ERROR);
        check($meta['best_epoch'] === 2 && $meta['best_validation_mse'] == 1 &&
            $meta['model_sha256'] === hash_file('sha256', $model) &&
            Codec::load($model)->network->GetLayer(0)->GetCell(0)->GetDna() === array_fill(0, 64, 2.0),
            "Best epoch: $ext");
        $dna = [1 => 2.0, 0 => 1.0] + $cell->GetDna();
        $cell->setDna($dna);
        $path = "keyed.$ext";
        if ($ext === 'json') {
            file_put_contents($path, $network->Json());
            $copy = \mc\nina\Network::Load(file_get_contents($path));
        } else {
            $serializer = new BinaryModelSerializer();
            $serializer->save($network, $path);
            $copy = $serializer->load($path);
        }
        check($copy->GetLayer(0)->GetCell(0)->GetDna() === $dna, "Lost keys: $ext");
        try {
            Codec::load($path);
            throw new \LogicException("Accepted keyed DNA: $ext");
        } catch (\RuntimeException $e) {
            check(str_contains($e->getMessage(), 'размерност'), 'Unexpected validation failure');
        }
    }
}

function checkCli(bool $full): void
{
    checkSnapshots();
    foreach (['generate', 'train', 'encode', 'decode', 'evaluate', 'test'] as $script) {
        check(str_contains(invoke($script, ['--help']), "$script.php"), "Help: $script");
    }
    foreach ([[], ['--bad'], ['--out=x', '--out=y'], ['--out=x', '--seed=-1'],
        ['--out=x', '--expanded=1'], ['--out=x', '--expanded', '--expanded'],
        ['--out=x', '--augmented=1'], ['--out=x', '--augmented', '--augmented'],
        ['--out=x', '--rebalanced=1'], ['--out=x', '--rebalanced', '--rebalanced']] as $args) {
        invoke('generate', $args, 2);
    }
    check(!file_exists('x'), 'CLI side effect');
    invoke('train', ['--data=missing', '--model=x', '--profile=unknown'], 2);
    invoke('generate', ['--out=data set']);
    invoke('generate', ['--out=copy', '--seed=97']);
    invoke('generate', ['--out=copy'], 1);
    file_put_contents('copy/other.txt', 'keep');
    invoke('generate', ['--out=copy', '--force']);
    check(file_get_contents('copy/other.txt') === 'keep', 'Unrelated file changed');
    $seen = [];
    foreach (['train' => 32, 'validation' => 8, 'test' => 8] as $split => $count) {
        $files = pgmFiles("data set/$split");
        check(count($files) === $count, "Count: $split");
        foreach ($files as $file) {
            $pixels = readPgm($file)[2];
            check(!isset($seen[$pixels]) && $pixels === readPgm("copy/$split/" . basename($file))[2],
                "Duplicate or unstable: $file");
            $seen[$pixels] = true;
        }
    }
    checkExpanded($seen, $full);
    $input = 'data set/test/demo.pgm';
    $plain = buildNetwork('tiny', 97);
    $biased = buildNetwork('tiny', 97, true);
    foreach ($biased->layersInOrder() as $i => $layer) {
        foreach ($layer->cellsInOrder() as $j => $cell) {
            check($cell->getBias() === 0.0 && $plain->GetLayer($i)->GetCell($j)->GetDna() === $cell->GetDna(),
                'Bias changed initialization');
        }
    }
    $zero = array_fill(0, 64, 0.0);
    check($plain->Calculate($zero) === $biased->Calculate($zero), 'Initial prediction');
    foreach ([97, 43, 44] as $seed) {
        $a = buildNetwork('wide-24', $seed);
        $b = buildNetwork('wide-24', $seed, true);
        $count = 0;
        foreach ($b->layersInOrder() as $i => $layer) {
            foreach ($layer->cellsInOrder() as $j => $cell) {
                $ref = $a->GetLayer($i)->GetCell($j);
                check($cell->getBias() === 0.0 && $ref->getBias() === null && $cell->GetDna() === $ref->GetDna(),
                    "wide-24 initialization seed=$seed");
                ++$count;
            }
        }
        $probe = array_map(static fn($i) => $i / 63, range(0, 63));
        check($count === 216 && $a->Calculate($probe) === $b->Calculate($probe), 'wide-24 initial prediction');
    }
    foreach (['off', 'on'] as $mode) {
        $args = ['--data=data set', "--model=$mode.nina", '--epochs=2'];
        if ($mode === 'on') {
            $args[] = '--bias';
        }
        invoke('train', $args);
        $history = json_decode(file_get_contents("$mode.history.json"), true, 16, JSON_THROW_ON_ERROR);
        $codec = Codec::load("$mode.nina");
        check($history['parameters']['bias'] === ($mode === 'on') &&
            $history['model_sha256'] === bin2hex($codec->digest), 'History bias');
        invoke('evaluate', ["--model=$mode.nina", '--data=data set/validation', "--out=$mode-val.json"]);
        $val = json_decode(file_get_contents("$mode-val.json"), true, 32, JSON_THROW_ON_ERROR);
        check($val['summary']['quality']['nina']['mse'] == min(array_column($history['epochs'], 'validation_mse')),
            'Saved epoch');
        file_put_contents("$mode.json", $codec->network->Json());
        $second = Codec::load("$mode.json");
        $file = $codec->encode(...readPgm($input));
        $other = $second->encode(...readPgm($input));
        check(strlen($file) === 176 && substr($file, 48) === substr($other, 48)
            && $codec->decode($file) === $second->decode($other), 'Bias round trip');
    }
    check(filesize('on.nina') - filesize('off.nina') === 136 * 8, 'Bias size');
    invoke('train', ['--data=data set', '--model=fail.json', '--bias', '--bias'], 2);
    invoke('train', ['--data=data set', '--model=fail.json', '--bias=1'], 2);
    check(!file_exists('fail.json'), 'Invalid flag created output');
    $encode = ['--model=base.json', "--input=$input", '--output=test.nimg'];
    invoke('encode', ['--model=base.json', '--input=missing.pgm', '--output=test.nimg'], 1);
    invoke('encode', ['--model=base.json', "--input=$input", '--output=base.json/x'], 1);
    $broken = json_decode(file_get_contents('base.json'), true, 16, JSON_THROW_ON_ERROR);
    $broken['layers'][0]['cells'][0]['activation'] = 'unknown';
    file_put_contents('broken.json', jsonText($broken));
    invoke('encode', ['--model=broken.json', "--input=$input", '--output=test.nimg'], 1);
    // CR-001: small JSON files can expand into hundreds of MB of PHP arrays.
    file_put_contents('dense.json', '[' . str_repeat('[0],', 900000) . '[0]]');
    invoke('encode', ['--model=dense.json', "--input=$input", '--output=test.nimg'], 1, '64M');
    check(str_contains(file_get_contents('stderr.txt'), 'сложности JSON'), 'Model JSON budget');
    rename('dense.json', 'base.history.json');
    invoke('evaluate', ['--model=base.json', '--data=data set/test', '--out=report.json'], 1, '64M');
    check(str_contains(file_get_contents('stderr.txt'), 'сложности JSON') && !file_exists('report.json'),
        'History JSON budget');
    unlink('base.history.json');
    check(!file_exists('test.nimg'), 'Bad input left a file');
    invoke('encode', $encode);
    $good = file_get_contents('test.nimg');
    invoke('train', ['--data=data set', '--model=trained.nina', '--epochs=2']);
    invoke('encode', ['--model=trained.nina', "--input=$input", '--output=trained.nimg']);
    invoke('decode', ['--model=trained.nina', '--input=trained.nimg', '--output=binary.pgm']);
    invoke('evaluate', ['--model=trained.nina', '--data=data set/test', '--out=binary.json']);
    check(json_decode(file_get_contents('binary.json'), true)['seed'] === 97, 'Binary history');
    invoke('decode', ['--model=trained.nina', '--input=trained.nina', '--output=wrong.pgm'], 1);
    invoke('encode', ['--model=trained.nimg', "--input=$input", '--output=wrong.nimg'], 1);
    invoke('encode', $encode, 1);
    invoke('encode', [...$encode, '--force']);
    check($good === file_get_contents('test.nimg'), 'Non-deterministic file');
    $before = file_get_contents($input);
    invoke('encode', ['--model=base.json', "--input=$input", "--output=./$input", '--force'], 1);
    check(file_get_contents($input) === $before, 'Input overwritten');
    invoke('evaluate', ['--model=base.json', '--data=data set/test', '--out=report.json']);
    $report = json_decode(file_get_contents('report.json'), true, 32, JSON_THROW_ON_ERROR);
    check($report['images'] === 8 && $report['summary']['bytes']['container'] === 8 * 176, 'Report');
    removeFixture('data set');
    removeFixture('copy');
    $decode = ['--model=base.json', '--input=test.nimg', '--output=restored.pgm'];
    invoke('decode', $decode);
    $restored = file_get_contents('restored.pgm');
    check($restored === pgm(...Codec::load('base.json')->decode($good)), 'Standalone decode');
    file_put_contents('foreign.json', file_get_contents('base.json') . "\n");
    invoke('decode', ['--model=foreign.json', '--input=test.nimg', '--output=out.pgm'], 1);
    check(!file_exists('out.pgm'), 'Unexpected output');
    $invalid = ['', substr($good, 0, -1), $good . 'x', 'NINA' . substr($good, 4)];
    foreach ([0 => 'X', 4 => "\2", 5 => "\1", 7 => "\1", 8 => "\xff", 11 => "\0", 15 => "\0"] as $i => $v) {
        $invalid[] = substr_replace($good, $v, $i, 1);
    }
    foreach ($invalid as $bad) {
        file_put_contents('test.nimg', $bad);
        invoke('decode', [...$decode, '--force'], 1);
        check(file_get_contents('restored.pgm') === $restored, 'Damaged output');
    }
    foreach (['', "P2\n1 1\n255\nx", "P5\n1 1\n255\n", "P5\n1 1\n255\nxx", "P5\n16000001 1\n255\nx"] as $bad) {
        file_put_contents('bad.pgm', $bad);
        invoke('encode', ['--model=base.json', '--input=bad.pgm', '--output=bad.nimg'], 1);
        check(!file_exists('bad.nimg'), 'Partial container');
    }
}

function checkTraining(bool $full): void
{
    if ($full) {
        invoke('generate', ['--out=data', '--seed=97']);
    } else {
        publish(['data/train/a.pgm' => pgm(16, 8, str_repeat("\x20\x70", 64)),
            'data/validation/b.pgm' => pgm(8, 8, str_repeat("\x60", 64))], [], false);
    }
    $epochs = $full ? 20 : 2;
    invoke('train', ['--model=model.json', '--data=data', "--epochs=$epochs"]);
    $history = json_decode(file_get_contents('model.history.json'), true, 32, JSON_THROW_ON_ERROR);
    $values = array_column($history['epochs'], 'validation_mse');
    check(count($values) === $epochs && $history['best_epoch'] === array_search(min($values), $values) + 1,
        'Best epoch');
    invoke('evaluate', ['--model=model.json', '--data=data/validation', '--out=validation.json']);
    $report = json_decode(file_get_contents('validation.json'), true, 32, JSON_THROW_ON_ERROR);
    $mse = $report['summary']['quality']['nina']['mse'];
    check($mse == min($values), 'Saved model validation');
    if (!$full) {
        foreach (['balanced', 'wide-16', 'wide-24', 'wide'] as $profile) {
            $path = "trained-$profile.json";
            invoke('train', ["--model=$path", '--data=data', '--epochs=1', "--profile=$profile"]);
            check(Codec::load($path)->profile === $profile, "CLI profile: $profile");
        }
    }
    echo "Validation MSE: {$history['initial_validation_mse']} -> $mse\n";
    if ($full) {
        check($mse < $history['initial_validation_mse'], 'IC-T07: no validation improvement');
    }
}

command('Быстрые проверки; --full добавляет 20 эпох tiny', ['full' => false], function (array $args): void {
    $cwd = getcwd();
    $dir = sys_get_temp_dir() . '/nina image ' . bin2hex(random_bytes(10));
    check(mkdir($dir, 0700) && chdir($dir), 'Нет временного каталога');
    try {
        checkNetworks();
        checkImages();
        checkCli($args['full']);
        checkTraining(false);
        if ($args['full']) {
            removeFixture('data');
            unlink('model.json');
            unlink('model.history.json');
            unlink('validation.json');
            checkTraining(true);
        }
    } finally {
        chdir($cwd);
        removeFixture($dir);
    }
    echo "OK\n";
});
