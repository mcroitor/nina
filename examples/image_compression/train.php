<?php
declare(strict_types=1);

namespace NinaImage;

use mc\nina\BackpropagationTrainer;
use mc\nina\loss\MeanSquaredError;
use mc\nina\optimizer\Adam;

require_once __DIR__ . '/metrics.php';

function validationMse(Codec $codec, array $paths): float
{
    $sum = $count = 0;
    foreach ($paths as $path) {
        [$w, $h, $pixels] = readPgm($path);
        $decoded = (function () use ($codec, $w, $h, $pixels) {
            foreach (blocks($w, $h, $pixels, $codec->b) as $block) {
                yield $codec->fromBytes($codec->codeBytes($block));
            }
        })();
        $result = assemble($w, $h, $codec->b, $decoded);
        $sum += squaredError($pixels, $result);
        $count += strlen($pixels);
    }
    return $sum / $count;
}

command('Обучение автоэнкодера: ' . implode(' | ', array_keys(PROFILES)), [
    'data' => null, 'model' => null, 'profile' => 'tiny', 'seed' => 42,
    'epochs' => 20, 'batch' => 16, 'rate' => 0.001, 'force' => false,
], function (array $args): void {
    $dir = $args['data'];
    $model = $args['model'];
    $log = historyPath($model);
    $train = pgmFiles("$dir/train");
    $validation = pgmFiles("$dir/validation");
    $inputs = [...$train, ...$validation, "$dir/manifest.json"];
    foreach ([$model, $log] as $path) {
        guardOutput($path, $inputs, $args['force']);
    }
    $network = buildNetwork($args['profile'], $args['seed']);
    $codec = new Codec($network, $args['profile']);
    $pairs = [];
    $maxBlocks = $codec->b === 8 ? 12288 : 8192;
    foreach ($train as $path) {
        [$w, $h, $pixels] = readPgm($path);
        foreach (blocks($w, $h, $pixels, $codec->b) as $block) {
            check(count($pairs) < $maxBlocks, "Превышен лимит $maxBlocks обучающих блоков");
            $pairs[] = [$block, $block];
        }
    }
    $trainer = new BackpropagationTrainer($network, new MeanSquaredError(), $args['rate'], new Adam());
    $history = [
        'parameters' => $args, 'blocks' => count($pairs), 'train' => array_map('basename', $train),
        'validation' => array_map('basename', $validation),
        'order' => 'Sorted paths, row-major, Fisher-Yates over previous order, MT19937 reseeded once before epoch 1',
        'initial_validation_mse' => validationMse($codec, $validation), 'epochs' => [],
    ];
    echo "Initial validation MSE: {$history['initial_validation_mse']}\n";
    $best = INF;
    mt_srand($args['seed'], MT_RAND_MT19937);
    for ($epoch = 1; $epoch <= $args['epochs']; ++$epoch) {
        for ($i = count($pairs) - 1; $i > 0; --$i) {
            $j = mt_rand(0, $i);
            [$pairs[$i], $pairs[$j]] = [$pairs[$j], $pairs[$i]];
        }
        $loss = $trainer->trainBatch($pairs, 1, null, $args['batch'])[0];
        $mse = validationMse($codec, $validation);
        check(is_finite($loss) && is_finite($mse), 'Ошибка численной устойчивости');
        $history['epochs'][] = ['epoch' => $epoch, 'loss' => $loss, 'validation_mse' => $mse];
        printf("%3d  loss %.8f  validation MSE %.6f\n", $epoch, $loss, $mse);
        if ($mse < $best) {
            $best = $mse;
            $history['best_epoch'] = $epoch;
            $history['best_validation_mse'] = $mse;
            $json = $network->Json();
        }
    }
    $history['model_sha256'] = hash('sha256', $json);
    publish([$model => $json, $log => jsonText($history)], $inputs, $args['force']);
    echo "Best epoch: {$history['best_epoch']}; $model; $log\n";
});
