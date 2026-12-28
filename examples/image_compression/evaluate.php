<?php
declare(strict_types=1);

namespace NinaImage;

require_once __DIR__ . '/metrics.php';

command('Сравнение среднего блока, сети и контейнера', [
    'model' => null, 'data' => null, 'out' => null, 'force' => false,
], function (array $args): void {
    $paths = pgmFiles($args['data']);
    $log = historyPath($args['model']);
    $inputs = [$args['model'], $log, ...$paths];
    guardOutput($args['out'], $inputs, $args['force']);
    $codec = Codec::load($args['model']);
    $digest = bin2hex($codec->digest);
    $seed = null;
    if (is_file($log) && filesize($log) <= 4194304) {
        $raw = readFileLimited($log, 4194304);
        checkJsonBudget($raw, 12000, 50000);
        $history = json_decode($raw, true, 16);
        if (($history['model_sha256'] ?? null) === $digest) {
            $seed = $history['parameters']['seed'] ?? null;
        }
        unset($history, $raw);
    }
    $rows = [];
    foreach ($paths as $path) {
        $rows[] = evaluateFile($codec, $path);
    }
    $total = summary($rows, $codec->modelBytes);
    $report = [
        'nina' => NINA_VERSION, 'php' => PHP_VERSION, 'profile' => $codec->profile,
        'seed' => $seed, 'model_sha256' => $digest, 'model_bytes' => $codec->modelBytes,
        'images' => count($rows), 'peak_php_bytes' => memory_get_peak_usage(false),
        'timing' => 'Includes temporary container write/flush and read; excludes PGM I/O, training and model load',
        'files' => $rows, 'summary' => $total,
    ];
    publish([$args['out'] => jsonText($report)], $inputs, $args['force']);
    echo "File             mean MSE/dB      float MSE/dB       nina MSE/dB      bytes   enc ms   dec ms\n";
    foreach ([...$rows, $total] as $row) {
        printf("%-14s", $row['file']);
        foreach ($row['quality'] as $q) {
            printf(" %9.2f/%6s", $q['mse'], $q['exact'] ? 'exact' : sprintf('%.2f', $q['psnr_db']));
        }
        printf(" %9d %8.2f %8.2f\n", $row['bytes']['container'], $row['encode_ns'] / 1e6, $row['decode_ns'] / 1e6);
    }
    printf("Raster/container: %.3f; including model (%d B): %.4f; PGM/container: %.3f\n",
        $total['ratios']['raster_to_container'], $codec->modelBytes,
        $total['ratios']['raster_to_container_and_model'], $total['ratios']['pgm_to_container']);
});
