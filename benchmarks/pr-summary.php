<?php
declare(strict_types=1);

// Сводка для GitHub Actions. Исходные пары остаются в JSON.
echo "\n## Предварительные измерения на GitHub Actions\n\n";
echo "V3: `not_run` — для приёмки нужен контролируемый стенд.\n\n";
echo "| Сценарий | Время A → B, мс | Δ времени | Пик PHP A → B, МиБ | Δ пика | Энергия CPU Package A → B, Дж |\n";
echo "|---|---:|---:|---:|---:|---:|\n";

function medians(array $metric, float $scale = 1): string
{
    return sprintf('%.3f → %.3f', $metric['before']['median'] / $scale, $metric['after']['median'] / $scale);
}

function delta(string $name, array $metric): string
{
    if ($metric['result'] === 'regression') {
        fwrite(STDERR, "::warning::$name: возможная регрессия\n");
    }
    return sprintf('%+.2f%% (%s)', $metric['percent'], $metric['result']);
}

$energy = [];
foreach (['predict', 'train-1', 'train-2', 'train-32', 'train-whole'] as $name) {
    $report = json_decode(file_get_contents("$argv[1]/$name.json"), true, 512, JSON_THROW_ON_ERROR);
    $metrics = $report['comparison'];
    if (count($report['arithmetic'] ?? []) > 1) {
        $mixed = true;
    }
    $time = $metrics['ns'];
    $peak = $metrics['peak_mib'];
    $joules = isset($metrics['joules']) ? medians($metrics['joules']) : '—';
    foreach ($report['raw'] as $pairs) {
        foreach ($pairs as $pair) {
            foreach (['left', 'right'] as $side) {
                $energy[$pair[$side]['energy']['status']] = true;
            }
        }
    }
    printf("| %s | %s | %s | %s | %s | %s |\n", $name, medians($time, 1e6),
        delta("$name, время", $time), medians($peak), delta("$name, память", $peak), $joules);
}
if (isset($mixed)) {
    echo "\nРазная арифметика: сопоставлены объёмы работы. Точность и сходимость — в arithmetic.json.\n";
}
echo "\nA: `{$report['revisions']['A']['commit']}`, B: `{$report['revisions']['B']['commit']}`.\n\n";
echo "Δ — медиана парных разностей относительно медианы A. `inconclusive` — в пределах разброса A/A.\n\n";
if (isset($energy['failed'])) {
    echo "V4: `failed` — ошибка аппаратного счётчика, см. JSON.\n";
} elseif (isset($energy['not_run'])) {
    echo "V4: `not_run` — нет доступных показаний для полной серии.\n";
} else {
    echo "V4: `not_run` — показания получены, условия аппаратного стенда не проверены.\n";
}
