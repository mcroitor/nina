<?php
declare(strict_types=1);

namespace NinaBench;

function tableValue(int|float|string|null $value): string
{
    if ($value === null) {
        return 'N/A';
    }
    return is_float($value) ? sprintf('%.9g', $value) : (string) $value;
}

function grid(array $headers, array $rows): string
{
    $rows = array_map(static fn($row) => array_map(__NAMESPACE__ . '\\tableValue', $row), $rows);
    $widths = array_map('strlen', $headers);
    foreach ($rows as $row) {
        foreach ($row as $i => $value) {
            $widths[$i] = max($widths[$i], strlen($value));
        }
    }
    $lines = [];
    foreach ([$headers, ...$rows] as $index => $row) {
        foreach ($row as $i => $value) {
            $row[$i] = str_pad($value, $widths[$i], ' ', $i === 0 ? STR_PAD_RIGHT : STR_PAD_LEFT);
        }
        $lines[] = implode(' | ', $row);
        if (!$index) {
            $lines[] = implode('-+-', array_map(static fn($n) => str_repeat('-', $n), $widths));
        }
    }
    return implode(PHP_EOL, $lines) . PHP_EOL;
}

function renderTable(array $report): string
{
    $mode = $report['config']['mode'];
    $pairs = $report['pairs_per_phase'];
    $title = "NiNa | $mode | PHP {$report['runtime']['php']}";
    $sample = $report['sample'] ?? $report['raw']['AB'][0]['right'];
    if ($mode === 'average') {
        $title .= PHP_EOL . 'Averaging: ';
        if ($pairs) {
            $title .= $report['raw']['AB'][0]['left']['averaging_kernel'] . ' -> ';
        }
        $title .= $sample['averaging_kernel'];
    }
    $rows = [];
    if ($mode === 'diagnose') {
        foreach ($sample['training'] as $key => $calls) {
            $rows[] = [$key, $sample['layer'][$key], $calls, $sample['probe_control'][$key]];
        }
        return $title . PHP_EOL . grid(['Counter', 'Layer', 'Training', 'Control'], $rows);
    }
    if ($mode === 'cow' && !$pairs) {
        foreach ($sample as $key => $bytes) {
            [$path, $n, $state, $optimizer] = array_pad(explode('.', $key), 4, 'control');
            if ($state === 'free') {
                $rows[] = ["$path / $optimizer", $n, $bytes, $sample[str_replace('.free', '.held', $key)]];
            }
        }
        return $title . PHP_EOL . grid(['Path', 'Weights', 'Free (B)', 'Held (B)'], $rows);
    }
    if ($mode === 'cow') {
        $title .= ' | write peak in bytes';
    } else {
        $work = $sample['work'];
        $title .= " | {$work['units']} units | peak: {$sample['peak_scope']}";
        if ($work['epochs']) {
            $title .= " | epochs: {$work['epochs']} | loss: " . tableValue($work['loss']);
            if ($work['target_reached'] !== null) {
                $title .= $work['target_reached'] ? ' | target reached' : ' | target missed';
            }
        }
        if (!$pairs && isset($sample['energy']['reason'])) {
            $title .= PHP_EOL . 'Energy: ' . $sample['energy']['reason'];
        } elseif ($pairs && !isset($report['comparison']['joules'])) {
            $title .= PHP_EOL . 'Energy: ' . ($report['config']['energy'] ? 'incomplete series' : 'V4 not requested');
        }
    }
    if (!$pairs) {
        foreach ($sample['metrics'] as $metric => $value) {
            $rows[] = [$metric, $value];
        }
        return $title . PHP_EOL . grid(['Metric', 'Value'], $rows);
    }
    $title .= PHP_EOL . "$pairs pairs per phase";
    foreach ($report['revisions'] as $side => $rev) {
        $title .= " | $side: " . substr($rev['commit'] ?? 'unknown', 0, 10) . ($rev['source_dirty'] ? '*' : '');
    }
    foreach ($report['comparison'] as $metric => $stats) {
        $rows[] = [
            $metric, $stats['before']['median'], $stats['after']['median'], $stats['paired_delta'],
            $stats['percent'] === null ? null : sprintf('%+.2f', $stats['percent']),
            $stats['threshold'], $stats['result'],
        ];
    }
    return $title . PHP_EOL . grid(['Metric', 'Median A', 'Median B', 'Delta', 'Delta %', 'Threshold', 'Result'], $rows);
}
