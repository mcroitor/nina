<?php
declare(strict_types=1);

use mc\nina\Network;
use mc\nina\serialization\{BinaryModelSerializer, ModelFile};

require_once __DIR__ . '/../src/autoload.php';

const USAGE = 'php tools/convert_model.php --input=PATH --output=PATH --to=json|nina [--force]';

function options(array $args): array
{
    $options = [];
    foreach ($args as $arg) {
        if ($arg === '--force') {
            $key = 'force';
            $value = true;
        } elseif (preg_match('/^--(input|output|to)=(.+)$/D', $arg, $m)) {
            [, $key, $value] = $m;
        } else {
            throw new InvalidArgumentException(USAGE);
        }
        if (isset($options[$key])) {
            throw new InvalidArgumentException(USAGE);
        }
        $options[$key] = $value;
    }
    if (!isset($options['input'], $options['output']) || !in_array($options['to'] ?? '', ['json', 'nina'], true)) {
        throw new InvalidArgumentException(USAGE);
    }
    return $options + ['force' => false];
}

function fields($record, array $required, array $optional = []): void
{
    if (!is_array($record) || array_diff($required, array_keys($record))
        || array_diff(array_keys($record), $required, $optional)
        || !is_string($record['name']) || trim($record['name']) !== $record['name']) {
        throw new RuntimeException('Неподдерживаемая структура модели JSON');
    }
}

function importJson(string $path): Network
{
    $raw = @file_get_contents($path, false, null, 0, 16777217);
    if ($raw === false || strlen($raw) > 16777216 || substr_count($raw, ',') > 650000
        || substr_count($raw, '[') + substr_count($raw, '{') > 80000) {
        throw new RuntimeException('Ошибка чтения или превышен лимит JSON');
    }
    $data = json_decode($raw, true, 16, JSON_THROW_ON_ERROR);
    fields($data, ['name', 'layers']);
    if (!is_array($data['layers'])) {
        throw new RuntimeException('Ожидаются слои');
    }
    foreach ($data['layers'] as $layer) {
        fields($layer, ['name', 'cells']);
        if (!is_array($layer['cells'])) {
            throw new RuntimeException('Ожидаются нейроны');
        }
        foreach ($layer['cells'] as $cell) {
            fields($cell, ['name', 'dna'], ['activation', 'bias']);
            if (array_key_exists('activation', $cell) && (!is_string($cell['activation'])
                || !in_array(strtolower($cell['activation']), ['relu', 'sigmoid', 'tanh', 'softmax'], true))) {
                throw new RuntimeException('Неизвестная активация');
            }
            if (!is_array($cell['dna'])) {
                throw new RuntimeException('Неверная DNA');
            }
            foreach ($cell['dna'] as $value) {
                if ((!is_float($value) && !is_int($value)) || !is_finite($value)) {
                    throw new RuntimeException('Недопустимый вес');
                }
            }
        }
    }
    try {
        return Network::fromArray($data);
    } catch (Throwable $e) {
        throw new RuntimeException('Неверная архитектура JSON');
    }
}

function exportJson(Network $network): string
{
    $precision = ini_get('serialize_precision');
    try {
        ini_set('serialize_precision', '-1');
        $json = $network->Json();
    } finally {
        ini_set('serialize_precision', (string)$precision);
    }
    $copy = Network::Load($json);
    $lostZero = false;
    foreach ($network->layersInOrder() as $i => $layer) {
        foreach ($layer->cellsInOrder() as $j => $cell) {
            $restored = $copy->GetLayer($i)->GetCell($j);
            $bias = $cell->getBias();
            if ($bias !== $restored->getBias()) {
                throw new RuntimeException('JSON изменяет смещение');
            }
            if ($bias === 0.0 && pack('e', $bias) !== pack('e', $restored->getBias())) {
                $lostZero = true;
            }
            $dna = $restored->GetDna();
            if ($dna !== $cell->GetDna()) {
                throw new RuntimeException('JSON изменяет веса или ключи DNA');
            }
            foreach ($cell->GetDna() as $key => $weight) {
                if ($weight == 0 && pack('e', $weight) !== pack('e', $dna[$key])) {
                    $lostZero = true;
                }
            }
        }
    }
    if ($lostZero) {
        fwrite(STDERR, "Предупреждение: при чтении JSON теряется знак отрицательного нуля.\n");
    }
    return $json;
}

if ($argc === 2 && $argv[1] === '--help') {
    echo USAGE . "\nJSON требует UTF-8; знак нуля и исходное написание чисел могут потеряться.\n";
    exit(0);
}
try {
    $opts = options(array_slice($argv, 1));
    $input = $opts['input'];
    $output = $opts['output'];
    if (str_contains($input, '://') || str_contains($output, '://') || !is_file($input) || is_link($output)) {
        throw new RuntimeException('Недопустимый путь');
    }
    if (file_exists($output)) {
        $a = realpath($input);
        $b = realpath($output);
        if (!$a || !$b || !$opts['force'] || stat($output)['nlink'] !== 1
            || (PHP_OS_FAMILY === 'Windows' ? strcasecmp($a, $b) === 0 : $a === $b)) {
            throw new RuntimeException('Совпадение путей или занятый выходной файл');
        }
    }
    $binary = new BinaryModelSerializer();
    if ($opts['to'] === 'nina') {
        $binary->save(importJson($input), $output, $opts['force']);
    } else {
        $json = exportJson($binary->load($input));
        ModelFile::write($output, $opts['force'], static function ($out) use ($json) {
            if (fwrite($out, $json) !== strlen($json)) {
                throw new RuntimeException('Ошибка записи JSON');
            }
        });
    }
} catch (Throwable $e) {
    fwrite(STDERR, $e->getMessage() . "\n");
    exit($e instanceof InvalidArgumentException ? 2 : 1);
}
