<?php
declare(strict_types=1);

namespace NinaImage;

use InvalidArgumentException;
use RuntimeException;
use Throwable;

require_once __DIR__ . '/../../src/autoload.php';

function check(bool $ok, string $message): void
{
    if (!$ok) {
        throw new RuntimeException($message);
    }
}

/** A null default means required, a boolean means a flag. */
function command(string $description, array $options, callable $run): void
{
    global $argv;
    $args = array_slice($argv, 1);
    $usage = 'php ' . basename($argv[0]);
    foreach ($options as $key => $default) {
        $usage .= $default === null ? " --$key=PATH" :
            (is_bool($default) ? " [--$key]" : " [--$key=$default]");
    }
    if ($args === ['--help']) {
        echo "$description\n$usage [--help]\n";
        return;
    }
    try {
        $seen = [];
        foreach ($args as $arg) {
            $parts = explode('=', $arg, 2);
            $key = substr($parts[0], 2);
            if (!str_starts_with($arg, '--') || !array_key_exists($key, $options) || isset($seen[$key])) {
                throw new InvalidArgumentException("Неизвестный или повторный аргумент: $arg");
            }
            $seen[$key] = true;
            $value = $parts[1] ?? null;
            $default = $options[$key];
            $valid = match (true) {
                is_bool($default) => $value === null,
                is_int($default) => preg_match('/^[0-9]{1,10}$/D', $value ?? '') &&
                    (int)$value >= ($key === 'seed' ? 0 : 1) &&
                    (int)$value <= ($key === 'epochs' ? 10000 : 4294967295),
                is_float($default) => is_numeric($value) && (float)$value > 0 && (float)$value <= 1,
                $key === 'profile' => isset(PROFILES[$value]),
                default => trim($value ?? '') !== '' && !str_contains($value, '://'),
            };
            if (!$valid) {
                throw new InvalidArgumentException("Неверное значение: $arg");
            }
            $options[$key] = match (true) {
                is_bool($default) => true,
                is_int($default) => (int)$value,
                is_float($default) => (float)$value,
                default => $value,
            };
        }
        foreach ($options as $key => $value) {
            if ($value === null) {
                throw new InvalidArgumentException("Требуется --$key");
            }
        }
    } catch (InvalidArgumentException $e) {
        fwrite(STDERR, $e->getMessage() . "\n$usage\n");
        exit(2);
    }
    try {
        ini_set('display_errors', 'stderr');
        check(PHP_INT_SIZE >= 8, 'Требуется 64-битный PHP');
        $run($options);
    } catch (Throwable $e) {
        fwrite(STDERR, "Ошибка: {$e->getMessage()}\n");
        exit(1);
    }
}

function jsonText(array $data): string
{
    return json_encode($data, JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR | JSON_UNESCAPED_SLASHES) . "\n";
}

function readFileLimited(string $path, int $limit): string
{
    check(is_file($path), "Файл не найден: $path");
    $data = @file_get_contents($path, false, null, 0, $limit + 1);
    check($data !== false && strlen($data) <= $limit, "Ошибка чтения или превышен лимит: $path");
    return $data;
}

/**
 * Bound the number of PHP arrays and entries before json_decode allocates them.
 * Count punctuation even inside strings: this conservative limit is for our own
 * model (86,016 weights at most) and training log (10,000 epochs at most).
 */
function checkJsonBudget(string $raw, int $arrays, int $separators): void
{
    check(substr_count($raw, '{') + substr_count($raw, '[') <= $arrays &&
        substr_count($raw, ',') <= $separators, 'Превышен лимит сложности JSON');
}

function pgmFiles(string $dir): array
{
    check(is_dir($dir), "Нет каталога: $dir");
    $paths = [];
    foreach (new \FilesystemIterator($dir) as $file) {
        if ($file->isFile() && strtolower($file->getExtension()) === 'pgm') {
            check(count($paths) < 4096, 'Превышен лимит 4096 изображений на каталог');
            $paths[] = $file->getPathname();
        }
    }
    check($paths !== [], "Нет файлов PGM: $dir");
    sort($paths, SORT_STRING);
    return $paths;
}

function historyPath(string $model): string
{
    return preg_replace('/\.(json|nina)$/iD', '', $model) . '.history.json';
}

function guardOutput(string $path, array $inputs, bool $force): void
{
    check(!is_link($path), "Ссылка недопустима: $path");
    if (!file_exists($path)) {
        return;
    }
    check($force && is_file($path), "Путь занят: $path (для замены файла укажите --force)");
    $target = stat($path);
    check($target !== false && $target['nlink'] === 1, "Небезопасная замена: $path");
    foreach ($inputs as $input) {
        $a = realpath($path);
        $b = realpath($input);
        if ($b !== false) {
            check(PHP_OS_FAMILY === 'Windows' ? strcasecmp($a, $b) !== 0 : $a !== $b,
                "Результат совпадает со входом: $path");
        }
    }
}

/** Stage all bytes before publishing. Back up existing targets for rollback on an I/O failure. */
function publish(array $files, array $inputs, bool $force): void
{
    $staged = $backups = $done = [];
    try {
        foreach ($files as $path => $data) {
            $path = (string)$path;
            guardOutput($path, $inputs, $force);
            $dir = dirname($path);
            check(is_dir($dir) || @mkdir($dir, 0777, true), "Не создать каталог: $dir");
            $temp = $dir . '/.nina-' . bin2hex(random_bytes(12));
            if ($data instanceof BestModel) {
                $data->stage($temp);
                $staged[$path] = $temp;
                continue;
            }
            $handle = @fopen($temp, 'xb');
            check($handle !== false, "Не создать файл в $dir");
            $staged[$path] = $temp;
            try {
                check(fwrite($handle, $data) === strlen($data) && fflush($handle), "Ошибка записи: $path");
            } finally {
                fclose($handle);
            }
        }
        foreach ($staged as $path => $temp) {
            $path = (string)$path;
            clearstatcache();
            guardOutput($path, $inputs, $force);
            if (file_exists($path)) {
                check(@rename($path, "$temp.old"), "Не сохранить прежний файл: $path");
                $backups[$path] = "$temp.old";
            }
            check(@rename($temp, $path), "Не записать файл: $path");
            $done[] = $path;
        }
    } catch (Throwable $e) {
        foreach ($done as $path) {
            @unlink($path);
        }
        foreach ($backups as $path => $old) {
            if (!@rename($old, (string)$path)) {
                fwrite(STDERR, "Резервная копия: $old\n");
            }
        }
        throw $e;
    } finally {
        foreach ($staged as $temp) {
            if (is_file($temp)) {
                @unlink($temp);
            }
        }
    }
    foreach ($backups as $old) {
        @unlink($old);
    }
}
