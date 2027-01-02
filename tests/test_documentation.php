<?php
declare(strict_types=1);

require_once __DIR__ . '/../src/autoload.php';

$root = dirname(__DIR__);
$api = file_get_contents($root . '/docs/ru/api.md');
preg_match_all('/^```signatures\R(.*?)^```/ms', $api, $blocks);
$checked = 0;
$shortType = static function (?ReflectionType $type): string {
    return preg_replace('~(?:[a-zA-Z_]\w*\\\\)+~', '', (string) $type);
};
foreach ($blocks[1] as $block) {
    foreach (preg_split('/\R/', trim($block)) as $line) {
        [$class, $method] = explode('::', strstr($line, '(', true));
        $ref = new ReflectionMethod('mc\\nina\\' . $class, $method);
        $params = [];
        foreach ($ref->getParameters() as $parameter) {
            $default = '';
            if ($parameter->isDefaultValueAvailable()) {
                $value = $parameter->getDefaultValue();
                $default = ' = ' . ($value === null ? 'null' : var_export($value, true));
            }
            $params[] = $shortType($parameter->getType()) . ' $' . $parameter->name . $default;
        }
        $signature = "$class::{$ref->name}(" . implode(', ', $params) . ')';
        if ($ref->hasReturnType()) {
            $return = $shortType($ref->getReturnType());
            $signature .= ': ' . ($return === 'self' ? $ref->getDeclaringClass()->getShortName() : $return);
        }
        if (!$ref->isPublic() || $line !== $signature) {
            throw new RuntimeException("docs/ru/api.md: $line\nPHP: $signature");
        }
        ++$checked;
    }
}

$codes = 0;
$guide = file_get_contents("$root/docs/exceptions.md");
preg_match_all('/^\| (\w+Exception) \| (.+) \|/m', $guide, $rows, PREG_SET_ORDER);
foreach ($rows as [, $class, $entries]) {
    $expectedCodes = [];
    foreach (explode(', ', $entries) as $entry) {
        [$name, $code] = explode(':', $entry);
        $expectedCodes[$name] = (int) $code;
    }
    $ref = new ReflectionClass('mc\\nina\\exception\\' . $class);
    foreach ($ref->getMethods(ReflectionMethod::IS_STATIC) as $method) {
        if (!$method->isPublic() || !in_array((string) $method->getReturnType(), ['self', $ref->name], true)) {
            continue;
        }
        $args = [];
        foreach ($method->getParameters() as $p) {
            if ($p->isOptional()) {
                break;
            }
            $args[] = match ((string) $p->getType()) {
                'string' => 'sample', 'array' => [1], default => 1,
            };
        }
        $error = $method->invokeArgs(null, $args);
        if (($expectedCodes[$method->name] ?? null) !== $error->getCode()
            || $error->getSeverity() !== ($class === 'ValidationException' ? 'warning' : 'error')) {
            throw new RuntimeException("docs/exceptions.md: $class::{$method->name}");
        }
        unset($expectedCodes[$method->name]);
        ++$codes;
    }
    if ($expectedCodes) {
        throw new RuntimeException("Unknown exception factory in $class");
    }
}

preg_match('/^```json\R(.*?)^```/ms', file_get_contents("$root/docs/api.md"), $config);
if (json_decode($config[1], true, flags: JSON_THROW_ON_ERROR) !== (new mc\nina\text\HashingEncoder())->toArray()) {
    throw new RuntimeException('docs/api.md: default encoder configuration differs');
}

$linkChecks = ['todo.md', 'CHANGELOG.md', 'benchmarks/README.md', 'examples/digit_recognition/README.md',
    'examples/letter_recognition/README_unified.md'];
$files = ['QUICKSTART.md', ...$linkChecks];
foreach (new RecursiveIteratorIterator(new RecursiveDirectoryIterator("$root/docs")) as $item) {
    if ($item->getExtension() === 'md') {
        $files[] = str_replace('\\', '/', substr($item->getPathname(), strlen($root) + 1));
    }
}
$links = 0;
$broken = [];
$examples = 0;
foreach ($files as $file) {
    $doc = str_replace("\r\n", "\n", file_get_contents("$root/$file"));
    $prose = preg_replace('/^```.*?^```[ \t]*$/ms', '', $doc);
    preg_match_all('~\]\(([^)\s]+)\)~', $prose, $matches);
    foreach ($matches[1] as $link) {
        if (preg_match('~^[a-z]+:~i', $link)) {
            continue;
        }
        ++$links;
        [$path, $anchor] = array_pad(explode('#', $link, 2), 2, '');
        $target = $path === '' ? "$root/$file" : "$root/" . dirname($file) . "/$path";
        if (!file_exists($target)) {
            $broken[] = "$file: $link";
        } elseif ($anchor !== '') {
            preg_match_all('/^#{1,6} (.+)$/m', file_get_contents($target), $headers);
            foreach ($headers[1] as $header) {
                $slug = preg_replace('/[^\pL\pN _-]/u', '', trim($header));
                if (preg_match('~^' . preg_quote(rawurldecode($anchor), '~') . '$~iu', str_replace(' ', '-', $slug))) {
                    continue 2;
                }
            }
            $broken[] = "$file: $link";
        }
    }
    if (in_array($file, $linkChecks, true) || str_contains($file, '/roadmap/')) {
        continue;
    }
    preg_match_all('/^```php\n((?:(?!^```).)*)^```\n\n```text\n((?:(?!^```).)*)^```/ms', $doc, $cases, PREG_SET_ORDER);
    if (count($cases) !== substr_count($doc, '```php')) {
        throw new RuntimeException("Missing expected output in $file");
    }
    foreach ($cases as [, $code, $expected]) {
        $process = proc_open([PHP_BINARY, '-d', 'error_reporting=-1'], [
            ['pipe', 'r'], ['pipe', 'w'], ['pipe', 'w'],
        ], $pipes, $root);
        if (!is_resource($process)) {
            throw new RuntimeException("Cannot run PHP for $file");
        }
        fwrite($pipes[0], $code);
        fclose($pipes[0]);
        $output = str_replace("\r\n", "\n", stream_get_contents($pipes[1]));
        fclose($pipes[1]);
        $errors = stream_get_contents($pipes[2]);
        fclose($pipes[2]);
        if (proc_close($process) !== 0 || $errors !== '' || $output !== $expected) {
            throw new RuntimeException("$file: expected $expected\nActual: $output\n$errors");
        }
        ++$examples;
    }
}
if ($broken) {
    throw new RuntimeException(implode("\n", $broken));
}
if ($checked < 68 || $examples < 13 || $codes < 23) {
    throw new RuntimeException('Missing API signatures, exception codes or examples');
}
echo "Documentation: ", count($files), " files, $links links, $checked signatures, $codes codes, $examples examples passed\n";
