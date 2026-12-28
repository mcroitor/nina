<?php
declare(strict_types=1);

namespace mc\nina;

use mc\nina\activation\{ReLU, Sigmoid, Softmax, Tanh};
use mc\nina\exception\SerializationException;
use mc\nina\serialization\BinaryModelSerializer;

require_once __DIR__ . '/../src/autoload.php';

// Namespace-local spies for the unqualified JSON calls in the core classes.
function json_encode(...$args)
{
    ++$GLOBALS['encodes'];
    return \json_encode(...$args);
}

function json_decode(...$args)
{
    ++$GLOBALS['decodes'];
    return \json_decode(...$args);
}

function verify(bool $ok, string $message): void
{
    if (!$ok) {
        throw new \RuntimeException($message);
    }
}

function reject(callable $fn, string $case): void
{
    try {
        $fn();
    } catch (SerializationException $e) {
        return;
    }
    throw new \RuntimeException("Accepted $case");
}

function roundTrip(Network $network, ?array $input = null): Network
{
    $serializer = new BinaryModelSerializer();
    $serializer->save($network, 'round.nina', true);
    $copy = $serializer->load('round.nina');
    verify($network->toArray() === $copy->toArray(), 'Architecture, names, activations or DNA');
    foreach ($network->layersInOrder() as $i => $layer) {
        foreach ($layer->cellsInOrder() as $j => $cell) {
            $actual = $copy->GetLayer($i)->GetCell($j)->GetDna();
            foreach ($cell->GetDna() as $key => $weight) {
                verify(pack('e', $weight) === pack('e', $actual[$key]), 'Weight bits');
            }
        }
    }
    if ($input !== null) {
        verify($network->Calculate($input) === $copy->Calculate($input), 'Prediction changed');
    }
    return $copy;
}

function convertModel(string $from, string $to, string $format, bool $success, bool $force = false): string
{
    $cmd = [PHP_BINARY, '-n', '-d', 'serialize_precision=3', __DIR__ . '/../tools/convert_model.php',
        "--input=$from", "--output=$to", "--to=$format"];
    if ($force) {
        $cmd[] = '--force';
    }
    $process = proc_open($cmd, [1 => ['file', 'out', 'w'], 2 => ['file', 'err', 'w']], $pipes);
    $status = proc_close($process);
    $error = file_get_contents('err');
    verify(($status === 0) === $success && file_get_contents('out') === '' && ($success || $error !== ''),
        "CLI $from -> $to: $status $error");
    return $error;
}

function withCrc(string $body): string
{
    return $body . hash('crc32b', $body, true);
}

$cwd = getcwd();
$dir = sys_get_temp_dir() . '/nina serialization ' . bin2hex(random_bytes(10));
verify(mkdir($dir, 0700) && chdir($dir), 'Temporary directory');
try {
    $serializer = new BinaryModelSerializer();
    $fixture = __DIR__ . '/fixtures/serialization/mixed.nina';
    $raw = file_get_contents($fixture);
    verify(strlen($raw) === 84 && bin2hex(substr($raw, -4)) === 'ad296331', 'Fixture');
    $mixed = $serializer->load($fixture);
    verify($mixed->Calculate([2.0, 0.5]) === [1.0, tanh(1.0)], 'Fixture prediction');
    verify(pack('e', $mixed->GetLayer(0)->GetCell(1)->GetDna()[1]) === pack('e', -0.0), 'Negative zero');
    roundTrip($mixed, [2.0, 0.5]);
    verify(file_get_contents('round.nina') === $raw, 'Fixture round trip');
    reject(fn() => $serializer->save($mixed, 'round.nina'), 'overwrite');
    reject(fn() => (new BinaryModelSerializer(maxWeights: 3))->save($mixed, 'round.nina', true), 'weight limit');
    verify(file_get_contents('round.nina') === $raw && !glob('.nina-*'), 'Rollback');
    reject(fn() => (new BinaryModelSerializer(maxBytes: 83))->load($fixture), 'file limit');
    reject(fn() => (new BinaryModelSerializer(maxCells: 1))->load($fixture), 'cell limit');

    $a = new Cell('Я', [1.0], new Sigmoid());
    $b = new Cell('Я', [2.0], new Softmax());
    $l = new Layer('Л', [1 => $a, 0 => $b]);
    $other = new Layer('Л', [new Cell('Я', [1.0, 2.0]), new Cell('Я', [1.0, 0.0], new Tanh())]);
    $ordered = new Network('Сеть', [1 => $l, 0 => $other]);
    $encodes = $decodes = 0;
    $jsonCopy = Network::Load($ordered->Json());
    verify($encodes === 1 && $decodes === 1, 'JSON call count');
    $legacy = new class('L', [$a]) extends Layer {
        public function Json(): string
        {
            return str_replace('"name":"L"', '"name":"override"', parent::Json());
        }
    };
    $customNetwork = new Network('M', [$legacy]);
    verify(Network::Load($customNetwork->Json())->GetLayer(0)->GetName() === 'override', 'Layer JSON override');
    reject(fn() => $serializer->save($customNetwork, 'invalid'), 'layer subclass');
    verify(Cell::Load('{"name":"X","dna":[1]}')->GetActivationFunction() instanceof ReLU, 'Default activation');
    reject(fn() => Network::Load('{"name":"bad","layers":[null]}'), 'null layer');
    reject(fn() => Layer::Load('{"name":"bad","cells":[null]}'), 'null cell');
    reject(fn() => Cell::Load('false'), 'invalid cell');
    foreach ([$jsonCopy, roundTrip($ordered)] as $copy) {
        verify($copy->toArray() === $ordered->toArray() &&
            $copy->GetLayer(0)->Calculate([1.0]) === $l->Calculate([1.0]), 'External order');
    }
    $sparse = new Network('M', [new Layer('L', [4 => $a, 10 => $b])]);
    verify(Network::Load($sparse->Json())->toArray() === roundTrip($sparse)->toArray(), 'Sparse cells');
    $single = new Layer('L', [new Cell('C', [1.0])]);
    roundTrip(new Network('D', array_fill(0, 256, $single)), [0.5]);
    roundTrip(new Network('M', [$single, new Layer('B', [new Cell('X', [1, 2])])]));
    $extremes = [PHP_FLOAT_MAX, -PHP_FLOAT_MAX, PHP_FLOAT_MIN, 5e-324, -0.0, 0.0];
    $keyed = new Network('M', [new Layer('L', [
        new Cell('A', [1 => 1, 0 => 2, -3 => 4, '01' => 5]),
        new Cell('B', $extremes),
        new Cell('C', array_fill(0, 2050, 0.125)),
    ])]);
    roundTrip($keyed);
    $warning = convertModel('round.nina', 'export file.json', 'json', true);
    verify(str_contains($warning, 'нуля'), 'Negative zero warning');
    convertModel('export file.json', 'new.nina', 'nina', true);
    verify($serializer->load('new.nina')->toArray() === $keyed->toArray(), 'Conversion precision');
    convertModel('new.nina', './new.nina', 'json', false, true);
    convertModel('new.nina', 'export file.json', 'json', false);
    $before = file_get_contents('new.nina');
    file_put_contents('bad.json', str_replace('"relu"', '"unknown"', $keyed->Json()));
    convertModel('bad.json', 'new.nina', 'nina', false, true);
    verify(file_get_contents('new.nina') === $before, 'Damaged destination');
    $custom = new Cell('C', [1], new class extends ReLU {});
    reject(fn() => $serializer->save(new Network('M', [new Layer('L', [$custom])]), 'invalid'), 'activation subclass');
    reject(fn() => $serializer->save(new class('N', [$single]) extends Network {}, 'invalid'), 'network subclass');
    verify(!file_exists('invalid'), 'Partial model');

    $bad = static function (string $bytes) use ($serializer): void {
        file_put_contents('bad.nina', $bytes);
        reject(fn() => $serializer->load('bad.nina'), 'malformed binary');
    };
    for ($i = 0; $i < strlen($raw); ++$i) {
        $bad(substr($raw, 0, $i));
    }
    $bad($raw . 'x');
    $bad('NIMG' . pack('CCnNN', 1, 8, 8, 32, 32) . str_repeat("\0", 160));
    $bad(substr_replace($raw, "\0", -1));
    $body = substr($raw, 0, -4);
    // First layer width 2, second width 1 and D=1 instead of 2.
    $bad(withCrc(substr_replace($body, pack('V', 2), 8, 4) . pack('V', 1) . 'B' .
        pack('VV', 1, 1) . 'C' . pack('CCVe', 1, 0, 1, 1.0)));
    verify($serializer->load($fixture)->toArray() === $mixed->toArray(), '1.0 fixture unchanged');
    file_put_contents('nobias.nina', withCrc(substr_replace($body, "\1", 5, 1)));
    verify($serializer->load('nobias.nina')->toArray() === $mixed->toArray(), '1.1 without bias');
    $biasedPath = __DIR__ . '/fixtures/serialization/mixed-bias.nina';
    $biased = $serializer->load($biasedPath);
    roundTrip($biased, [2, 0.5]);
    $bytes = file_get_contents($biasedPath);
    verify(strlen($bytes) === 92 && bin2hex(substr($bytes, -4)) === '2eb59d8c' &&
        file_get_contents('round.nina') === $bytes && $biased->Calculate([2, 0.5]) === [1.25, tanh(1.0)], 'F3 fixture');
    $bad(withCrc(substr($bytes, 0, 57)));
    $bad(substr_replace($bytes, "\0", -1));
    foreach ([[32, "\6"], [53, pack('e', INF)], [53, pack('e', NAN)]] as [$pos, $payload]) {
        $bad(withCrc(substr_replace(substr($bytes, 0, -4), $payload, $pos, strlen($payload))));
    }
    foreach (['0', false, [], INF, NAN] as $invalid) {
        reject(fn() => Cell::fromArray(['name' => 'C', 'dna' => [1], 'bias' => $invalid]), 'invalid JSON bias');
    }
    $withKeys = new Network('N', [new Layer('L', [
        new Cell('A', [-1 => 1.0, '01' => 0.5], null, -0.0), new Cell('B', [1], null, 0.0)
    ])]);
    $copy = roundTrip($withKeys);
    verify(pack('e', $copy->GetLayer(0)->GetCell(0)->getBias()) === pack('e', -0.0), 'Bias sign');
    convertModel('round.nina', 'bias.json', 'json', true);
    convertModel('bias.json', 'bias.nina', 'nina', true);
    verify($serializer->load('bias.nina')->toArray() === $withKeys->toArray(), 'Bias conversion');
    foreach ([[0, 'NIMG'], [4, "\2"], [5, "\2"], [6, "\1"], [8, pack('V', 0)],
        [12, pack('V', -1)], [16, ' '], [22, pack('V', 0)], [31, "\5"], [32, "\2"],
        [33, pack('V', -1)], [37, pack('e', INF)], [37, pack('e', NAN)]] as [$pos, $bytes]) {
        $bad(withCrc(substr_replace($body, $bytes, $pos, strlen($bytes))));
    }
    foreach ([[0, '1', '1'], [0, '0', '1'], [0, '-0', '1'], [0, '01', '1'], [1, '2', 'x'],
        [0, '9223372036854775808', '1'], [2, 'x', 'y']] as [$type, $first, $second]) {
        $dna = '';
        foreach ([$first, $second] as $key) {
            $dna .= pack('CV', $type, strlen($key)) . $key . pack('e', 1.0);
        }
        $bad(withCrc(substr($body, 0, 32) . "\1" . pack('V', 2) . $dna . substr($body, 53)));
    }
    echo "Serialization OK\n";
} finally {
    chdir($cwd);
    foreach (new \FilesystemIterator($dir) as $item) {
        unlink($item->getPathname());
    }
    rmdir($dir);
}
