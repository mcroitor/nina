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
                verify(is_int($weight) && $weight === $actual[$key], 'Weight byte');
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
    // Frozen NINA 2.1 and 2.2 fixtures: keep the bytes independent of the writer.
    $fixture = 'mixed.nina';
    $body = "NINA\2\1\0\0" . pack('VV', 1, 1) . 'M' . pack('V', 1) . 'L' . pack('V', 2)
        . pack('V', 1) . 'A' . pack('CCVCCC', 1, 2, 2, 1, 0, 0)
        . pack('V', 1) . 'B' . pack('CCVCCC', 3, 2, 2, 0, 1, 0);
    $raw = withCrc($body);
    file_put_contents($fixture, $raw);
    $mixed = $serializer->load($fixture);
    $expected21 = new Network('M', [new Layer('L', [
        new Cell('A', [1, 0], new ReLU()),
        new Cell('B', [0, 1], new Tanh()),
    ])]);
    verify($mixed->toArray() === $expected21->toArray(), 'NINA 2.1 decoding');
    verify($mixed->Calculate([2, 0]) === [2, 0], 'Fixture prediction');
    roundTrip($expected21, [2, 0]);
    verify(file_get_contents('round.nina') === $raw, 'NINA 2.1 encoding');
    reject(fn() => $serializer->save($mixed, 'round.nina'), 'overwrite');
    reject(fn() => (new BinaryModelSerializer(maxWeights: 3))->save($mixed, 'round.nina', true), 'weight limit');
    verify(file_get_contents('round.nina') === $raw && !glob('.nina-*'), 'Rollback');
    reject(fn() => (new BinaryModelSerializer(maxBytes: strlen($raw) - 1))->load($fixture), 'file limit');
    reject(fn() => (new BinaryModelSerializer(maxCells: 1))->load($fixture), 'cell limit');

    // 2.2: unsigned Sigmoid (shift 30), signed Softmax (shift 1, zero point 128).
    $raw22 = withCrc("NINA\2\2\0\0" . pack('VV', 1, 1) . 'N' . pack('V', 1) . 'L' . pack('V', 2)
        . pack('V', 1) . 'U' . pack('CCVCCCC', 2, 0x7a, 3, 255, 128, 0, 255)
        . pack('V', 1) . 'S' . pack('CCVCCCC', 4, 0x86, 3, 0, 128, 255, 7));
    file_put_contents('mixed22.nina', $raw22);
    $expected22 = new Network('N', [new Layer('L', [
        new Cell('U', [255, 128, 0], new Sigmoid(), bias: 255, shift: 30),
        Cell::fromSignedWeights('S', [-128, 0, 127], new Softmax(), bias: 7, shift: 1),
    ])]);
    verify($serializer->load('mixed22.nina')->toArray() === $expected22->toArray(), 'NINA 2.2 decoding');
    $serializer->save($expected22, 'written22.nina');
    verify(file_get_contents('written22.nina') === $raw22, 'NINA 2.2 encoding');

    $a = new Cell('Я', [1], new Sigmoid());
    $b = new Cell('Я', [2], new Softmax());
    $l = new Layer('Л', [1 => $a, 0 => $b]);
    $other = new Layer('Л', [new Cell('Я', [1, 2]), new Cell('Я', [1, 0], new Tanh())]);
    $ordered = new Network('Сеть', [1 => $l, 0 => $other]);
    $encodes = $decodes = 0;
    $jsonCopy = Network::Load($ordered->Json());
    verify($encodes === 1 && $decodes === 1, 'JSON call count');
    $cells = \json_decode($expected22->Json(), true, flags: JSON_THROW_ON_ERROR)['layers'][0]['cells'];
    verify(array_column($cells, 'format') === ['nina-wide-2.1', 'nina-signed-2.2'], 'JSON format markers');
    $legacy = new class('L', [$a]) extends Layer {
        public function Json(): string
        {
            return str_replace('"name":"L"', '"name":"override"', parent::Json());
        }
    };
    $customNetwork = new Network('M', [$legacy]);
    verify(Network::Load($customNetwork->Json())->GetLayer(0)->GetName() === 'override', 'Layer JSON override');
    reject(fn() => $serializer->save($customNetwork, 'invalid'), 'layer subclass');
    reject(fn() => Cell::Load('{"name":"X","dna":[1]}'), 'Unversioned cell');
    reject(fn() => Network::Load('{"name":"bad","layers":[null]}'), 'null layer');
    reject(fn() => Layer::Load('{"name":"bad","cells":[null]}'), 'null cell');
    reject(fn() => Cell::Load('false'), 'invalid cell');
    foreach ([$jsonCopy, roundTrip($ordered)] as $copy) {
        verify($copy->toArray() === $ordered->toArray() &&
            $copy->GetLayer(0)->Calculate([1.0]) === $l->Calculate([1.0]), 'External order');
    }
    $sparse = new Network('M', [new Layer('L', [4 => $a, 10 => $b])]);
    verify(Network::Load($sparse->Json())->toArray() === roundTrip($sparse)->toArray(), 'Sparse cells');
    $single = new Layer('L', [new Cell('C', [1])]);
    roundTrip(new Network('D', array_map(fn() => new Layer('L', [new Cell('C', [1])]), range(1, 256))), [1]);
    roundTrip(new Network('M', [$single, new Layer('B', [new Cell('X', [1])])]));
    roundTrip(new Network('chunk', [new Layer('L', [new Cell('C', array_fill(0, 2050, 128))])]));
    reject(fn() => Network::fromArray(['name' => [1], 'layers' => [$single->toArray()]]), 'invalid network name');
    reject(fn() => Layer::fromArray(['name' => 'L', 'cells' => 5]), 'invalid cell collection');
    reject(fn() => Cell::fromArray(['dna' => ['x' => 1]] + $a->toArray()), 'keyed JSON DNA');
    $dense = new Network('0', [new Layer('0', [
        new Cell('0', [1, 2, 4, 5]),
        new Cell('B', [0, 255, 1, 254]),
    ])]);
    roundTrip($dense, [1, 0, 1, 0]);
    $warning = convertModel('round.nina', 'export file.json', 'json', true);
    verify($warning === '', 'Unexpected conversion warning');
    convertModel('export file.json', 'new.nina', 'nina', true);
    verify($serializer->load('new.nina')->toArray() === $dense->toArray(), 'Conversion precision');
    convertModel('new.nina', './new.nina', 'json', false, true);
    convertModel('new.nina', 'export file.json', 'json', false);
    $before = file_get_contents('new.nina');
    file_put_contents('bad.json', str_replace('"relu"', '"unknown"', $dense->Json()));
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
        pack('VV', 1, 1) . 'C' . pack('CCVCC', 1, 2, 1, 1, 0)));
    foreach ([null, '0', false, [], INF, NAN, 0.0, 0.5, -1, 256] as $invalid) {
        $valid = (new Cell('C', [1]))->toArray();
        reject(fn() => Cell::fromArray(['dna' => [$invalid]] + $valid), 'invalid JSON weight');
        reject(fn() => Cell::fromArray(['bias' => $invalid] + $valid), 'invalid JSON bias');
        reject(fn() => Cell::fromArray(['shift' => $invalid] + $valid), 'invalid JSON shift');
    }
    $shifted = new Network('N', [new Layer('L', [
        new Cell('A', [1, 128], null, 0, 30), new Cell('B', [1, 255], null, 255, 4)
    ])]);
    $copy = roundTrip($shifted);
    verify($copy->GetLayer(0)->GetCell(0)->getBias() === 0, 'Zero bias');
    convertModel('round.nina', 'bias.json', 'json', true);
    convertModel('bias.json', 'bias.nina', 'nina', true);
    verify($serializer->load('bias.nina')->toArray() === $shifted->toArray(), 'Bias conversion');
    foreach ([[0, 'NIMG'], [4, "\1"], [5, "\0"], [5, "\2"], [6, "\1"], [8, pack('V', 0)],
        [12, pack('V', -1)], [16, ' '], [22, pack('V', 0)], [31, "\5"], [32, "\4"],
        [32, chr(2 | (31 << 2))], [33, pack('V', -1)], [46, "\0"]] as [$pos, $bytes]) {
        $bad(withCrc(substr_replace($body, $bytes, $pos, strlen($bytes))));
    }
    foreach ([[1, 'a', 'b'], [0, '1', '1'], [0, '0', '1'], [0, '-0', '1'], [0, '01', '1'], [1, '2', 'x'],
        [0, '9223372036854775808', '1'], [2, 'x', 'y']] as [$type, $first, $second]) {
        $dna = '';
        foreach ([$first, $second] as $key) {
            $dna .= pack('CV', $type, strlen($key)) . $key . "\1";
        }
        $bad(withCrc(substr($body, 0, 32) . "\3" . pack('V', 2) . $dna . substr($body, 39)));
    }
    echo "Serialization OK\n";
} finally {
    chdir($cwd);
    foreach (new \FilesystemIterator($dir) as $item) {
        unlink($item->getPathname());
    }
    rmdir($dir);
}
