<?php
declare(strict_types=1);

namespace NinaImage;

use mc\nina\{Cell, Layer, Network};
use mc\nina\activation\{Sigmoid, Tanh};
use mc\nina\initializer\XavierInitializer;
use mc\nina\serialization\BinaryModelSerializer;

require_once __DIR__ . '/image.php';

const PROFILES = [
    'tiny' => [64, 32, 8, 32, 64],
    'small' => [64, 32, 16, 32, 64],
    'balanced' => [64, 48, 24, 48, 64],
    'wide-16' => [64, 64, 16, 64, 64],
    'wide-24' => [64, 64, 24, 64, 64],
    'wide' => [64, 64, 32, 64, 64],
    'deep' => [256, 128, 64, 32, 64, 128, 256],
];

function activation(array $sizes, int $layer): Sigmoid|Tanh
{
    return $layer === intdiv(count($sizes), 2) || $layer === count($sizes) - 1
        ? new Sigmoid() : new Tanh();
}

function buildNetwork(string $profile, int $seed): Network
{
    mt_srand($seed, MT_RAND_MT19937);
    $init = new XavierInitializer();
    $sizes = PROFILES[$profile];
    $layers = [];
    for ($i = 1; $i < count($sizes); ++$i) {
        $cells = [];
        $in = $sizes[$i - 1];
        $out = $sizes[$i];
        for ($j = 0; $j < $out; ++$j) {
            $cells[] = new Cell(sprintf('L%02d_C%03d', $i, $j),
                $init->initialize($in, $in, $out), activation($sizes, $i),
                shift: (int) round(log($in * 255 * sqrt(6 / ($in + $out)) / 2, 2)));
        }
        $layers[] = new Layer(sprintf('L%02d', $i), $cells);
    }
    return new Network("image_$profile", $layers);
}

final class Codec
{
    public readonly int $b;
    public readonly int $k;
    private readonly int $split;

    public function __construct(
        public readonly Network $network,
        public readonly string $profile,
        public readonly string $digest = '',
        public readonly int $modelBytes = 0
    ) {
        $sizes = PROFILES[$profile];
        $this->b = (int)sqrt($sizes[0]);
        $this->split = intdiv(count($sizes), 2);
        $this->k = $sizes[$this->split];
        check($network->GetNrLayers() === count($sizes) - 1, 'Неверное число слоёв');
        for ($i = 1; $i < count($sizes); ++$i) {
            $layer = $network->GetLayer($i - 1);
            check($layer->GetSize() === $sizes[$i], "Неверный размер слоя $i");
            $expected = activation($sizes, $i)::class;
            for ($j = 0; $j < $sizes[$i]; ++$j) {
                $cell = $layer->GetCell($j);
                check(array_is_list($cell->GetDna()) && $cell->GetSize() === $sizes[$i - 1]
                    && $cell->GetActivationFunction()::class === $expected,
                    "Неверная размерность или активация: $i:$j");
            }
        }
    }

    public static function load(string $path): self
    {
        if (is_file($path) && @file_get_contents($path, false, null, 0, 4) === 'NINA') {
            $binary = new BinaryModelSerializer(4194304, 65536, 6, 1024, 100000);
            [$network, $digest, $bytes] = $binary->loadWithDigest($path);
            $sizes = [$network->GetLayer(0)->GetCell(0)->GetSize()];
            foreach ($network->layersInOrder() as $layer) {
                $sizes[] = $layer->GetSize();
            }
            $profile = array_search($sizes, PROFILES, true);
            check($profile !== false, 'Неизвестный профиль');
            return new self($network, $profile, $digest, $bytes);
        }
        $raw = readFileLimited($path, 4 * 1024 * 1024);
        $digest = hash('sha256', $raw, true);
        checkJsonBudget($raw, 2048, 100000);
        $model = json_decode($raw, true, 16, JSON_THROW_ON_ERROR);
        $layers = $model['layers'] ?? null;
        check(is_array($layers) && array_is_list($layers) && in_array(count($layers), [4, 6], true),
            'Неверная структура модели');
        $sizes = [];
        foreach ($layers as $layer) {
            $cells = $layer['cells'] ?? null;
            check(is_array($cells) && array_is_list($cells) && count($cells) > 0, 'Неверный слой');
            if (!$sizes) {
                check(is_array($cells[0]['dna'] ?? null), 'Неверная размерность весов');
                $sizes[] = count($cells[0]['dna']);
            }
            $sizes[] = count($cells);
        }
        $profile = array_search($sizes, PROFILES, true);
        check($profile !== false, 'Неизвестный профиль');
        foreach ($layers as $i => $layer) {
            foreach ($layer['cells'] as $cell) {
                $dna = $cell['dna'] ?? null;
                check(is_string($cell['activation'] ?? null)
                    && strtolower($cell['activation']) === activation($sizes, $i + 1)->getName(), 'Неверная активация');
                check(is_array($dna) && array_is_list($dna) && count($dna) === $sizes[$i],
                    'Неверная размерность весов');
                foreach ($dna as $weight) {
                    check((is_int($weight) || is_float($weight)) && is_finite($weight), 'Неверный вес');
                }
            }
        }
        return new self(Network::fromArray($model), $profile, $digest, strlen($raw));
    }

    public function encodeBlock(array $block): array
    {
        check(count($block) === $this->b ** 2, 'Неверная длина входного блока');
        for ($i = 0; $i < $this->split; ++$i) {
            $block = $this->network->GetLayer($i)->Calculate($block);
        }
        return $block;
    }

    public function decodeBlock(array $code): array
    {
        check(count($code) === $this->k, 'Неверная длина кода');
        for ($i = $this->split; $i < $this->network->GetNrLayers(); ++$i) {
            $code = $this->network->GetLayer($i)->Calculate($code);
        }
        return $code;
    }

    public function codeBytes(array $block): string
    {
        $bytes = '';
        foreach ($this->encodeBlock($block) as $v) {
            $bytes .= chr($v);
        }
        return $bytes;
    }

    public function fromBytes(string $bytes): array
    {
        $code = [];
        for ($i = 0; $i < strlen($bytes); ++$i) {
            $code[] = ord($bytes[$i]);
        }
        return $this->decodeBlock($code);
    }

    public function encode(int $w, int $h, string $pixels): string
    {
        dimensions($w, $h);
        check(strlen($this->digest) === 32 && strlen($pixels) === $w * $h, 'Нет модели или растра');
        $file = pack('a4CCnNN', 'NIMG', 1, $this->b, $this->k, $w, $h) . $this->digest;
        foreach (blocks($w, $h, $pixels, $this->b) as $block) {
            $file .= $this->codeBytes($block);
        }
        return $file;
    }

    public function containerSize(int $w, int $h): int
    {
        dimensions($w, $h);
        $columns = intdiv($w - 1, $this->b) + 1;
        $rows = intdiv($h - 1, $this->b) + 1;
        return 48 + $columns * $rows * $this->k;
    }

    private function readHeader(string $file, int $length): array
    {
        check(strlen($file) >= 48 && substr($file, 0, 5) === "NIMG\x01", 'Неверная сигнатура или версия');
        $header = unpack('Cb/nk/Nw/Nh', $file, 5);
        $w = $header['w'];
        $h = $header['h'];
        dimensions($w, $h);
        check($header['b'] === $this->b && $header['k'] === $this->k, 'Несовместимый профиль');
        check(hash_equals($this->digest, substr($file, 16, 32)), 'Не совпадает SHA-256 модели');
        check($length === $this->containerSize($w, $h), 'Неверная длина контейнера');
        return [$w, $h];
    }

    public function decodeFile(string $path): array
    {
        check(is_file($path), "Файл не найден: $path");
        $header = @file_get_contents($path, false, null, 0, 48);
        $length = @filesize($path);
        check($header !== false && $length !== false, "Ошибка чтения: $path");
        // Reject a malformed or oversized payload before allocating the full string.
        $this->readHeader($header, $length);
        return $this->decode(readFileLimited($path, $length));
    }

    public function decode(string $file): array
    {
        [$w, $h] = $this->readHeader($file, strlen($file));
        $blocks = function () use ($file): \Generator {
            for ($pos = 48; $pos < strlen($file); $pos += $this->k) {
                yield $this->fromBytes(substr($file, $pos, $this->k));
            }
        };
        return [$w, $h, assemble($w, $h, $this->b, $blocks())];
    }
}

function convert(bool $encode): void
{
    command($encode ? 'PGM P5 → NIMG v1' : 'NIMG v1 → PGM P5',
        ['model' => null, 'input' => null, 'output' => null, 'force' => false],
        function (array $args) use ($encode): void {
            $inputs = [$args['input'], $args['model']];
            $target = $args['output'];
            guardOutput($target, $inputs, $args['force']);
            $codec = Codec::load($args['model']);
            $result = $encode
                ? $codec->encode(...readPgm($args['input']))
                : pgm(...$codec->decodeFile($args['input']));
            publish([$target => $result], $inputs, $args['force']);
            echo "$target: " . strlen($result) . " B\n";
        });
}
