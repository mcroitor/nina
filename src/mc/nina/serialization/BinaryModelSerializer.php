<?php
declare(strict_types=1);

namespace mc\nina\serialization;

use mc\nina\{Cell, Layer, Network};
use mc\nina\activation\{ReLU, Sigmoid, Tanh, Softmax};
use mc\nina\exception\SerializationException;

/** Streaming NINA 1.0/1.1, little-endian FP64. Limits apply to the whole model. */
final class BinaryModelSerializer
{
    private const HEADER = "NINA\x01\x00\x00\x00";
    private const BIAS_HEADER = "NINA\x01\x01\x00\x00";
    private const ACTIVATIONS = [1 => ReLU::class, Sigmoid::class, Tanh::class, Softmax::class];
    private const CHUNK = 1024;

    public function __construct(
        private int $maxBytes = 16777216,
        private int $maxNameBytes = 65536,
        private int $maxLayers = 4096,
        private int $maxCells = 32768,
        private int $maxWeights = 500000
    ) {
        foreach (func_get_args() as $limit) {
            if ($limit < 1 || $limit > 0xffffffff) {
                throw new \InvalidArgumentException('Expected a positive u32 limit');
            }
        }
    }

    private function putString(BinaryStream $s, string $value, bool $name = true): void
    {
        $s->require(strlen($value) <= $this->maxNameBytes, 'string limit');
        $s->require(!$name || (!empty($value) && trim($value) === $value), 'invalid name');
        $s->write(pack('V', strlen($value)) . $value);
    }

    private function getString(BinaryStream $s, bool $name = true): string
    {
        $length = $s->u32();
        $s->require($length <= $this->maxNameBytes, 'string limit');
        $value = $s->read($length);
        $s->require(!$name || (!empty($value) && trim($value) === $value), 'invalid name');
        return $value;
    }

    private static function isList(array $dna): bool
    {
        if (function_exists('array_is_list')) {
            return array_is_list($dna);
        }
        $i = 0;
        foreach ($dna as $key => $_) {
            if ($key !== $i++) {
                return false;
            }
        }
        return true;
    }

    public function save(Network $network, string $path, bool $overwrite = false): void
    {
        ModelFile::write($path, $overwrite, function ($stream) use ($network) {
            $s = new BinaryStream($stream, $this->maxBytes);
            $s->require(get_class($network) === Network::class, 'unsupported network');
            $n = $network->GetNrLayers();
            $s->require($n > 0 && $n <= $this->maxLayers, 'layer count');
            $header = self::HEADER;
            foreach ($network->layersInOrder() as $i => $layer) {
                $s->require(get_class($layer) === Layer::class, "unsupported layer $i");
                foreach ($layer->cellsInOrder() as $j => $cell) {
                    $s->require(get_class($cell) === Cell::class, "unsupported layer $i cell $j");
                    if ($cell->getBias() !== null) {
                        $header = self::BIAS_HEADER;
                        break 2;
                    }
                }
            }
            $s->write($header . pack('V', $n));
            $this->putString($s, $network->GetName());
            $cells = $this->maxCells;
            $weights = $this->maxWeights;
            foreach ($network->layersInOrder() as $i => $layer) {
                $s->context = "layer $i";
                $s->require(get_class($layer) === Layer::class, 'unsupported layer');
                $this->putString($s, $layer->GetName());
                $count = $layer->GetSize();
                $s->require($count > 0 && $count <= $cells, 'cell count');
                $cells -= $count;
                $s->write(pack('V', $count));
                foreach ($layer->cellsInOrder() as $j => $cell) {
                    $s->context = "layer $i cell $j";
                    $s->require(get_class($cell) === Cell::class, 'unsupported cell');
                    $id = array_search(get_class($cell->GetActivationFunction()), self::ACTIVATIONS, true);
                    $s->require($id !== false, 'unsupported activation');
                    $this->putString($s, $cell->GetName());
                    $dna = $cell->GetDna();
                    $d = count($dna);
                    $s->require($d > 0 && $d <= $weights, 'weight count');
                    $weights -= $d;
                    $keyed = !self::isList($dna);
                    $bias = $cell->getBias();
                    $flags = (int)$keyed | ($bias !== null ? 2 : 0);
                    $s->write(pack('CCV', $id, $flags, $d));
                    $chunk = [];
                    foreach ($dna as $key => $weight) {
                        $s->require(is_float($weight) && is_finite($weight), 'invalid weight');
                        if ($keyed) {
                            $s->write(chr((int)is_string($key)));
                            $this->putString($s, (string)$key, false);
                            $s->write(pack('e', $weight));
                        } else {
                            $chunk[] = $weight;
                            if (count($chunk) === self::CHUNK) {
                                $s->write(pack('e*', ...$chunk));
                                $chunk = [];
                            }
                        }
                    }
                    if ($chunk) {
                        $s->write(pack('e*', ...$chunk));
                    }
                    if ($bias !== null) {
                        $s->require(is_finite($bias), 'non-finite bias');
                        $s->write(pack('e', $bias));
                    }
                }
            }
            $s->finishWrite();
        });
    }

    public function load(string $path): Network
    {
        return $this->readFile($path, false)[0];
    }

    /** @return array{Network,string,int} Network, raw SHA-256 and size from the same read. */
    public function loadWithDigest(string $path): array
    {
        return $this->readFile($path, true);
    }

    private function readFile(string $path, bool $digest): array
    {
        if (str_contains($path, '://') || !is_file($path) || !($stream = @fopen($path, 'rb'))) {
            throw new SerializationException('Cannot open model');
        }
        try {
            $size = fstat($stream)['size'] ?? -1;
            $s = new BinaryStream($stream, $size, $digest);
            $s->require($size >= 16 && $size <= $this->maxBytes, 'file size');
            $header = $s->read(8);
            $s->require($header === self::HEADER || $header === self::BIAS_HEADER, 'signature, version or flags');
            $n = $s->u32();
            $s->require($n > 0 && $n <= $this->maxLayers && $n <= intdiv($s->remaining(), 28), 'layer count');
            $name = $this->getString($s);
            $layers = [];
            $firstWidth = null;
            $uniform = true;
            $mismatch = null;
            $cellsLeft = $this->maxCells;
            $weightsLeft = $this->maxWeights;
            for ($i = 0; $i < $n; ++$i) {
                $s->context = "layer $i";
                $layerName = $this->getString($s);
                $count = $s->u32();
                $s->require($count > 0 && $count <= $cellsLeft && $count <= intdiv($s->remaining(), 19), 'cell count');
                $cellsLeft -= $count;
                $firstWidth ??= $count;
                $uniform = $uniform && $count === $firstWidth;
                $cells = [];
                for ($j = 0; $j < $count; ++$j) {
                    $s->context = "layer $i cell $j";
                    $cellName = $this->getString($s);
                    $id = ord($s->read(1));
                    $s->require(isset(self::ACTIVATIONS[$id]), 'activation');
                    $class = self::ACTIVATIONS[$id];
                    $flags = ord($s->read(1));
                    $s->require($flags <= ($header === self::HEADER ? 1 : 3), 'DNA layout');
                    $layout = $flags & 1;
                    $hasBias = (bool)($flags & 2);
                    $d = $s->u32();
                    $remaining = $s->remaining() - ($hasBias ? 8 : 0);
                    $s->require($d > 0 && $d <= $weightsLeft && $d <= intdiv($remaining, $layout ? 13 : 8), 'weight count');
                    $weightsLeft -= $d;
                    if ($i > 0 && $d !== $layers[$i - 1]->GetSize()) {
                        $mismatch ??= "NINA offset {$s->offset}, {$s->context}: incompatible input width";
                    }
                    $dna = $this->readDna($s, $layout, $d);
                    $bias = $hasBias ? unpack('e', $s->read(8))[1] : null;
                    $s->require($bias === null || is_finite($bias), 'non-finite bias');
                    $cells[] = new Cell($cellName, $dna, new $class(), $bias);
                    unset($dna);
                }
                $layers[] = new Layer($layerName, $cells);
            }
            $hash = $s->finishRead();
            if (!$uniform && $mismatch !== null) {
                throw new SerializationException($mismatch);
            }
            return [new Network($name, $layers), $hash, $size];
        } finally {
            fclose($stream);
        }
    }

    private function readDna(BinaryStream $s, int $layout, int $count): array
    {
        $dna = [];
        if (!$layout) {
            while ($count > 0) {
                $n = min($count, self::CHUNK);
                foreach (unpack('e*', $s->read(8 * $n)) as $weight) {
                    $s->require(is_finite($weight), 'non-finite weight');
                    $dna[] = $weight;
                }
                $count -= $n;
            }
            return $dna;
        }
        for ($i = 0; $i < $count; ++$i) {
            $type = ord($s->read(1));
            $s->require($type <= 1, 'key type');
            $raw = $this->getString($s, false);
            $key = $type ? $raw : (int)$raw;
            $s->require((string)$key === $raw && array_key_first([$key => true]) === $key, 'invalid key');
            $s->require(!isset($dna[$key]), 'duplicate key');
            $weight = unpack('e', $s->read(8))[1];
            $s->require(is_finite($weight), 'non-finite weight');
            $dna[$key] = $weight;
        }
        $s->require(!self::isList($dna), 'non-canonical list');
        return $dna;
    }
}
