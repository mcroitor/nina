<?php
declare(strict_types=1);

namespace mc\nina\serialization;

use mc\nina\{Cell, Layer, Network};
use mc\nina\activation\{ReLU, Sigmoid, Tanh, Softmax};
use mc\nina\exception\SerializationException;

/** Read and write unsigned (NINA 2.1) and signed or mixed (NINA 2.2) models. */
final class BinaryModelSerializer
{
    private const BYTE_HEADER = "NINA\x02\x01\x00\x00";
    private const SIGNED_HEADER = "NINA\x02\x02\x00\x00";
    private const SIGNED_FLAG = 0x80;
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

    public function save(Network $network, string $path, bool $overwrite = false): void
    {
        ModelFile::write($path, $overwrite, function ($stream) use ($network) {
            $s = new BinaryStream($stream, $this->maxBytes);
            $s->require(get_class($network) === Network::class, 'unsupported network');
            $n = $network->GetNrLayers();
            $s->require($n > 0 && $n <= $this->maxLayers, 'layer count');
            $header = self::BYTE_HEADER;
            $remaining = $this->maxCells;
            foreach ($network->layersInOrder() as $i => $layer) {
                $s->context = "layer $i";
                $s->require($layer::class === Layer::class, 'unsupported layer');
                $count = $layer->GetSize();
                $s->require($count > 0 && $count <= $remaining, 'cell count');
                $remaining -= $count;
                foreach ($layer->cellsInOrder() as $j => $cell) {
                    $s->context = "layer $i cell $j";
                    $s->require($cell::class === Cell::class, 'unsupported cell');
                    if ($cell->signed) {
                        $header = self::SIGNED_HEADER;
                    }
                }
            }
            $s->context = 'header';
            $s->write($header . pack('V', $n));
            $this->putString($s, $network->GetName());
            $weights = $this->maxWeights;
            foreach ($network->layersInOrder() as $i => $layer) {
                $s->context = "layer $i";
                $this->putString($s, $layer->GetName());
                $count = $layer->GetSize();
                $s->write(pack('V', $count));
                foreach ($layer->cellsInOrder() as $j => $cell) {
                    $s->context = "layer $i cell $j";
                    $id = array_search(get_class($cell->GetActivationFunction()), self::ACTIVATIONS, true);
                    $s->require($id !== false, 'unsupported activation');
                    $this->putString($s, $cell->GetName());
                    $dna = $cell->GetDna();
                    $d = count($dna);
                    $s->require($d > 0 && $d <= $weights, 'weight count');
                    $weights -= $d;
                    $keyed = !array_is_list($dna);
                    $bias = $cell->getBias();
                    $flags = (int)$keyed | 2 | ($cell->shift << 2);
                    if ($cell->signed) $flags |= self::SIGNED_FLAG;
                    $s->write(pack('CCV', $id, $flags, $d));
                    $chunk = [];
                    foreach ($dna as $key => $weight) {
                        $s->require(is_int($weight) && $weight >= 0 && $weight <= \mc\MAX_WEIGHT, 'invalid weight');
                        if ($keyed) {
                            $s->write(chr((int)is_string($key)));
                            $this->putString($s, (string)$key, false);
                            $s->write(chr($weight));
                        } else {
                            $chunk[] = $weight;
                            if (count($chunk) === self::CHUNK) {
                                $s->write(pack('C*', ...$chunk));
                                $chunk = [];
                            }
                        }
                    }
                    if ($chunk) {
                        $s->write(pack('C*', ...$chunk));
                    }
                    $s->write(chr($bias));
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
            $s->require($header === self::BYTE_HEADER || $header === self::SIGNED_HEADER, 'expected NINA 2.1 or 2.2');
            $hasSigned = false;
            $n = $s->u32();
            $s->require($n > 0 && $n <= $this->maxLayers && $n <= intdiv($s->remaining(), 21), 'layer count');
            $name = $this->getString($s);
            $layers = [];
            $cellsLeft = $this->maxCells;
            $weightsLeft = $this->maxWeights;
            for ($i = 0; $i < $n; ++$i) {
                $s->context = "layer $i";
                $layerName = $this->getString($s);
                $count = $s->u32();
                $s->require($count > 0 && $count <= $cellsLeft && $count <= intdiv($s->remaining(), 12), 'cell count');
                $cellsLeft -= $count;
                $expectedWidth = $i === 0 ? null : $layers[$i - 1]->GetSize();
                $cells = [];
                for ($j = 0; $j < $count; ++$j) {
                    $s->context = "layer $i cell $j";
                    $cellName = $this->getString($s);
                    $id = ord($s->read(1));
                    $s->require(isset(self::ACTIVATIONS[$id]), 'activation');
                    $class = self::ACTIVATIONS[$id];
                    $flags = ord($s->read(1));
                    $signed = (bool) ($flags & self::SIGNED_FLAG);
                    $s->require(!$signed || $header === self::SIGNED_HEADER, 'signed weights require NINA 2.2');
                    $hasSigned = $hasSigned || $signed;
                    $shift = ($flags & ~self::SIGNED_FLAG) >> 2;
                    $s->require(($flags & 2) && $shift <= 30, 'expected byte DNA with bias and valid shift');
                    $layout = $flags & 1;
                    $d = $s->u32();
                    $remaining = $s->remaining() - 1;
                    $s->require($d > 0 && $d <= $weightsLeft && $d <= intdiv($remaining, 1 + 5 * $layout), 'weight count');
                    $weightsLeft -= $d;
                    $expectedWidth ??= $d;
                    $s->require($d === $expectedWidth, 'incompatible input width');
                    $dna = $this->readDna($s, $layout, $d);
                    $bias = ord($s->read(1));
                    $cells[] = new Cell($cellName, $dna, new $class(), $bias, $shift, $signed);
                    unset($dna);
                }
                $layers[] = new Layer($layerName, $cells);
            }
            $s->require($hasSigned === ($header === self::SIGNED_HEADER), 'NINA 2.2 requires signed weights');
            $hash = $s->finishRead();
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
                foreach (unpack('C*', $s->read($n)) as $weight) {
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
            $dna[$key] = ord($s->read(1));
        }
        $s->require(!array_is_list($dna), 'non-canonical list');
        return $dna;
    }
}
