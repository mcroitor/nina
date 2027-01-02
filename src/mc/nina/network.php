<?php

namespace mc\nina;

use mc\nina\exception\ValidationException;
use mc\nina\exception\NetworkException;
use mc\nina\exception\SerializationException;
use mc\nina\activation\ActivationFunction;
use mc\nina\initializer\Initializer;
use mc\nina\initializer\SignedInitializer;
use mc\nina\vector\SparseVector;
use mc\nina\exception\ComputationException;

/**
 * Sequential layers with independent cells and matching adjacent dimensions.
 *
 * @author Mihail Croitor
 */
class Network {
    private string $name;

    /** @var list<Layer> */
    private array $layers;

    /**
     * The first cell sets the input width. Each later layer consumes the previous layer’s outputs.
     *
     * @param non-empty-array<Layer> $layers
     * @throws ValidationException For an empty name or invalid layer type.
     * @throws NetworkException For missing layers, reused cells or incompatible widths.
     */
    public function __construct(string $name, array $layers) {
        if (empty(trim($name))) {
            throw ValidationException::invalidValue('name', $name, 'non-empty string');
        }

        if (empty($layers)) {
            throw NetworkException::invalidArchitecture(
                'network must contain at least one layer',
                ['layers_count' => 0]
            );
        }

        foreach ($layers as $index => $layer) {
            if (!($layer instanceof Layer)) {
                throw ValidationException::invalidValue(
                    "layers[{$index}]",
                    $layer,
                    'Layer instance',
                    "got " . gettype($layer)
                );
            }
        }

        $layers = array_values($layers);
        $width = $layers[0]->GetCell(0)->GetSize();
        $seen = [];
        foreach ($layers as $i => $layer) {
            foreach ($layer->cellsInOrder() as $cell) {
                $id = spl_object_id($cell);
                if (isset($seen[$id])) {
                    throw NetworkException::invalidArchitecture("Repeated Cell object in layer $i");
                }
                $seen[$id] = true;
                if ($cell->GetSize() !== $width) {
                    throw NetworkException::invalidArchitecture(
                        "Layer {$i} cell '{$cell->GetName()}' has {$cell->GetSize()} weights, expected {$width}"
                    );
                }
            }
            $width = $layer->GetSize();
        }

        $this->name = trim($name);
        $this->layers = $layers;
    }

    /**
     * Create uniform, fully connected layers with zero weights and biases. ReLU is the default.
     * Call initializeWeights() before training if you need random weights.
     *
     * @throws ValidationException For an empty name.
     * @throws NetworkException For nonpositive dimensions.
     */
    public static function Create(string $name, int $nrLayers, int $layerSize, ?ActivationFunction $activationFunction = null): Network {
        if (empty(trim($name))) {
            throw ValidationException::invalidValue('name', $name, 'non-empty string');
        }

        if ($nrLayers <= 0) {
            throw NetworkException::configurationError('nrLayers', $nrLayers, 'must be positive');
        }

        if ($layerSize <= 0) {
            throw NetworkException::configurationError('layerSize', $layerSize, 'must be positive');
        }

        $layers = [];
        for ($i = 0; $i < $nrLayers; $i++) {
            $layers[] = Layer::Create($layerSize, $activationFunction);
        }
        return new Network($name, $layers);
    }

    public function GetName(): string {
        return $this->name;
    }

    public function GetNrLayers(): int {
        return count($this->layers);
    }

    /** Initialize each cell using its layer’s fan-in and fan-out. Reset all biases to zero. */
    public function initializeWeights(Initializer $initializer): void {
        $numLayers = count($this->layers);
        for ($i = 0; $i < $numLayers; $i++) {
            $layer = $this->layers[$i];
            if ($layer->GetSize() === 0) {
                continue;
            }
            $fanIn = $layer->GetCell(0)->GetSize();
            $fanOut = $layer->GetSize();
            for ($j = 0; $j < $layer->GetSize(); $j++) {
                $cell = $layer->GetCell($j);
                $dna = $cell->signed && $initializer instanceof SignedInitializer
                    ? $initializer->initializeSigned($cell->GetSize(), $fanIn, $fanOut)
                    : $initializer->initialize($cell->GetSize(), $fanIn, $fanOut);
                $cell->setDna($dna);
                $cell->setBias(0);
            }
        }
    }

    /** Number of cells in the first layer. Use GetLayer($i)->GetSize() for other layers. */
    public function GetLayerSize(): int {
        return $this->layers[0]->GetSize();
    }

    /** @throws ValidationException For an invalid zero-based index. */
    public function GetLayer(int $index): Layer {
        if ($index < 0 || $index >= count($this->layers)) {
            throw ValidationException::outOfRange(
                'layer_index',
                $index,
                0,
                count($this->layers) - 1
            );
        }
        return $this->layers[$index];
    }

    /** Create an independent offspring with mutation probability $percent per weight and bias. */
    public function Born(int $percent): Network {
        $layers = [];
        foreach ($this->layers as $layer) {
            $layers[] = $layer->Born($percent);
        }
        return new Network(\mc\uuid(), $layers);
    }

    /**
     * Pad short inputs with zeros and truncate excess values before the first layer.
     *
     * @return list<int> Final layer activations.
     * @throws ValidationException For an empty input.
     * @throws NetworkException If a layer fails.
     */
    public function Calculate(array $values): array {
        if (empty($values)) {
            throw ValidationException::invalidValue('input_values', 'empty array', 'non-empty array');
        }

        $expectedSize = $this->layers[0]->GetCell(0)->GetSize();

        if(count($values) < $expectedSize) {
            $values = array_pad($values, $expectedSize, 0);
        }
        if(count($values) > $expectedSize) {
            $values = array_slice($values, 0, $expectedSize);
        }

        $result = $values;
        foreach ($this->layers as $layerIndex => $layer) {
            try {
                $result = $layer->Calculate($result);
            } catch (\Exception $e) {
                throw NetworkException::incompatibleOperation(
                    'layer calculation',
                    "Failed to calculate layer {$layerIndex} in network '{$this->name}': " . $e->getMessage()
                );
            }
        }
        return $result;
    }

    /** Strict first-layer input; subsequent layers use normal dense inference. */
    public function calculateSparse(SparseVector $input): array
    {
        $result = null;
        foreach ($this->layers as $index => $layer) {
            if ($result === null) {
                if ($layer::class !== Layer::class) {
                    throw NetworkException::incompatibleOperation('calculateSparse', 'Custom first Layer');
                }
                $result = Cell::evaluateSparseCells(
                    iterator_to_array($layer->cellsInOrder(), false), $input, $layer->GetName()
                );
            } else {
                $result = $layer->Calculate($result);
            }
            foreach ($result as $value) {
                if (!is_finite($value)) {
                    throw ComputationException::invalidNumericalValue($value, "output of layer $index");
                }
            }
        }
        return $result;
    }

    /** Write the network structure and stored weights to stdout. */
    public function Print(): void {
        echo "Network: {$this->name}" . PHP_EOL;
        foreach ($this->layers as $layer) {
            $layer->Print();
        }
    }

    /**
     * Restore a versioned JSON model.
     *
     * @throws SerializationException For malformed JSON or unsupported cell data.
     * @throws ValidationException For invalid constructor arguments.
     * @throws NetworkException For incompatible layers.
     */
    public static function Load(string $json): Network {
        if (empty(trim($json))) {
            throw SerializationException::invalidFormat('JSON string', 'empty string');
        }

        $data = json_decode($json, true);

        if ($data === null) {
            throw SerializationException::jsonError('decode', json_last_error());
        }

        return self::fromArray(is_array($data) ? $data : []);
    }

    public static function fromArray(array $data): self
    {
        if (!isset($data['name']) || !isset($data['layers'])) {
            throw SerializationException::invalidFormat(
                'Network JSON with name and layers fields',
                'JSON missing required fields'
            );
        }

        $layers = [];
        foreach ($data["layers"] as $index => $layerData) {
            try {
                $layers[] = Layer::fromArray(is_array($layerData) ? $layerData : []);
            } catch (\Exception $e) {
                throw SerializationException::corruptedData(
                    'layer data',
                    "Failed to load layer at index {$index}: " . $e->getMessage()
                );
            }
        }

        return new Network($data["name"], $layers);
    }

    /** @throws SerializationException If encoding fails. */
    public function Json(): string {
        $json = json_encode($this->toArray());
        if ($json === false) {
            throw SerializationException::jsonError('encode', json_last_error());
        }
        return $json;
    }

    public function layersInOrder(): iterable
    {
        foreach ($this->layers as $layer) {
            yield $layer;
        }
    }

    public function toArray(): array
    {
        $data = [
            "name" => $this->name,
            "layers" => []
        ];

        foreach ($this->layersInOrder() as $layer) {
            if (get_class($layer) === Layer::class) {
                $data['layers'][] = $layer->toArray();
                continue;
            }
            // Preserve custom JSON overrides on legacy Layer subclasses.
            $layerJson = $layer->Json();
            $layerData = json_decode($layerJson, true);

            if ($layerData === null) {
                throw SerializationException::jsonError('decode', json_last_error());
            }

            $data["layers"][] = $layerData;
        }

        return $data;
    }
}
