<?php

namespace mc\nina;

use mc\nina\activation\ActivationFunction;
use mc\nina\exception\ValidationException;
use mc\nina\exception\LayerException;
use mc\nina\exception\SerializationException;

/**
 * Cells share one input vector. Softmax cells normalize their logits as a group.
 *
 * @author Mihail Croitor
 */
class Layer {
    private string $name;

    /** @var list<Cell> */
    private array $cells;

    /**
     * @param non-empty-array<Cell> $cells Cells in output order.
     * @throws ValidationException For an empty name or invalid cell type.
     * @throws LayerException For an empty layer.
     */
    public function __construct(string $name, array $cells) {
        if (empty(trim($name))) {
            throw ValidationException::invalidValue('name', $name, 'non-empty string');
        }

        if (empty($cells)) {
            throw LayerException::invalidSize(0, 'layer must contain at least one cell');
        }

        foreach ($cells as $index => $cell) {
            if (!($cell instanceof Cell)) {
                throw ValidationException::invalidValue(
                    "cells[{$index}]",
                    $cell,
                    'Cell instance',
                    "got " . gettype($cell)
                );
            }
        }

        $this->name = trim($name);
        $this->cells = array_values($cells);
    }

    public function GetName(): string {
        return $this->name;
    }

    /** @throws ValidationException For an invalid zero-based index. */
    public function GetCell(int $index): Cell {
        if ($index < 0 || $index >= count($this->cells)) {
            throw ValidationException::outOfRange(
                'index',
                $index,
                0,
                count($this->cells) - 1
            );
        }
        return $this->cells[$index];
    }

    public function GetSize(): int {
        return count($this->cells);
    }

    /** Mutate each cell independently, preserving its position. */
    public function Born(int $percent): Layer {
        $cells = [];
        foreach ($this->cells as $cell) {
            $cells[] = $cell->Born($percent);
        }
        return new Layer($this->name, $cells);
    }

    /**
     * @return list<int> Activations in cell order.
     * @throws ValidationException For an empty input.
     * @throws LayerException If a cell fails.
     */
    public function Calculate(array $values): array {
        if (empty($values)) {
            throw ValidationException::invalidValue('input_values', 'empty array', 'non-empty array');
        }

        return Cell::evaluateCells($this->cells, $values, $this->name);
    }

    /** @internal Cached pass for BackpropagationTrainer. */
    public function forwardPassForTraining(array $values, int $layerIndex): array {
        $cells = $this->cells;
        if (static::class !== self::class) {
            // Custom layers may implement their own indexed cell access.
            $cells = [];
            $size = $this->GetSize();
            for ($i = 0; $i < $size; ++$i) {
                $cells[] = $this->GetCell($i);
            }
        }
        return Cell::evaluateCells($cells, $values, $this->name, $layerIndex);
    }

    /**
     * Create $size cells with $size zero weights each and zero biases.
     *
     * @throws LayerException For a nonpositive size.
     */
    public static function Create(int $size, ?ActivationFunction $activationFunction = null): Layer {
        if ($size <= 0) {
            throw LayerException::invalidSize($size, 'layer size must be positive');
        }

        $name = \mc\uuid();
        $cells = [];
        for( $i = 0; $i < $size; $i++ ) {
            $cells[] = new Cell(\mc\uuid(), \mc\array_create($size), $activationFunction);
        }
        return new Layer($name, $cells);
    }

    /** Write the layer name and cells to stdout. */
    public function Print(): void {
        echo "Layer: {$this->name}" . PHP_EOL;
        foreach ($this->cells as $cell) {
            $cell->Print();
        }
    }

    /**
     * Restore a versioned JSON model.
     *
     * @throws SerializationException For malformed JSON or unsupported cell data.
     * @throws ValidationException For invalid constructor arguments.
     * @throws LayerException For an empty layer.
     */
    public static function Load(string $json): Layer {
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
        if (!isset($data['name']) || !isset($data['cells'])) {
            throw SerializationException::invalidFormat(
                'Layer JSON with name and cells fields',
                'JSON missing required fields'
            );
        }

        $name = $data["name"];
        $cells = [];

        foreach ($data["cells"] as $index => $cellData) {
            if (!isset($cellData['name']) || !isset($cellData['dna'])) {
                throw SerializationException::invalidFormat(
                    'Cell JSON with name and dna fields',
                    "Cell at index {$index} missing required fields"
                );
            }

            try {
                $cells[] = Cell::fromArray($cellData);
            } catch (\Exception $e) {
                throw SerializationException::corruptedData(
                    'cell data',
                    "Failed to create cell at index {$index}: " . $e->getMessage()
                );
            }
        }

        return new Layer($name, $cells);
    }

    /** @throws SerializationException If encoding fails. */
    public function Json(): string {
        $json = json_encode($this->toArray());
        if ($json === false) {
            throw SerializationException::jsonError('encode', json_last_error());
        }
        return $json;
    }

    public function cellsInOrder(): iterable
    {
        foreach ($this->cells as $cell) {
            yield $cell;
        }
    }

    public function toArray(): array
    {
        $data = [
            "name" => $this->name,
            "cells" => []
        ];

        foreach ($this->cellsInOrder() as $cell) {
            // Legacy Layer::Json used virtual getters for subclasses.
            $data["cells"][] = get_class($cell) === Cell::class ? $cell->toArray() : [
                'format' => $cell->signed ? \mc\SIGNED_MODEL_FORMAT : \mc\MODEL_FORMAT,
                "name"=> $cell->GetName(),
                "dna" => $cell->GetDna(),
                "activation" => $cell->GetActivationFunction()->getName(),
                'bias' => $cell->getBias(),
                'shift' => $cell->shift,
            ];
        }

        return $data;
    }
}
