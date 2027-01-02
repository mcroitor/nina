# NiNa documentation: `experiment/char-signed`

Start with [one training step](../QUICKSTART.md) or the [Russian guide](ru/index.md).
Run examples separately from the repository root using PHP CLI 8.3+.

| Task | Reference |
|---|---|
| Build a network and check dimensions | [Architecture](architecture.md), [API](api.md) |
| Choose a loss, train and inspect gradients | [Backpropagation](backpropagation.md) |
| Compare mutations | [Genetic algorithm](genetic_algorithm.md) |
| Encode text or update sparse weights | [Examples](use_cases.md), [sparse training](api.md#sparse-training) |
| Save and import models | [Model serialization](api.md#model-serialization) |
| Handle failures | [Exceptions and codes](exceptions.md) |

`php tests/test_documentation.php` checks examples and API declarations.
`php tests/test_byte_arithmetic.php` checks arithmetic and binary compatibility.

## Earlier versions

Files ending in `-float.md` document older experiments. Start with the
[old API](api-float.md) or [old tutorial](quickstart-float.md) when comparing
models. The [roadmap](ru/roadmap/README.md) contains version-specific proposals.
