# NiNa: byte model quick start

Use PHP CLI 8.3 or later. Run from the repository root. The built-in autoloader
loads the library without Composer. Save the following example as a PHP file
in that directory, or run `php tests/test_documentation.php` to check it.

```php
<?php
require 'src/autoload.php';

$cell = new Cell('x', [2, 3], new ReLU(), 1);
$net = new Network('demo', [new Layer('output', [$cell])]);
$trainer = new BackpropagationTrainer($net, new MeanSquaredError(), 0.25);
echo $net->Calculate([1, 0])[0], PHP_EOL;
echo $trainer->trainSingle([1, 0], [5]), PHP_EOL;
echo $net->Calculate([1, 0])[0], PHP_EOL;
$cell->setDna([255, 0]);
$cell->applyDeltas([1, -1]);
echo json_encode($cell->GetDna()), PHP_EOL;
```

```text
3
4
5
[255,0]
```

The first prediction is `2 × 1 + 3 × 0 + 1 = 3`. The squared error is 4.
The first weight and bias both increase by 1, so the next prediction is 5.
The final two steps demonstrate saturation at both boundaries.

## Model files

`php examples/quickstart_example.php` trains XOR and writes
`examples/models/demo_model.nina`. The bundled `examples/demo_model.nina`
remains unchanged.

`Network::Load($net->Json())` copies the parameters through JSON.
`mc\nina\serialization\BinaryModelSerializer` writes NINA 2.1 for unsigned
networks and 2.2 if any cell uses `signed: true`. Retrain
older models; the loader rejects NINA 1.x, 2.0 and unversioned JSON.
See [model serialization](docs/api.md#model-serialization).

## Troubleshooting

- If weights stay unchanged, inspect `computeParameterGradients()` and the
  learning rate. Optimizers accumulate corrections in units of 1/65536.
  ReLU has slope 1 at zero and 255, and slope 0 outside the byte range.
- Match the target width to the last layer. Use whole numbers from 0 to 255.
- Check `php -v` and the current working directory if the autoloader fails.

[API](docs/api.md) · [Русский справочник](docs/ru/api.md)
