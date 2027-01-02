# Byte model examples

## Compare dense and sparse inputs

Both paths use the same weights. A zero entry contributes nothing. The
weighted sum is 257; the activation and the updated weight saturate at 255.

```php
<?php
require 'src/autoload.php';
use mc\nina\vector\SparseVector;
$c = new Cell('c', [255, 2, 1]);
$n = new Network('n', [new Layer('l', [$c])]);
$x = [1, 0, 2];
echo json_encode($n->Calculate($x)), PHP_EOL;
echo json_encode($n->calculateSparse(SparseVector::fromDense($x))), PHP_EOL;
$c->applyDeltas([1, 0, 0]);
echo $c->GetValue(0), PHP_EOL;
```

```text
[255]
[255]
255
```

## Choose a training path

- [Single SGD update](../QUICKSTART.md): follow a weight and bias through one step.
- [Class scores](api.md#multiclass-training-and-bias): compare Softmax bytes by
  index. Divide by 255 to display their shares.
- [Text encoding](api.md#text-encoding): save encoder settings alongside the
  network and reuse them at inference time.
- [Sparse training](api.md#sparse-training): use plain SGD for sparse updates.
- [Genetic training](genetic_algorithm.md): select a network by Euclidean distance.

[Earlier floating-point examples](use_cases-float.md)
