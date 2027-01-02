# Architecture of the byte model

`Network` visits layers in order. A `Layer` supplies one input vector to
all its cells. Each `Cell` owns an activation, a dense array of weights
and a trainable bias. In a network with widths `3 → 2 → 1`, the first layer
has two cells with three weights each. The last layer has one cell with two
weights. There are eight weights and three biases.

```php
<?php
require 'src/autoload.php';
$net = new Network('demo', [
    new Layer('pair', [new Cell('a', [1, 0, 0]), new Cell('b', [0, 1, 1])]),
    new Layer('sum', [new Cell('c', [1, 1])]),
]);
echo $net->GetLayerSize(), PHP_EOL;
echo json_encode($net->Calculate([2, 3, 4])), PHP_EOL;
```

```text
2
[9]
```

`Network::Create()` constructs square layers with zero weights. Use explicit
constructors for different widths. `Network::Calculate()` rejects an empty list
and resizes a nonempty input once to the first cell's DNA length. Dense
`forwardPass()` also resizes the external input. Batch training and sparse
prediction require an exact first-layer width. The network constructor checks
that the first layer has a common input width and that every later cell has
one weight per previous output. Layers and cells are indexed in insertion order.

## Forward pass and updates

1. Round the wide dot product divided by `2^shift` and add bias. In the first sparse layer, skip
   missing coordinates. Later layers always receive dense vectors.
2. Apply individual activations and normalize the layer's Softmax group
   together. The group distributes 255 units among its members.
3. The training pass caches inputs, sums and outputs for backpropagation.
   Sparse training keeps the original sparse input in the trainer.
4. Optimizers return signed steps. `mc\adjust_weight()` rounds the step
   and clamps the result; parameter changes invalidate cached values.

PHP stores weights as integers in arrays. [NINA 2.1/2.2](api.md#model-serialization)
stores one byte per weight. See [training](backpropagation.md) and the
[previous architecture](architecture-float.md).
