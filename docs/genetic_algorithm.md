# Genetic training

`mc\nina\Trainer` keeps the original network as the initial winner and
creates `pull` descendants (1–1000). `mutationRate` defaults to 10 percent.
Values strictly between 0 and 1 are multiplied by 100. The result is rounded
and clamped to 0–100. Thus `0.1` means 10%, and `1` means 1%.

`Born()` independently selects weights and biases. Each selected
parameter attempts a random step of +1 or −1 with equal probability.
At 0 and 255 an outward step leaves the parameter unchanged.

```php
<?php
require 'src/autoload.php';
use mc\nina\Trainer;
$net = new Network('n', [new Layer('l', [new Cell('c', [2])])]);
$t = new Trainer($net, pull: 3, mutationRate: 0.1);
$t->Train([2], [4]);
echo $t->getMutationRate(), PHP_EOL;
echo json_encode($t->getBestNetwork()->Calculate([2])), PHP_EOL;
```

```text
10
[4]
```

`Train()` minimizes Euclidean distance. Here the original network already
has distance zero. Equal scores preserve the current winner.

`TrainBatch()` accepts `[input, target]` or `input`/`target` records. It scores
the mean distance over **only the first eight pairs** or all pairs if fewer.
If the first pair contains two arrays, a child of the current winner replaces
candidate zero after one epoch of Adam with MSE on this subset. This child
uses at least 1% mutation even if the configured rate is zero. Small Adam
steps may round to zero. Both training methods regenerate the population
from the winner. See [Trainer](../src/mc/nina/trainer.php) and
[earlier versions](genetic_algorithm-float.md).
