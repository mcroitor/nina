# Подключение NiNa

В скрипте в корне проекта подключите `src/autoload.php`. Для скрипта в
другом каталоге скорректируйте путь относительно `__DIR__`.

```php
<?php
require_once __DIR__ . '/src/autoload.php';
use mc\nina\activation\Softmax;

echo json_encode((new Softmax())->activateVector([2, 1])), PHP_EOL;
```

```text
[131,124]
```

Загрузчик подключает функции `mc` и регистрирует классы. Для `Cell`,
`Layer`, `Network`, `BackpropagationTrainer`, `ReLU`, `Sigmoid`, `Tanh`,
`MeanSquaredError`, `CrossEntropy`, `SGD`, `Adam` и `RMSprop` доступны
глобальные псевдонимы. Импортируйте `mc\nina\Trainer`, `mc\nina\Predictor`
и `mc\nina\activation\Softmax` через `use` или указывайте полное имя.

Полный список псевдонимов — в [src/autoload.php](../../src/autoload.php).
Для проверки выполните `php tests/test_documentation.php` из корня проекта.
