# Исключения NiNa

Базовый класс `mc\nina\exception\NinaException` наследует `\Exception`.
В блоках `catch` сначала указывайте конкретный класс, затем базовый.
Числовые коды зависят от фабричного метода. См. [полную таблицу](../exceptions.md#factory-codes).

| Класс | Коды фабрик | Причина |
|---|---|---|
| `NetworkException` | 1001–1003 | Архитектура, конфигурация, несовместимая операция |
| `LayerException` | 2001, 2002, 2004 | Размер или операция слоя |
| `TrainingException` | 3001–3004 | Данные, параметры или ход обучения |
| `SerializationException` | 4001–4005 | Файл, версия, структура или JSON |
| `ComputationException` | 5001, 5002, 5004, 5005 | Ошибка вычислений или недопустимое число |
| `ValidationException` | 6001–6004 | Значение, диапазон, отсутствие параметра или размер массива |

`getSeverity()` возвращает `warning` для `ValidationException` и `error`
для остальных пяти классов. Оба уровня требуют обработки исключения.
При отсутствии совместимого `updateWithBias()` методы `trainSingle()` и
`trainBatch()` выбрасывают `NetworkException` с кодом 1003.

```php
<?php
require 'src/autoload.php';
use mc\nina\exception\NinaException;
try {
    (new Cell('c', [255]))->applyDeltas([1, 2]);
} catch (NinaException $e) {
    echo $e->getCode(), ' ', $e->getContext()['parameter'], PHP_EOL;
}
```

```text
6004 deltas
```

Здесь ошибка вызвана длиной вектора поправок. При одной поправке `+1`
вес остался бы равным 255 без исключения. `Network::Calculate()` может
обернуть исключение слоя в `NetworkException`. Некорректные аргументы
`SparseVector` и `HashingEncoder` могут вызвать `\InvalidArgumentException`,
ошибки типов PHP — `\TypeError`. Оба класса находятся вне иерархии NiNa.

Для диагностики доступны `getContext()`, `getDetailedMessage()` и `toArray()`.
Последний включает путь к файлу, строку, контекст и стек вызовов. Исключите
чувствительные значения перед публикацией отчёта.
