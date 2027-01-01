# NiNa для PHP: байтовая модель

## Установка

Для запуска нужен PHP CLI 8.3 или новее. Подключите [загрузчик](AUTOLOADER.md)
из `src/autoload.php`. Composer для примеров не требуется.

## Быстрый старт

Пример запускается из корня репозитория. Вход содержит два байта, выход — один.

```php
<?php
require 'src/autoload.php';
$cell = new Cell('x', [254, 0], new ReLU());
$cell->applyDeltas([1, -1]);
echo json_encode($cell->GetDna()), PHP_EOL;
$cell->applyDeltas([1, -1]);
echo json_encode($cell->GetDna()), PHP_EOL;
echo $cell->Calculate([1, 0]), PHP_EOL;
```

```text
[255,0]
[255,0]
255
```

Первый шаг увеличивает вес до `mc\MAX_WEIGHT`. Следующее увеличение
оставляет его равным 255. Уменьшение нулевого веса сохраняет ноль.
Взвешенная сумма по-прежнему вычисляется по модулю 256.

## Примеры использования

- [Обучение на одном примере и интерпретация градиента](../byte-arithmetic.md)
- [Два класса с Softmax](../api.md#multiclass-training-and-bias)
- [Разреженное обучение](../api.md#sparse-training)
- [Сигнатуры и форматы файлов](api.md)

Запустите `php tests/test_documentation.php` из корня проекта. Тест сверяет
сигнатуры через Reflection и выполняет примеры с ожидаемым выводом в отдельных
процессах PHP. Требуется доступная функция `proc_open`.

[Указатель](index.md) · [Архив вещественной версии](readme-float.md)
