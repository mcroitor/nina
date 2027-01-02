# Справочник NiNa 2.0.0

PHP 8.3 или новее. Начните с [примера обучения](../byte-arithmetic.md).
Классы ядра находятся в `mc\nina`. Для активаций, оптимизаторов и функций
потерь используются подпространства `activation`, `optimizer` и `loss`.

### Переход с предыдущих экспериментальных версий

Из `mc` удалены шесть вспомогательных функций. Для работы с байтами вместо
`char2float()` и `float2char()` используйте `ord()` и `chr()`. Чтобы сохранить
шкалу 0…1, используйте `ord($c) / 255` и `chr((int) (max(0, min(1, $x)) * 255))`.
При `$min <= $max` замените `limit()` на `max($min, min($max, $x))`.
Для положительного размера вместо `array_random($size)` вызовите
`(new mc\nina\initializer\RandomUniformInitializer(0, 255))->initialize($size)`.
Если нужны `print_array()` и `manhattan_distance()`, перенесите вывод массива
и расчёт манхэттенского расстояния в приложение.

## Основные классы

Сигнатуры ниже сверяются с кодом через `php tests/test_documentation.php`.
Имена типов сокращены до имени класса.

```signatures
Cell::__construct(string $name, array $dna, ?ActivationFunction $activationFunction = null, int $bias = 0, int $shift = 0, bool $signed = false)
Cell::Create(string $name, int $size, int $value = 0, ?ActivationFunction $activationFunction = null, int $bias = 0): Cell
Cell::CalculateRaw(array $values): int
Cell::Calculate(array $values): int
Cell::ForwardPass(array $values): int
Cell::getLastWeightedSum(): int
Cell::getLastActivation(): int
Cell::getActivationDerivative(): int
Cell::getBias(): int
Cell::setBias(int $bias): void
Cell::GetDna(): array
Cell::setDna(array $dna): void
Cell::applyDeltas(array $deltas): void
Cell::updateWeights(array $gradients, float $learningRate): void
Cell::Born(int $percent): Cell
Layer::__construct(string $name, array $cells)
Layer::Create(int $size, ?ActivationFunction $activationFunction = null): Layer
Layer::Calculate(array $values): array
Network::__construct(string $name, array $layers)
Network::Create(string $name, int $nrLayers, int $layerSize, ?ActivationFunction $activationFunction = null): Network
Network::Calculate(array $values): array
Network::calculateSparse(SparseVector $input): array
```

`Cell` по умолчанию использует ReLU. У каждого нейрона есть обучаемое
смещение, по умолчанию `0`. `null` недопустим. `Layer::Create()` создаёт
нулевые веса. В `Network::Create()` скрытые слои ReLU повторяют свои входы.
Веса выходного слоя и других активаций нулевые.
`RandomUniformInitializer()` выбирает эффективные веса 1…3; явно заданные
границы относятся к хранимым байтам. `initializeWeights()` заменяет веса
и обнуляет смещения. Инициализаторы возвращают хранимые байты.
Для знаковых клеток можно реализовать `initializer\SignedInitializer`.
Встроенные He и Xavier вызывают `initialize()` и при знаковой инициализации,
в том числе у наследников с переопределённым методом.

Веса и смещения ограничены диапазоном 0…255. `applyDeltas()` принимает
знаковые приращения, `updateWeights()` — знаковые целочисленные градиенты.
`CalculateRaw()` вычисляет `bias + round(Σ xᵢwᵢ / 2^shift)`, `shift` от 0 до 30.
При `signed: true` вес `wᵢ = dna[i] − 128`. Фабрика `Cell::fromSignedWeights()`
принимает коэффициенты −128…127, `GetDna()` всегда возвращает байты.
`Calculate()` применяет активацию. `ForwardPass()` дополнительно кеширует
вход, сумму и результат. После изменения параметров нужен новый проход.

`Network::Calculate()` требует список целых значений 0…255 точной ширины
первого нейрона. `calculateSparse()` требует точного совпадения
размерности. `GetLayerSize()` возвращает количество нейронов первого слоя.

## Активационные функции и обучение

```signatures
activation\ActivationFunction::activate(int $x): int
activation\ActivationFunction::derivative(int $x): int
activation\ActivationFunction::getRange(): array
activation\Softmax::activateVector(array $vector): array
activation\Softmax::derivativeVector(array $vector): array
loss\LossFunction::calculate(array $predicted, array $target): int
loss\LossFunction::derivative(array $predicted, array $target): array
loss\LossFunction::getInfo(): array
loss\MeanSquaredError::derivativeScale(int $width): int
BackpropagationTrainer::__construct(Network $network, LossFunction $lossFunction, float $learningRate, ?Optimizer $optimizer = null, ?LearningRateSchedule $lrSchedule = null)
BackpropagationTrainer::forwardPass(array $input): array
BackpropagationTrainer::lossFromLastForward(array $expected): int
BackpropagationTrainer::backwardPass(array $predicted, array $expected): void
BackpropagationTrainer::computeGradients(array $input, array $expected): array
BackpropagationTrainer::getGradientScale(): int
BackpropagationTrainer::setLearningRate(float $learningRate): void
BackpropagationTrainer::setClipValue(?float $clipValue): void
BackpropagationTrainer::setClipNorm(?float $clipNorm): void
BackpropagationTrainer::getLossHistory(): array
BackpropagationTrainer::trainSingle(array $input, array $expected): int
BackpropagationTrainer::trainBatch(array $trainingData, int $epochs, ?float $targetLoss = null, int $batchSize = 1): array
BackpropagationTrainer::computeParameterGradients(array $input, array $expected): array
BackpropagationTrainer::computeSparseParameterGradients(SparseVector $input, array $expected): array
BackpropagationTrainer::trainSparseSingle(SparseVector $input, array $expected): int
BackpropagationTrainer::trainSparseBatch(array $trainingData, int $epochs, ?float $targetLoss = null, int $batchSize = 1): array
optimizer\BiasAwareOptimizer::updateWithBias(Cell $cell, array $gradients, int $biasGradient, float $learningRate, int $gradientScale = 1): void
optimizer\CheckpointableOptimizer::optimizerRollback(): Closure
initializer\SignedInitializer::initializeSigned(int $size, int $fanIn, int $fanOut): array
Trainer::__construct(Network $network, int $pull, int|float $mutationRate = 10)
Trainer::Train(array|string $input, array|string $expected): void
Trainer::TrainBatch(array $samples): void
Trainer::getNetworks(): array
Trainer::getBestNetwork(): Network
Trainer::getMutationRate(): int
Predictor::Predict(string $input): string
```

Диапазон всех встроенных активаций — `[0, 255]`. Нейроны Softmax в одном
слое составляют общую группу с суммой выходов 255. Формулы Sigmoid, Tanh,
MSE и CrossEntropy приведены в [описании арифметики](../byte-arithmetic.md).

`trainSingle()` возвращает потерю до изменения параметров. `trainBatch()`
принимает пары `[вход, цель]` и возвращает округлённые средние потери по
эпохам. Цели — списки целых значений 0…255 по числу выходов. Оба метода
пакетного обучения проверяют весь набор до первого обновления. Для `trainBatch()`
вход должен быть списком целых значений 0…255 точной ширины. `targetLoss` принимает
`null` или конечное неотрицательное число.

В `backwardPass()` передавайте результат последнего `forwardPass()` без изменений.
Если другой тренер перезаписал кеш общих нейронов, `backwardPass()` и
`lossFromLastForward()` потребуют нового прохода даже при совпадении прогнозов.

`computeParameterGradients()` возвращает `weights[слой][нейрон][вход]`
и `biases[слой][нейрон]`. У каждого нейрона есть градиент смещения.
Общий знаменатель всех градиентов параметров — `getGradientScale()`.
При ручном обновлении передайте его пятым аргументом в `updateWithBias()`.
Декоратор функции потерь должен передавать метаданные `getInfo()` вместе
с `derivative()`, включая масштаб и обработчик Softmax.
Параметры и состояние оптимизатора при расчёте градиентов сохраняются.

При ошибке применения шага тренер восстанавливает веса и смещения
текущего мини-пакета. SGD, Adam и RMSprop также восстанавливают моменты,
счётчики и дробные остатки. Успешные предыдущие шаги сохраняются.
Собственный оптимизатор может реализовать `optimizer\CheckpointableOptimizer`:
`optimizerRollback()` возвращает замыкание для восстановления его состояния.
После ошибки нужен новый прямой проход.

Для разреженного входа используйте `vector\SparseVector`. В результате
`computeSparseParameterGradients()` только строки весов первого слоя
представлены `SparseVector`. Обновление требует встроенного SGD без
моментума, Нестерова, L1 и L2. Для Adam и RMSprop преобразуйте вход
через `toDense()`. См. [пример](../api.md#sparse-training).

## Текст и файлы

`Predictor` работает с байтами строки, включая `NUL`. `text\HashingEncoder`
использует `byte-ngram-v2`: при `none` счётчики берутся по модулю 256,
при `l2` результат нормализации умножается на 255 и округляется.
Конфигурацию кодировщика сохраняйте отдельно от модели.

```signatures
Network::Json(): string
Network::Load(string $json): Network
vector\SparseVector::__construct(int $dimension, array $values, bool $gradient = false)
vector\SparseVector::fromDense(array $values): SparseVector
vector\SparseVector::toDense(): array
text\HashingEncoder::__construct(int $dimension = 4096, int $n = 3, string $normalization = 'l2')
text\HashingEncoder::encode(string $text): SparseVector
serialization\BinaryModelSerializer::__construct(int $maxBytes = 16777216, int $maxNameBytes = 65536, int $maxLayers = 4096, int $maxCells = 32768, int $maxWeights = 500000)
serialization\BinaryModelSerializer::save(Network $network, string $path, bool $overwrite = false): void
serialization\BinaryModelSerializer::load(string $path): Network
serialization\BinaryModelSerializer::loadWithDigest(string $path): array
```

Поддерживаются NINA 2.1 (обычные веса) и 2.2 (есть знаковые веса).
С выпуска NiNa 2.0.0 до отдельного решения заморожены двоичная структура,
значения полей, правила выбора версии и маркеры формата JSON.
Команда `php tests/test_serialization.php` проверяет чтение и побайтовую запись обоих эталонов.
JSON требует `format` (`nina-wide-2.1` или `nina-signed-2.2`) в каждом
нейроне, `activation`, `shift`, плотный список целых кодов весов и смещение 0…255.
Для вещественных моделей требуется обучение с нуля.
`loadWithDigest()` возвращает сеть, двоичный SHA-256 и размер файла.

[Английское описание](../api.md)
