# 🧠 NiNa Neural Network - Унифицированная система распознавания буквы "а"

## Комплектная байтовая модель

```sh
php examples/letter_recognition/train_letters.php
php examples/letter_recognition/test_letter_recognition.php examples/letter_recognition/models/seed97/a_recognition_model.nina examples/letter_recognition/pattern_a.txt
```

Перцептрон `64 → 2 Softmax` учится с нуля. Второй выход соответствует A.
Результат сохраняется в `output.model_directory` из `config.json`.
Комплектная `examples/letter_recognition/a_recognition_model.nina` остаётся
без изменений. Далее описаны отдельные эксперименты с одним выходом Sigmoid.

После `php examples/letter_recognition/letter_recognition.php` запустите
`php examples/letter_recognition/check_accuracy.php`. Проверка загружает
сохранённую GA-модель, заново создаёт обучающие примеры с seed 97 и завершает
процесс с кодом 1 при точности ниже `genetic.target_fitness`.


## 📋 Обзор

Эта система демонстрирует 4 различных подхода к обучению нейронных сетей для задачи распознавания буквы "а" на спрайтах 8x8 пикселей. Все подходы используют единую конфигурацию `config.json` и стандартизированный интерфейс.

## 🚀 Доступные алгоритмы

### 1. 🧬 Генетический алгоритм
**Файл:** `letter_recognition.php`
**Описание:** Эволюционный подход с популяционным поиском оптимальных весов
**Особенности:** Глобальный поиск, избегает локальных минимумов
**Время обучения:** Медленное, но устойчивое

### 2. 🎯 Backpropagation
**Файл:** `letter_recognition_backprop.php`
**Описание:** Градиентный метод с прямым и обратным распространением ошибки
**Особенности:** Быстрая сходимость, требует дифференцируемые функции
**Время обучения:** Быстрое при хороших начальных условиях

### 3. 🔄 Гибридный подход
**Файл:** `letter_recognition_hybrid.php`
**Описание:** Комбинация GA + Backpropagation (2 этапа)
**Особенности:** GA находит хорошую стартовую точку, BP дообучает до оптимума
**Время обучения:** Сбалансированное

### 4. ⚖️ Многокритериальная оптимизация
**Файл:** `letter_recognition_multiobjective.php`
**Описание:** Оптимизация по множественным критериям (точность, устойчивость, простота)
**Особенности:** Балансирует разные цели одновременно
**Время обучения:** Длительное, но всесторонний результат

## 🛠️ Конфигурация

Все параметры настраиваются через файл `config.json`:

```json
{
  "model": {
    "architecture": {
      "hidden_sizes": [],
      "activation_function": "tanh",
      "input_size": 64
    },
    "output": {
      "target_positive": 204,
      "target_negative": 51,
      "threshold": 127
    }
  },
  "dataset": {
    "positive_samples": 20,
    "negative_samples": 15,
    "training_noise_level": 0.05,
    "test_noise_level": 0.1
  },
  "genetic": {
    "population_size": 100,
    "generations": 30,
    "mutation_rate": 15,
    "target_fitness": 0.90
  },
  "backpropagation": {
    "learning_rate": 0.05,
    "max_epochs": 100,
    "target_loss": 100
  }
}
```

## 🏃‍♂️ Запуск

```bash
# Генетический алгоритм
php letter_recognition.php

# Backpropagation
php letter_recognition_backprop.php

# Гибридный подход
php letter_recognition_hybrid.php

# Многокритериальная оптимизация
php letter_recognition_multiobjective.php
```

## 📊 Выходные данные

Каждый скрипт предоставляет:
- 🎯 **Унифицированный заголовок** с описанием метода
- 📈 **Прогресс обучения** в реальном времени
- 🧪 **Тестирование** на 4 типах спрайтов (чистая "а", "b", "c", случайный шум)
- 💾 **Автоматическое сохранение** обученной модели
- 📋 **Детальная статистика** производительности
- 🏆 **Итоговая сводка** всех результатов

## 🎨 Архитектура

```
🧠 NiNa Neural Network
├── 📁 input: 64 пикселя (8×8 спрайт)
├── 🔗 64 знаковых веса, начальное смещение 128
├── 📊 output: один нейрон Sigmoid
└── 🎯 классификация: >127 = буква "а"
```

## 📚 Общие функции (common_functions.php)

- `loadConfig()` - Загрузка конфигурации из JSON
- `createOrLoadNetwork()` - Создание или загрузка сети
- `prepareTrainingDataFromConfig()` - Подготовка обучающих данных
- `calculateAccuracy()` - Вычисление точности
- `testNetworkUnified()` - Единое тестирование сети
- `printUnifiedHeader()` - Стандартный заголовок
- `printTrainingResults()` - Результаты обучения
- `printFinalSummary()` - Итоговая сводка

## 🔧 Настройка параметров

Проверка из корня проекта:

```sh
php examples/letter_recognition/letter_recognition_backprop.php
php examples/letter_recognition/test_letter_recognition.php examples/letter_recognition/models/seed97/letter_a_backprop_model.json examples/letter_recognition/pattern_a.txt
```

Экспериментальные сценарии пишут целочисленные JSON-модели в `models/seed97/`.

### Архитектура сети
- `hidden_sizes`: по умолчанию `[]`. Один выход Sigmoid начинает с нулевых
  эффективных весов и смещения 128. Это оставляет ненулевую производную
  на первом шаге. Дополнительные скрытые слои меняют условия эксперимента.
- `activation_function`: активация скрытых слоёв. Выход всегда Sigmoid. Все нейроны имеют bias, seed обучения — 97. Для продолжения обучения нужна модель той же архитектуры.
- `input_size`: размер входа (64 для 8×8)

### Обучающие данные
- `positive_samples`: примеры буквы "а" (20)
- `negative_samples`: примеры НЕ-"а" (15)
- `training_noise_level`: вероятность инверсии пикселя при обучении (5%)

### Генетический алгоритм
- `population_size`: размер популяции (100)
- `generations`: количество поколений (30)
- `mutation_rate`: вероятность мутации (15%)
- `target_fitness`: целевая точность на обучающих данных (90%). Если она
  не достигнута, `letter_recognition.php` возвращает код 1 и сохраняет прежнюю модель.

### Backpropagation
- `learning_rate`: скорость обучения (0.05)
- `max_epochs`: максимум эпох (100)
- `target_loss`: целевая MSE (100 в квадрате единиц выхода)

## 🎯 Результаты и метрики

Каждый метод выдает:
- ✅ **Точность распознавания** (%)
- ⏱️ **Время обучения** (секунды)
- 📈 **Динамика улучшения**
- 🎪 **Достижение целевых значений**
- 💾 **Путь к сохраненной модели**

## Как интерпретировать результат

Проверка `php tests/test_learning_progress.php` обучает сеть с нуля без записи файлов.
На PHP 8.5.7 при seed 97 точность Backpropagation на 35 обучающих образцах выросла
с 57,1% до 100%. Шесть демонстрационных проверок используют знакомые шаблоны.
Для сравнения методов на новых начертаниях нужна отдельная выборка.
