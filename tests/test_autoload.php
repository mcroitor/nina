<?php
declare(strict_types=1);

// An application may already own a short name when NiNa is loaded.
class Cell {}

require_once __DIR__ . '/../src/autoload.php';

if ((new ReflectionClass('Cell'))->getName() !== 'Cell' || !class_exists(mc\nina\Cell::class, false)) {
    throw new RuntimeException('Conflict between application and library Cell');
}

foreach ([
    '' => ['Network', 'Layer', 'BackpropagationTrainer'],
    'activation' => ['Sigmoid', 'ReLU', 'Tanh'],
    'loss' => ['MeanSquaredError', 'CrossEntropy'],
    'optimizer' => ['SGD', 'Adam', 'RMSprop'],
    'schedule' => ['StepDecaySchedule', 'ExponentialSchedule', 'PlateauSchedule'],
    'initializer' => ['XavierInitializer', 'HeInitializer', 'RandomUniformInitializer'],
] as $group => $names) {
    foreach ($names as $name) {
        $expected = 'mc\\nina\\' . ($group === '' ? '' : "$group\\") . $name;
        if (!class_exists($name, false) || (new ReflectionClass($name))->getName() !== $expected) {
            throw new RuntimeException("Missing or incorrect alias: $name");
        }
    }
}

foreach ([mc\nina\Trainer::class, mc\nina\Predictor::class, mc\nina\vector\SparseVector::class] as $class) {
    if (!class_exists($class)) {
        throw new RuntimeException("Could not load $class");
    }
}
echo "Autoloading and alias conflict handling passed\n";
