<?php

if (PHP_VERSION_ID < 80300) {
    throw new RuntimeException('NiNa requires PHP 8.3 or later');
}

define('NINA_BASE_DIR', __DIR__);
define('NINA_VERSION', '2.0.0-dev');
define('NINA_AUTHOR', 'Mihail Croitor');

spl_autoload_register(static function (string $className): void {
    if (!str_starts_with($className, 'mc\\nina\\')) {
        return;
    }

    $path = NINA_BASE_DIR . '/' . str_replace('\\', '/', $className) . '.php';
    if (is_file($path)) {
        require_once $path;
    }
});

require_once NINA_BASE_DIR . '/mc/lib.php';

// Keep the original eager loading contract, including lowercase filenames on Linux.
(static function (): void {
    foreach ([
        'activation/ActivationFunction',
        'exception/NinaException', 'exception/ValidationException', 'exception/ComputationException',
        'exception/SerializationException', 'exception/NetworkException', 'exception/LayerException',
        'exception/TrainingException',
        'cell', 'layer', 'network',
        'activation/Sigmoid', 'activation/ReLU', 'activation/Tanh', 'activation/Softmax',
        'loss/LossFunction', 'loss/MeanSquaredError', 'loss/CrossEntropy',
        'initializer/Initializer', 'initializer/FanInitializer', 'initializer/RandomUniformInitializer',
        'initializer/XavierInitializer', 'initializer/HeInitializer',
        'optimizer/Optimizer', 'optimizer/AbstractOptimizer', 'optimizer/SGD', 'optimizer/Adam', 'optimizer/RMSprop',
        'schedule/LearningRateSchedule', 'schedule/ConstantSchedule', 'schedule/StepDecaySchedule',
        'schedule/ExponentialSchedule', 'schedule/PlateauSchedule',
        'predictor', 'trainer', 'BackpropagationTrainer',
    ] as $file) {
        require_once NINA_BASE_DIR . '/mc/nina/' . $file . '.php';
    }

    foreach ([
        'Network' => mc\nina\Network::class,
        'Cell' => mc\nina\Cell::class,
        'Layer' => mc\nina\Layer::class,
        'Sigmoid' => mc\nina\activation\Sigmoid::class,
        'ReLU' => mc\nina\activation\ReLU::class,
        'Tanh' => mc\nina\activation\Tanh::class,
        'BackpropagationTrainer' => mc\nina\BackpropagationTrainer::class,
        'MeanSquaredError' => mc\nina\loss\MeanSquaredError::class,
        'CrossEntropy' => mc\nina\loss\CrossEntropy::class,
        'SGD' => mc\nina\optimizer\SGD::class,
        'Adam' => mc\nina\optimizer\Adam::class,
        'RMSprop' => mc\nina\optimizer\RMSprop::class,
        'StepDecaySchedule' => mc\nina\schedule\StepDecaySchedule::class,
        'ExponentialSchedule' => mc\nina\schedule\ExponentialSchedule::class,
        'PlateauSchedule' => mc\nina\schedule\PlateauSchedule::class,
        'XavierInitializer' => mc\nina\initializer\XavierInitializer::class,
        'HeInitializer' => mc\nina\initializer\HeInitializer::class,
        'RandomUniformInitializer' => mc\nina\initializer\RandomUniformInitializer::class,
    ] as $alias => $class) {
        if (!class_exists($alias, false)) {
            class_alias($class, $alias);
        }
    }
})();

if (defined('NINA_DEBUG') && NINA_DEBUG) {
    echo "NiNa Neural Network Library v" . NINA_VERSION . " loaded successfully.\n";
    echo "Autoloader registered for namespace: mc\\nina\\\n";
    echo "Base directory: " . NINA_BASE_DIR . "\n\n";
}
