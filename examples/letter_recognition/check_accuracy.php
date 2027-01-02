<?php
declare(strict_types=1);

require_once __DIR__ . '/common_functions.php';

// Recreate the seeded samples in a new process and check the published model.
try {
    $config = loadConfig();
    $samples = prepareTrainingDataFromConfig($config);
    $path = resolveModelDirectory($config) . 'letter_a_ga_model.json';
    if (!is_file($path) || !is_readable($path)) {
        throw new RuntimeException("Missing GA model: $path");
    }
    $network = Network::Load(file_get_contents($path));
    $accuracy = calculateAccuracy($network, $samples, $config['model']['output']['threshold']);
    $minimum = $config['genetic']['target_fitness'];
    printf("Reloaded GA model: %.2f%% training accuracy, required %.2f%%\n", 100 * $accuracy, 100 * $minimum);
    if ($minimum <= 0 || $minimum > 1 || $accuracy < $minimum) {
        throw new RuntimeException('Training accuracy below target or invalid target');
    }
} catch (Throwable $error) {
    fwrite(STDERR, $error->getMessage() . PHP_EOL);
    exit(1);
}
