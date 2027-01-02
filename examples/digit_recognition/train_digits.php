<?php
declare(strict_types=1);

require_once __DIR__ . '/common.php';
require_once __DIR__ . '/../byte_classifier.php';
use mc\nina\serialization\BinaryModelSerializer;

mt_srand(97);
$clean = generateDigitDataset(2, 0);
$samples = [];
foreach ($clean as $sample) {
    $samples[] = [$sample['input'], $sample['digit']];
}
$net = fitByteClassifier(byteClassifier('digits', DIGIT_INPUT_SIZE, DIGIT_CLASSES), $samples);
$result = evaluateDigitDataset($net, $clean);
printf("Training templates: %d/%d\n", $result['correct'], $result['total']);
if ($result['correct'] !== $result['total']) {
    throw new RuntimeException('Missed a clean template; model unchanged');
}
mt_srand(98);
$noisy = array_slice(generateDigitDataset(10, 0.15), count($clean));
$result = evaluateDigitDataset($net, $noisy);
printf("Noisy variants: %d/%d\n", $result['correct'], $result['total']);
if (!is_dir(dirname(DIGIT_TRAINED_MODEL))) {
    mkdir(dirname(DIGIT_TRAINED_MODEL), 0755, true);
}
(new BinaryModelSerializer())->save($net, DIGIT_TRAINED_MODEL, true);
