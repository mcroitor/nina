<?php
declare(strict_types=1);

require_once __DIR__ . '/common.php';
require_once __DIR__ . '/../byte_classifier.php';
use mc\nina\serialization\BinaryModelSerializer;

mt_srand(97);
$clean = generateDigitDataset(2, 0);
$samples = [];
foreach ($clean as $sample) {
    $samples[] = [array_map('intval', $sample['input']), $sample['digit']];
}
$net = fitByteClassifier(byteClassifier('digits', DIGIT_INPUT_SIZE, DIGIT_CLASSES), $samples);
$result = evaluateDigitDataset($net, $clean);
printf("Training templates: %d/%d\n", $result['correct'], $result['total']);
if ($result['correct'] !== $result['total']) {
    throw new RuntimeException('Missed a clean template; model unchanged');
}
$noisy = array_slice(generateDigitDataset(10, 0.15), count($clean));
$result = evaluateDigitDataset($net, $noisy);
printf("Noisy variants: %d/%d\n", $result['correct'], $result['total']);
(new BinaryModelSerializer())->save($net, __DIR__ . '/digit_model.nina', true);
