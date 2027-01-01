<?php
declare(strict_types=1);

require_once __DIR__ . '/common_functions.php';
require_once __DIR__ . '/../byte_classifier.php';
use mc\nina\serialization\BinaryModelSerializer;

mt_srand(97);
$samples = [];
foreach (prepareTrainingDataFromConfig(loadConfig()) as $sample) {
    $samples[] = [array_map('mc\byte', $sample['input']), (int) $sample['expected']];
}
$net = fitByteClassifier(byteClassifier('letters', 64, 2), $samples);
foreach (['A' => createLetterA(), 'A2' => createLetterA2(), 'B' => createLetterB(), 'C' => createLetterC()] as $name => $x) {
    $scores = $net->Calculate($x);
    echo "$name: " . json_encode($scores) . "\n";
    if (($scores[1] > $scores[0]) !== ($name[0] === 'A')) {
        throw new RuntimeException('Missed a letter; model unchanged');
    }
}
(new BinaryModelSerializer())->save($net, __DIR__ . '/a_recognition_model.nina', true);
