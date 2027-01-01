<?php
declare(strict_types=1);

require_once __DIR__ . '/waf_common.php';
require_once __DIR__ . '/../byte_classifier.php';
use mc\nina\serialization\BinaryModelSerializer;

mt_srand(97);
$corpus = getWafCorpus();
$samples = [];
foreach ($corpus['train_unique'] as $sample) {
    $samples[] = [wafBits($sample['input']), $sample['class']];
}
$net = fitByteClassifier(byteClassifier('waf', count($samples[0][0]), WAF_NUM_CLASSES), $samples, 30);
foreach (['train_unique', 'test'] as $split) {
    $result = evaluateWafPerformance($net, $corpus[$split]);
    printf("%s: %d/%d\n", $split, $result['correct'], $result['total']);
    if ($result['correct'] * 2 <= $result['total']) {
        throw new RuntimeException('Accuracy <= 50%; model unchanged');
    }
}
(new BinaryModelSerializer())->save($net, __DIR__ . '/waf_model.nina', true);
