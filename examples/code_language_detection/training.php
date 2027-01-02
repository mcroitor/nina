<?php
declare(strict_types=1);

namespace CodeLanguage;

use mc\nina\{BackpropagationTrainer, Cell, Layer, Network};
use mc\nina\activation\{ReLU, Softmax};
use mc\nina\initializer\{HeInitializer, XavierInitializer};
use mc\nina\loss\CrossEntropy;
use mc\nina\text\HashingEncoder;

require_once __DIR__ . '/metrics.php';

function initialModel(Network $centroids, array $labels, int $hidden, int $seed): Network
{
    $layers = $output = [];
    if ($hidden) {
        mt_srand($seed);
        $he = new HeInitializer();
        $xavier = new XavierInitializer();
        $cells = [];
        for ($i = 0; $i < $hidden; ++$i) {
            $cells[] = new Cell("hidden:$i", $he->initialize(DIMENSION, DIMENSION, $hidden), new ReLU(), 0);
        }
        $layers[] = new Layer('hidden', $cells);
    }
    foreach ($labels as $i => $label) {
        $weights = $hidden ? $xavier->initialize($hidden, $hidden, count($labels))
            : $centroids->GetLayer(0)->GetCell($i)->GetDna();
        $output[] = new Cell("label:$label", $weights, new Softmax(), 0);
    }
    $layers[] = new Layer('output', $output);
    return new Network('languages', $layers);
}

function fitSgd(array $data, Network $centroids, array $meta, string $mode, int $hidden, int $batch, int $seed): array
{
    $encoder = HashingEncoder::fromArray($meta['encoder']);
    $labels = $meta['labels'];
    $net = initialModel($centroids, $labels, $hidden, $seed);
    $trainer = new BackpropagationTrainer($net, new CrossEntropy(), 0.05);
    $train = $union = $sizes = [];
    foreach (fragments($data, 'train', $meta['bytes'], $meta['position']) as [$i, $text]) {
        $x = modelInput($encoder->encode($text));
        if (!$x->nnz()) {
            continue;
        }
        $target = array_fill(0, count($labels), 0);
        $target[$i] = 255;
        $train[] = [$mode === 'dense' ? $x->toDense() : $x, $target];
        $union += $x->entries();
        if (count($train) % $batch === 0) {
            $sizes[] = count($union);
            $union = [];
        }
    }
    if ($union) {
        $sizes[] = count($union);
    }
    $validation = iterator_to_array(fragments($data, 'validation', $meta['bytes'], $meta['position']), false);
    $best = -1.;
    $meta = ['version' => 2, 'method' => 'sgd', 'input_mode' => $mode, 'hidden' => $hidden,
        'seed' => $seed, 'batch' => $batch, 'learning_rate' => 0.05, 'epochs' => 10,
        'loss' => 'cross_entropy', 'mean_union_fraction' => array_sum($sizes) / count($sizes) / DIMENSION] + $meta;
    for ($epoch = 1; $epoch <= $meta['epochs']; ++$epoch) {
        memory_reset_peak_usage();
        $base = memory_get_usage();
        $start = hrtime(true);
        $history = $mode === 'dense' ? $trainer->trainBatch($train, 1, null, $batch)
            : $trainer->trainSparseBatch($train, 1, null, $batch);
        $elapsed = hrtime(true) - $start;
        $peak = memory_get_peak_usage();
        $score = evaluate($net, $encoder, $meta, $validation)['sgd']['macro_f1'];
        $meta['history'][] = ['loss' => $history[0], 'validation_macro_f1' => $score,
            'epoch_ns' => $elapsed, 'base_bytes' => $base, 'peak_bytes' => $peak, 'growth_bytes' => $peak - $base];
        if ($score > $best) {
            $best = $score;
            $meta['best_epoch'] = $epoch;
            $model = Network::fromArray($net->toArray());
        }
    }
    return [$model, $meta];
}
