<?php
declare(strict_types=1);

require_once __DIR__ . '/experiment.php';
use mc\nina\serialization\BinaryModelSerializer;

if ($argc > 2 || !in_array($argv[1] ?? '', ['', '--save', '--help'], true)) {
    fwrite(STDERR, "Usage: php train_chess_fen.php [--save|--help]\n");
    exit(2);
}
if (($argv[1] ?? '') === '--help') {
    echo "Compare SGD, evolution and nearest tile offline. --save writes a verified genetic model.\n";
    exit(0);
}
try {
    $tiles = calibrationTiles();
    foreach (CHECK_BOARDS as $name => $fen) {
        $original[] = chessSamples($name, $fen);
        $shifted[] = chessSamples($name, $fen, true);
    }
    foreach (['SGD' => 'chessBackprop', 'SGD signed' => fn($data) => chessBackprop($data, true),
        'GA' => 'chessGenetic', '1NN' => 'nearestChessTile'] as $name => $fit) {
        mt_srand(97);
        $start = microtime(true);
        $model = $fit($tiles);
        printf("%s fit: %.3fs\n", $name, microtime(true) - $start);
        $predict = $model instanceof Closure ? $model : chessPredictor($model);
        foreach (['original' => $original, 'shifted' => $shifted] as $set => $boards) {
            [$exact, $count, $hits, $total, $pieces, $occupied] = chessScore($predict, $boards);
            printf("%s: FEN %d/%d (%.1f%%), squares %d/%d, occupied %d/%d\n",
                $set, $exact, $count, 100 * $exact / $count, $hits, $total, $pieces, $occupied);
            if ($name === 'GA' && $set === 'original' && $exact === $count) {
                $candidate = $model;
            }
        }
    }
    if (!isset($candidate)) {
        throw new RuntimeException('GA missed a reference board. Model unchanged.');
    }
    if (($argv[1] ?? '') === '--save') {
        (new BinaryModelSerializer())->save($candidate, CHESS_MODEL, true);
        echo "Saved " . CHESS_MODEL . "\n";
    }
} catch (Throwable $e) {
    fwrite(STDERR, $e->getMessage() . "\n");
    exit(1);
}
