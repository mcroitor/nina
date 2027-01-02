<?php
declare(strict_types=1);

require_once __DIR__ . '/chess_common.php';
use mc\nina\serialization\BinaryModelSerializer;

$usage = "Usage: php detect_fen.php [-q|--quiet] [--fen PLACEMENT] [PNG_FILE|HTTPS_URL]\n"
    . "Without arguments: check the local initial position. --fen alone requests an endgame.md diagram.\n";
$quiet = false;
$expected = $source = null;
try {
    for ($i = 1; $i < $argc; ++$i) {
        $arg = $argv[$i];
        if ($arg === '-h' || $arg === '--help') {
            echo $usage;
            exit(0);
        } elseif ($arg === '-q' || $arg === '--quiet') {
            $quiet = true;
        } elseif ($arg === '--fen' && $expected === null && isset($argv[$i + 1])) {
            $expected = boardGridToFen(fenToBoardGrid($argv[++$i]));
        } elseif ($source === null && $arg !== '' && !str_starts_with($arg, '-')) {
            $source = $arg;
        } else {
            throw new InvalidArgumentException("Unexpected or incomplete argument: $arg");
        }
    }
    if ($source === null && $expected === null) {
        $source = __DIR__ . '/diagrams/initial_position.png';
        $expected = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR';
    } elseif ($source === null) {
        $source = buildEndgameDiagramUrl($expected);
    } elseif ($expected === null && preg_match('~^https://[^?]+\?(?:[^#]*&)?fen=([^&#]*)~i', $source, $m)) {
        $expected = boardGridToFen(fenToBoardGrid(urldecode($m[1])));
    }
    if (str_contains($source, '://') && !preg_match('~^https://~i', $source)) {
        throw new InvalidArgumentException('Use a local PNG or HTTPS.');
    }
} catch (InvalidArgumentException $e) {
    fwrite(STDERR, $e->getMessage() . "\n" . $usage);
    exit(2);
}

try {
    $net = (new BinaryModelSerializer())->load(CHESS_MODEL);
    $result = detectPositionFromDiagram($net, loadChessDiagramImage($source));
    if ($quiet) {
        echo $result['fen'] . PHP_EOL;
    } else {
        echo renderChessboardAscii($result['grid']);
        echo "Detected FEN: {$result['fen']}\n";
        printf("Confidence: mean=%.1f%%, min=%.1f%%\n",
            100 * $result['mean_confidence'], 100 * $result['min_confidence']);
        if ($expected !== null) {
            echo "Expected FEN: $expected\n";
        }
    }
    if ($expected !== null && $result['fen'] !== $expected) {
        throw new RuntimeException('FEN mismatch');
    }
} catch (Throwable $e) {
    fwrite(STDERR, $e->getMessage() . "\n");
    exit(1);
}
