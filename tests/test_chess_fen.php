<?php
declare(strict_types=1);

require_once __DIR__ . '/../examples/chess_fen/experiment.php';
use mc\nina\serialization\BinaryModelSerializer;

function checkChess(bool $ok, string $message): void
{
    if (!$ok) {
        throw new RuntimeException($message);
    }
}

function chessCli(int $status, string $stdout, string ...$args): void
{
    $process = proc_open([PHP_BINARY, '-d', 'allow_url_fopen=0', '-d', 'error_reporting=-1',
        __DIR__ . '/../examples/chess_fen/detect_fen.php', ...$args],
        [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, __DIR__);
    $out = stream_get_contents($pipes[1]);
    $err = stream_get_contents($pipes[2]);
    fclose($pipes[1]);
    fclose($pipes[2]);
    checkChess(proc_close($process) === $status && trim($out) === $stdout
        && ($err === '') === ($status === 0), implode(' ', $args) . ": $out $err");
}

$net = (new BinaryModelSerializer())->load(CHESS_MODEL);
$tiles = calibrationTiles();
$seen = [];
foreach ($tiles as [$x, $id]) {
    checkChess(count($x) === CHESS_INPUT_SIZE && array_unique(array_map('gettype', $x)) === ['integer']
        && min($x) === 0 && max($x) === 1, 'Feature encoding');
    $key = implode('', $x);
    checkChess(($seen[$key] ?? $id) === $id, 'Different classes have identical features');
    $seen[$key] = $id;
}
foreach (CHECK_BOARDS as $name => $fen) {
    $path = dirname(CHESS_MODEL) . "/diagrams/$name.png";
    $result = detectPositionFromDiagram($net, loadChessDiagramImage($path));
    checkChess($result['fen'] === $fen && $result['grid'] === fenToBoardGrid($fen), $name);
    $values = array_merge(...$result['confidences']);
    checkChess(min($values) >= 0 && max($values) <= 1 && min($values) === $result['min_confidence']
        && array_sum($values) / 64 === $result['mean_confidence'], 'Invalid confidence');
    chessCli(0, $fen, '--quiet', '--fen', $fen, $path);
}

$palette = imagecreate(240, 240);
imagecolorallocate($palette, 255, 255, 255);
checkChess(extractSquarePixels($palette, 0, 0, detectBoardGeometry($palette))[0][0] > 254, 'White palette pixel');
try {
    detectBoardGeometry(imagecreatetruecolor(240, 100));
    throw new RuntimeException('Accepted invalid board dimensions');
} catch (InvalidArgumentException) {
}
foreach (['08', '44', 'X7', '7', '9', '8p'] as $rank) {
    chessCli(2, '', '--fen', $rank . '/8/8/8/8/8/8/8');
}
chessCli(2, '', '--unknown');
chessCli(2, '', '--fen');
chessCli(2, '', 'a.png', 'b.png');
chessCli(2, '', 'http://example.invalid/board.png');
chessCli(1, '', 'no-such-board.png');
chessCli(0, CHECK_BOARDS['initial_position'], '-q');
chessCli(1, $fen, '-q', $path, '--fen', CHECK_BOARDS['initial_position']);
echo "Chess FEN: 5 boards, 320 squares, image and CLI checks passed\n";
