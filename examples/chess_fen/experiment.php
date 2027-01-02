<?php
declare(strict_types=1);

require_once __DIR__ . '/chess_common.php';

use mc\nina\{BackpropagationTrainer, Cell, Network};
use mc\nina\loss\CrossEntropy;
use mc\nina\optimizer\SGD;

const CALIBRATION_FEN = 'rrnnbbqq/kkppKKPP/RRNNBBQQ/8/8/8/pppppppp/RNBQKBNR';
const CHECK_BOARDS = [
    'initial_position' => 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR',
    'sicilian_najdorf' => 'rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N1B3/PPP2PPP/R2QKB1R',
    'tactical_middlegame' => 'r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1',
    'endgame_study' => '8/5k2/1p4p1/p1p1p3/P1P1P2p/1P3P1P/3K2P1/8',
    'queens_kings_mixed' => '2kr3r/pp1nqppp/2pbpn2/8/2P5/2N1PN2/PPQ1BPPP/2KR3R',
];

function chessSamples(string $file, string $fen, bool $shift = false): array
{
    $img = loadChessDiagramImage(__DIR__ . "/diagrams/$file.png");
    $geometry = detectBoardGeometry($img);
    $samples = [];
    foreach (fenToBoardGrid($fen) as $r => $row) {
        foreach ($row as $c => $symbol) {
            $patch = extractSquarePixels($img, $r, $c, $geometry);
            if ($shift) {
                foreach ($patch as $y => $line) {
                    $patch[$y] = [255, ...array_slice($line, 0, -1)];
                }
            }
            $samples[] = [extractSquareFeatures($patch, $r, $c), chessSymbolToClass($symbol), ($r + $c) % 2];
        }
    }
    return $samples;
}

function calibrationTiles(): array
{
    $tiles = [];
    foreach (chessSamples('calibration_all_pairs', CALIBRATION_FEN) as $sample) {
        $tiles[$sample[1] * 2 + $sample[2]] ??= $sample;
    }
    if (count($tiles) !== 2 * CHESS_NUM_CLASSES) {
        throw new RuntimeException('Incomplete calibration board');
    }
    return array_values($tiles);
}

function chessPredictor(Network $net): Closure
{
    return static function (array $x) use ($net): int {
        $scores = $net->Calculate($x);
        return array_search(max($scores), $scores, true);
    };
}

function chessBackprop(array $tiles, bool $signed = false): Network
{
    $net = createChessFenNetwork($signed);
    $trainer = new BackpropagationTrainer($net, new CrossEntropy(), 0.1, new SGD());
    $pairs = [];
    foreach ($tiles as [$x, $label]) {
        // Keep the same smoothed targets for both weight encodings.
        $target = array_fill(0, CHESS_NUM_CLASSES, 11);
        $target[$label] = 123;
        $pairs[] = [$x, $target];
    }
    $predict = chessPredictor($net);
    for ($epoch = 1; $epoch <= 60; ++$epoch) {
        $trainer->trainBatch($pairs, 1, null, count($pairs));
        foreach ($tiles as [$x, $label]) {
            if ($predict($x) !== $label) {
                continue 2;
            }
        }
        break;
    }
    return $net;
}

// Evolve each output row against a common reference logit for each tile.
function chessGenetic(array $tiles): Network
{
    $net = createChessFenNetwork();
    foreach ($net->GetLayer(0)->cellsInOrder() as $label => $cell) {
        $targets = [];
        foreach ($tiles as [$x, $id]) {
            $targets[] = $cell->CalculateRaw($x) + ($id === $label ? 24 : 0);
        }
        $fitness = static function (Cell $candidate) use ($tiles, $targets): int {
            $error = 0;
            foreach ($tiles as $i => [$x]) {
                $error += ($candidate->CalculateRaw($x) - $targets[$i]) ** 2;
            }
            return $error;
        };
        $population = [[$fitness($cell), $cell]];
        for ($generation = 0; $generation < 60; ++$generation) {
            $next = $population;
            for ($i = 0; $i < 6; ++$i) {
                $child = $population[array_rand($population)][1]->Born(8);
                $next[] = [$fitness($child), $child];
            }
            usort($next, static fn($a, $b) => $a[0] <=> $b[0]);
            $population = array_slice($next, 0, 3);
        }
        $best = $population[0][1];
        $cell->setDna($best->GetDna());
        $cell->setBias($best->getBias());
    }
    return $net;
}

function nearestChessTile(array $tiles): Closure
{
    return static function (array $x) use ($tiles): int {
        $minimum = PHP_INT_MAX;
        foreach ($tiles as [$reference, $id]) {
            $distance = 0;
            foreach ($x as $i => $bit) {
                $distance += $bit ^ $reference[$i];
            }
            if ($distance < $minimum) {
                $minimum = $distance;
                $winner = $id;
            }
        }
        return $winner;
    };
}

function chessScore(callable $predict, array $boards): array
{
    $exact = $hits = $pieces = $occupied = $total = 0;
    foreach ($boards as $board) {
        $matches = true;
        foreach ($board as [$x, $id]) {
            ++$total;
            $occupied += (int) ($id !== 0);
            if ($predict($x) === $id) {
                ++$hits;
                $pieces += (int) ($id !== 0);
            } else {
                $matches = false;
            }
        }
        $exact += (int) $matches;
    }
    return [$exact, count($boards), $hits, $total, $pieces, $occupied];
}
