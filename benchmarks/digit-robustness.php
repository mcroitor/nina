<?php
declare(strict_types=1);

namespace NinaBench;

/** Score the two-flip set outside the timed prediction loop. */
function scoreTwoFlips(array $train, array $single, callable $predict): array
{
    $one = [];
    foreach ($single as [$x, $y]) {
        $key = pack('C*', ...$x);
        if (isset($one[$key])) {
            throw new \LogicException('Repeated image within the one-flip set');
        }
        $one[$key] = array_search(1, $y, true);
    }

    $seen = [];
    $hits = $conflicts = $cleanHits = $ties = 0;
    foreach ($train as [$x, $y]) {
        $label = array_search(1, $y, true);
        for ($i = 0, $n = count($x); $i < $n; ++$i) {
            $x[$i] ^= 1;
            for ($j = $i + 1; $j < $n; ++$j) {
                $x[$j] ^= 1;
                $key = pack('C*', ...$x);
                if (isset($seen[$key])) {
                    throw new \LogicException('Repeated image within the two-flip set');
                }
                $seen[$key] = true;
                $scores = $predict($x);
                $winners = array_keys($scores, max($scores), true);
                $ties += (int) (count($winners) > 1);
                $hit = (int) ($winners[0] === $label);
                $hits += $hit;
                if (isset($one[$key]) && $one[$key] !== $label) {
                    ++$conflicts;
                } else {
                    $cleanHits += $hit;
                }
                $x[$j] ^= 1;
            }
            $x[$i] ^= 1;
        }
    }

    return [
        'two_flip_hits' => $hits,
        'two_flip_test' => count($seen),
        'conflicting_labels' => $conflicts,
        'unambiguous_two_flip_hits' => $cleanHits,
        'unambiguous_two_flip_test' => count($seen) - $conflicts,
        'two_flip_ties' => $ties,
        'max_hits_if_single_perfect' => count($seen) - $conflicts,
    ];
}
