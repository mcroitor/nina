<?php

namespace mc\nina;

use mc\nina\exception\ValidationException;
use mc\nina\exception\TrainingException;
use mc\nina\exception\ComputationException;

use function mc\euclidean_distance;

/**
 * Genetic training by selection and mutation of a single winning network.
 *
 * @author Mihail Croitor
 */
class Trainer
{
    private array $networks = [];
    private Network $best_network;
    private int $mutationRate;

    /**
     * @param int $pull Population size (1–1000).
     * @param int|float $mutationRate Percentage. Fractions strictly between 0 and 1 are scaled by 100.
     * @throws TrainingException For an invalid population size.
     */
    public function __construct(Network $network, int $pull, int|float $mutationRate = 10)
    {
        if ($pull <= 0) {
            throw TrainingException::invalidParameters('pull', $pull, 'must be positive');
        }

        if ($pull > 1000) {
            throw TrainingException::invalidParameters('pull', $pull, 'too large (max 1000)');
        }

        if (is_float($mutationRate) && $mutationRate > 0.0 && $mutationRate < 1.0) {
            $normalizedRate = (int) round($mutationRate * 100);
        } else {
            $normalizedRate = (int) round($mutationRate);
        }
        $this->mutationRate = max(0, min(100, $normalizedRate));
        $this->nextGeneration($network, $pull);
    }

    /** @return list<Network> Offspring for the next round of selection. */
    public function getNetworks(): array
    {
        return $this->networks;
    }

    /** @throws ValidationException For an invalid zero-based index. */
    public function getNetworkByIndex(int $index): Network
    {
        if ($index < 0 || $index >= count($this->networks)) {
            throw ValidationException::outOfRange(
                'network_index',
                $index,
                0,
                count($this->networks) - 1
            );
        }
        return $this->networks[$index];
    }

    /**
     * Compute Euclidean distance after zero-padding the shorter vector.
     *
     * @throws TrainingException If evaluation fails.
     */
    private static function Test(Network $network, string|array $input, string|array $expected): float
    {
        try {
            if (\is_string($input)) {
                $input = \mc\string2array($input);
            }
            if (\is_string($expected)) {
                $expected = \mc\string2array($expected);
            }
            $calculated = $network->Calculate($input);

            if (\count($calculated) < \count($expected)) {
                $calculated = \array_pad($calculated, \count($expected), 0);
            }

            if (\count($calculated) > \count($expected)) {
                $expected = \array_pad($expected, \count($calculated), 0);
            }

            $result = euclidean_distance($calculated, $expected);

            if (!is_finite($result)) {
                throw ComputationException::invalidNumericalValue(
                    $result,
                    'distance calculation result'
                );
            }

            if (\defined('__DEBUG__') && __DEBUG__) {
                echo "[DEBUG] Distance: {$result}\n";
            }

            return $result;
        } catch (\Exception $e) {
            throw TrainingException::invalidTrainingData(
                "Failed to test network: " . $e->getMessage(),
                ['input' => $input, 'expected' => $expected]
            );
        }
    }

    /**
     * Select the closest network for one pair and generate its offspring.
     *
     * @throws TrainingException For empty data or failed evaluation.
     */
    public function Train(string|array $input, string|array $expected): void
    {
        if ($input === '' || $input === []) {
            throw TrainingException::invalidTrainingData('input cannot be empty');
        }

        if ($expected === '' || $expected === []) {
            throw TrainingException::invalidTrainingData('expected cannot be empty');
        }

        try {
            $best = $this->best_network;
            $bestScore = self::Test($best, $input, $expected);

            foreach ($this->networks as $index => $network) {
                try {
                    $score = self::Test($network, $input, $expected);
                    if ($score < $bestScore) {
                        $best = $network;
                        $bestScore = $score;
                    }
                } catch (\Exception $e) {
                    throw TrainingException::convergenceError(
                        $index,
                        $bestScore,
                        "Failed to test network {$index}: " . $e->getMessage()
                    );
                }
            }

            $this->nextGeneration($best, count($this->networks));
        } catch (TrainingException $e) {
            throw $e;
        } catch (\Exception $e) {
            throw TrainingException::invalidTrainingData(
                "Training failed: " . $e->getMessage(),
                ['input' => $input, 'expected' => $expected]
            );
        }
    }

    /**
     * Check the shape of every pair and select by mean distance over up to eight initial pairs.
     *
     * @param array $samples Pairs [$input, $target] or records with input and target keys.
     * @throws TrainingException For empty or malformed data or failed evaluation.
     */
    public function TrainBatch(array $samples): void
    {
        if (empty($samples)) {
            throw TrainingException::invalidTrainingData('training batch cannot be empty');
        }

        $pairs = [];
        foreach ($samples as $index => $sample) {
            if (isset($sample['input']) && isset($sample['target'])) {
                $pairs[] = [$sample['input'], $sample['target']];
            } elseif (isset($sample[0]) && isset($sample[1])) {
                $pairs[] = [$sample[0], $sample[1]];
            } else {
                throw TrainingException::invalidTrainingData("Invalid sample format at index {$index}");
            }
        }

        $screeningPairs = array_slice($pairs, 0, 8);

        $evaluateSubset = function (Network $net, array $evalPairs): float {
            $totalScore = 0.0;
            foreach ($evalPairs as [$in, $exp]) {
                $totalScore += self::Test($net, $in, $exp);
            }
            return $totalScore / count($evalPairs);
        };

        $best = $this->best_network;
        $bestScore = $evaluateSubset($best, $screeningPairs);

        foreach ($this->networks as $network) {
            $score = $evaluateSubset($network, $screeningPairs);
            if ($score < $bestScore) {
                $best = $network;
                $bestScore = $score;
            }
        }

        $this->nextGeneration($best, count($this->networks));
    }

    private function nextGeneration(Network $best, int $populationSize): void
    {
        $this->best_network = $best;
        $this->networks = [];

        for ($i = 0; $i < $populationSize; ++$i) {
            $this->networks[] = $this->best_network->Born($this->mutationRate);
        }
    }

    /** The winner used to generate the current population. */
    public function getBestNetwork(): Network
    {
        return $this->best_network;
    }

    public function getMutationRate(): int
    {
        return $this->mutationRate;
    }
}
