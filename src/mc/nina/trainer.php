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
     * Compute Euclidean distance between equally sized byte vectors.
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

            if (!array_is_list($expected) || count($expected) !== count($calculated)) {
                throw new \InvalidArgumentException('Expected a target list matching the output width');
            }
            foreach ($expected as $value) {
                if (!\mc\is_byte($value)) {
                    throw new \InvalidArgumentException('Targets must be whole numbers in [0,255]');
                }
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
     * Select by mean distance over the entire batch.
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
            $input = is_array($sample) ? ($sample['input'] ?? $sample[0] ?? null) : null;
            $target = is_array($sample) ? ($sample['target'] ?? $sample[1] ?? null) : null;
            if ((!is_string($input) && !is_array($input)) || (!is_string($target) && !is_array($target))) {
                throw TrainingException::invalidTrainingData("Invalid sample format at index {$index}");
            }
            $pairs[] = [$input, $target];
        }

        $evaluate = static function (Network $net) use ($pairs): float {
            $totalScore = 0.0;
            foreach ($pairs as [$in, $exp]) {
                $totalScore += self::Test($net, $in, $exp);
            }
            return $totalScore / count($pairs);
        };

        $best = $this->best_network;
        $bestScore = $evaluate($best);

        foreach ($this->networks as $network) {
            $score = $evaluate($network);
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
