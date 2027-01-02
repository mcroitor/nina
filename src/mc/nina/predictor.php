<?php

namespace mc\nina;

use mc\nina\exception\ValidationException;
use mc\nina\exception\ComputationException;
use function mc\string2array;
use function mc\array2string;

/**
 * Binary string adapter for network inference.
 *
 * @author Mihail Croitor
 */
class Predictor{
    private Network $network;

    public function __construct(Network $network){
        $this->network = $network;
    }

    /**
     * Return one byte per network output.
     *
     * @throws ValidationException For empty input.
     * @throws ComputationException If inference or conversion fails.
     */
    public function Predict(string $input): string{
        if ($input === '') {
            throw ValidationException::invalidValue('input', 'empty string', 'non-empty string');
        }

        try {
            $values = string2array($input);
            $result = $this->network->Calculate($values);

            foreach ($result as $index => $value) {
                if (!is_finite($value)) {
                    throw ComputationException::invalidNumericalValue(
                        $value,
                        "prediction result at index {$index}"
                    );
                }
            }

            return array2string($result);
        } catch (ComputationException $e) {
            throw $e;
        } catch (\Exception $e) {
            throw ComputationException::domainError(
                'prediction',
                $input,
                $e->getMessage()
            );
        }
    }
}
