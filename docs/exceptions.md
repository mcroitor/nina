# Exceptions and error codes

`mc\nina\exception\NinaException` is an abstract subclass of `\Exception`.
Catch the specific subclass first. `getContext()` returns a factory-specific
array. `getDetailedMessage()` includes diagnostic context. `toArray()` returns
`type`, `message`, `code`, `file`, `line`, `context`, `severity` and `trace`.
Avoid exposing paths, input values and traces to end users.

## Factory codes

Each entry lists the static factory name and the code returned by `getCode()`.
`getSeverity()` returns `warning` for `ValidationException` and `error` for
the other five classes. A warning still throws when used with `throw`.

| Class | Factories |
|---|---|
| NetworkException | invalidArchitecture:1001, configurationError:1002, incompatibleOperation:1003 |
| LayerException | invalidSize:2001, dimensionMismatch:2002, operationError:2004 |
| TrainingException | invalidTrainingData:3001, convergenceError:3002, invalidParameters:3003, dataSizeMismatch:3004 |
| SerializationException | fileError:4001, invalidFormat:4002, versionMismatch:4003, corruptedData:4004, jsonError:4005 |
| ComputationException | domainError:5001, divisionByZero:5002, numericalOverflow:5004, invalidNumericalValue:5005 |
| ValidationException | invalidValue:6001, outOfRange:6002, missingParameter:6003, invalidArraySize:6004 |

```php
<?php
require 'src/autoload.php';
use mc\nina\exception\ValidationException;
try {
    (new MeanSquaredError())->calculate([1, 2], [1]);
} catch (ValidationException $e) {
    echo $e->getCode(), ' ', $e->getSeverity(), PHP_EOL;
    echo json_encode($e->getContext()), PHP_EOL;
}
```

```text
6004 warning
{"parameter":"target","actual":1,"expected":2}
```

Higher-level operations may wrap exceptions. For example, `Network::Calculate()`
wraps exceptions from layer evaluation in `NetworkException`. Invalid sparse
dimensions and encoder settings can throw `\InvalidArgumentException` outside
this hierarchy. PHP argument type errors are `\TypeError`.
An optimizer without a compatible `updateWithBias()` raises `NetworkException`
1003 in both `trainSingle()` and `trainBatch()`.

[Source](../src/mc/nina/exception/) · [Russian guide](ru/exceptions.md)
