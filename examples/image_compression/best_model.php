<?php
declare(strict_types=1);

namespace NinaImage;

use mc\nina\Network;
use mc\nina\serialization\BinaryModelSerializer;

/** Freeze the first minimum on disk, independent of subsequent Adam updates. */
final class BestModel
{
    private string $snapshot;
    private float $best = INF;
    private int $epoch;
    private bool $binary;

    public function __construct(string $path)
    {
        $extension = strtolower(pathinfo($path, PATHINFO_EXTENSION));
        check(in_array($extension, ['nina', 'json'], true), 'Ожидается модель .json или .nina');
        $this->binary = $extension === 'nina';
        $dir = dirname($path);
        check(is_dir($dir) || @mkdir($dir, 0777, true) || is_dir($dir), 'Не создать каталог модели');
        $this->snapshot = $dir . '/.best-' . bin2hex(random_bytes(16));
    }

    public function consider(Network $network, int $epoch, float $mse): void
    {
        if ($mse >= $this->best) {
            return;
        }
        if ($this->binary) {
            (new BinaryModelSerializer())->save($network, $this->snapshot, $this->best < INF);
        } else {
            publish([$this->snapshot => $network->Json()], [], $this->best < INF);
        }
        $this->best = $mse;
        $this->epoch = $epoch;
    }

    public function metadata(): array
    {
        $hash = hash_file('sha256', $this->snapshot);
        check($hash !== false, 'Ошибка чтения снимка');
        return ['best_epoch' => $this->epoch, 'best_validation_mse' => $this->best, 'model_sha256' => $hash];
    }

    public function stage(string $target): void
    {
        check(@rename($this->snapshot, $target), 'Ошибка подготовки модели');
    }

    public function __destruct()
    {
        if ($this->best < INF && is_file($this->snapshot)) {
            @unlink($this->snapshot);
        }
    }
}
