<?php
declare(strict_types=1);

namespace mc\nina\serialization;

use mc\nina\exception\SerializationException;

/** @internal A bounded cursor over the body. The trailer participates only in SHA-256. */
final class BinaryStream
{
    public int $offset = 0;
    public string $context = 'header';
    private $crc;
    private $sha;

    public function __construct(private $stream, private int $size, bool $digest = false)
    {
        $this->crc = hash_init('crc32b');
        $this->sha = $digest ? hash_init('sha256') : null;
    }

    public function require(bool $valid, string $reason): void
    {
        if (!$valid) {
            throw new SerializationException("NINA offset {$this->offset}, {$this->context}: $reason");
        }
    }

    public function remaining(): int
    {
        return $this->size - 4 - $this->offset;
    }

    private function advance(string $bytes, bool $body): void
    {
        if ($body) {
            hash_update($this->crc, $bytes);
        }
        if ($this->sha !== null) {
            hash_update($this->sha, $bytes);
        }
        $this->offset += strlen($bytes);
    }

    public function write(string $bytes, bool $body = true): void
    {
        $length = strlen($bytes);
        $this->require(!$body || $length <= $this->remaining(), 'file size limit');
        for ($i = 0; $i < $length; $i += $n) {
            $n = @fwrite($this->stream, $i === 0 ? $bytes : substr($bytes, $i));
            $this->require($n !== false && $n > 0, 'write failed');
        }
        $this->advance($bytes, $body);
    }

    public function read(int $length, bool $body = true): string
    {
        $this->require($length >= 0 && (!$body || $length <= $this->remaining()), 'truncated field');
        $bytes = '';
        while (strlen($bytes) < $length) {
            $part = @fread($this->stream, $length - strlen($bytes));
            $this->require($part !== false && $part !== '', 'short read');
            $bytes .= $part;
        }
        $this->advance($bytes, $body);
        return $bytes;
    }

    public function u32(): int
    {
        $value = unpack('V', $this->read(4))[1];
        $this->require($value >= 0, 'unsigned value exceeds platform range');
        return $value;
    }

    public function finishWrite(): void
    {
        $this->write(hash_final($this->crc, true), false);
    }

    public function finishRead(): ?string
    {
        $this->context = 'trailer';
        $this->require($this->remaining() === 0, 'unexpected length');
        $this->require(hash_final($this->crc, true) === $this->read(4, false), 'CRC mismatch');
        $this->require(fread($this->stream, 1) === '' && feof($this->stream), 'expected EOF');
        return $this->sha === null ? null : hash_final($this->sha, true);
    }
}
