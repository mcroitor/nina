<?php
declare(strict_types=1);

namespace mc\nina\serialization;

use mc\nina\exception\SerializationException;

/** @internal Local files only. Publish a complete sibling without truncating the destination. */
final class ModelFile
{
    public static function write(string $path, bool $overwrite, callable $write): void
    {
        $dir = dirname($path);
        if ($path === '' || str_contains($path, '://') || !is_dir($dir) || is_link($path)
            || (file_exists($path) && (!$overwrite || !is_file($path)))) {
            throw SerializationException::fileError('write', $path, 'Invalid or occupied output path');
        }
        $tmp = $dir . '/.nina-' . bin2hex(random_bytes(16));
        $stream = @fopen($tmp, 'xb');
        if (!$stream) {
            throw SerializationException::fileError('write', $path, 'Cannot create temporary model');
        }
        try {
            $write($stream);
            if (!fflush($stream) || !fclose($stream)) {
                throw SerializationException::fileError('write', $path, 'Cannot flush model');
            }
            // link fails atomically if another writer has already published this path.
            if (!($overwrite ? @rename($tmp, $path) : @link($tmp, $path))) {
                throw SerializationException::fileError('write', $path, 'Cannot publish model');
            }
        } finally {
            if (is_resource($stream)) {
                fclose($stream);
            }
            if (is_file($tmp)) {
                @unlink($tmp);
            }
        }
    }
}
