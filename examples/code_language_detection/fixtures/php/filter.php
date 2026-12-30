<?php
declare(strict_types=1);

function booksBy(array $catalogue, string $author): array
{
    return array_filter($catalogue, fn($book) => $book['author'] === $author);
}
