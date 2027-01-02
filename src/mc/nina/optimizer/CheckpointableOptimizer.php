<?php
declare(strict_types=1);

namespace mc\nina\optimizer;

/** Optional rollback of optimizer state for a single trainer update. */
interface CheckpointableOptimizer extends BiasAwareOptimizer
{
    /** Return a callback that restores the state on this same optimizer instance. */
    public function optimizerRollback(): \Closure;
}
