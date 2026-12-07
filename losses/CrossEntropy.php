<?php
/**
 * CrossEntropy.php — آنتروپی متقاطع
 * forward: -sum(target_i * log(pred_i))
 * backward: pred - target  (وقتی با Softmax ترکیب بشه)
 */
require_once __DIR__ . '/Loss.php';

class CrossEntropy extends Loss
{
    private ?Tensor $lastPred = null;
    private ?Tensor $lastTarget = null;

    public function forward(Tensor $pred, Tensor $target): float
    {
        $this->lastPred = $pred;
        $this->lastTarget = $target;

        $p = $pred->toArray();
        $t = $target->toArray();
        $loss = 0.0;
        for ($i = 0; $i < count($p); $i++) {
            $pi = max($p[$i], 1e-12);  // جلوگیری از log(0)
            $loss -= $t[$i] * log($pi);
        }
        return $loss;
    }

    public function backward(): Tensor
    {
        if ($this->lastPred === null || $this->lastTarget === null) {
            throw new RuntimeException("backward() بدون forward()");
        }
        // gradient = pred - target (وقتی CrossEntropy + Softmax)
        return $this->lastPred->sub($this->lastTarget);
    }
}