<?php
/**
 * ReLU.php — Rectified Linear Unit
 * forward: max(0, x)
 * backward: 1 if x > 0, else 0
 */
require_once __DIR__ . '/../core/Tensor.php';

class ReLU
{
    private ?Tensor $lastInput = null;

    public function forward(Tensor $input): Tensor
    {
        $this->lastInput = $input;
        return $input->map(fn($x) => max(0.0, $x));
    }

    public function backward(Tensor $gradOutput): Tensor
    {
        if ($this->lastInput === null) {
            throw new RuntimeException("backward() بدون forward()");
        }
        // مشتق ReLU: 1 اگر x > 0، وگرنه 0
        $derivative = $this->lastInput->map(fn($x) => $x > 0 ? 1.0 : 0.0);
        return $gradOutput->mul($derivative);
    }

    public function parameters(): array { return []; }
}