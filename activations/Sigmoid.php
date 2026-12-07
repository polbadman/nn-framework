<?php
/**
 * Sigmoid.php — تابع سیگموید
 * forward: 1 / (1 + exp(-x))
 * backward: output * (1 - output)
 */
require_once __DIR__ . '/../core/Tensor.php';

class Sigmoid
{
    private ?Tensor $lastOutput = null;

    public function forward(Tensor $input): Tensor
    {
        $output = $input->map(fn($x) => 1 / (1 + exp(-$x)));
        $this->lastOutput = $output;
        return $output;
    }

    public function backward(Tensor $gradOutput): Tensor
    {
        if ($this->lastOutput === null) {
            throw new RuntimeException("backward() بدون forward()");
        }
        // مشتق sigmoid: s * (1 - s)
        $derivative = $this->lastOutput->map(fn($s) => $s * (1 - $s));
        return $gradOutput->mul($derivative);
    }

    public function parameters(): array { return []; }
}