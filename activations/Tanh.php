<?php
/**
 * Tanh.php — تابع تانژانت هیپربولیک
 * forward: (exp(x) - exp(-x)) / (exp(x) + exp(-x))
 * backward: 1 - output²
 */
require_once __DIR__ . '/../core/Tensor.php';

class Tanh
{
    private ?Tensor $lastOutput = null;

    public function forward(Tensor $input): Tensor
    {
        $output = $input->map(fn($x) => tanh($x));
        $this->lastOutput = $output;
        return $output;
    }

    public function backward(Tensor $gradOutput): Tensor
    {
        if ($this->lastOutput === null) {
            throw new RuntimeException("backward() بدون forward()");
        }
        // مشتق tanh: 1 - tanh²(x) = 1 - output²
        $derivative = $this->lastOutput->map(fn($t) => 1 - $t * $t);
        return $gradOutput->mul($derivative);
    }

    public function parameters(): array { return []; }
}