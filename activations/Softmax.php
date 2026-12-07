<?php
/**
 * Softmax.php — تبدیل خروجی به توزیع احتمال
 * forward: softmax(x_i) = exp(x_i) / sum(exp(x_j))
 * backward: Jacobian کامل
 */
require_once __DIR__ . '/../core/Tensor.php';

class Softmax
{
    private ?Tensor $lastOutput = null;

    public function forward(Tensor $input): Tensor
    {
        $data = $input->toArray();
        $max = max($data);  // برای پایداری عددی
        $exp = array_map(fn($x) => exp($x - $max), $data);
        $sum = array_sum($exp);
        $output = array_map(fn($e) => $e / $sum, $exp);
        $this->lastOutput = new Tensor($output);
        return $this->lastOutput;
    }

    public function backward(Tensor $gradOutput): Tensor
    {
        if ($this->lastOutput === null) {
            throw new RuntimeException("backward() بدون forward()");
        }
        // Jacobian کامل Softmax:
        // dL/dx_i = y_i * (dL/dy_i - sum_j(dL/dy_j * y_j))
        $y = $this->lastOutput->toArray();
        $g = $gradOutput->toArray();
        $dot = 0.0;
        for ($i = 0; $i < count($y); $i++) {
            $dot += $g[$i] * $y[$i];
        }
        $result = [];
        for ($i = 0; $i < count($y); $i++) {
            $result[] = $y[$i] * ($g[$i] - $dot);
        }
        return new Tensor($result);
    }

    public function parameters(): array { return []; }
}