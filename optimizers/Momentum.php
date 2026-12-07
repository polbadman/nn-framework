<?php
/**
 * Momentum.php — SGD با مومنتوم
 * فرمول:
 *   v = beta * v - lr * grad
 *   w = w + v
 * beta معمولاً 0.9
 */
require_once __DIR__ . '/Optimizer.php';

class Momentum extends Optimizer
{
    private float $beta;
    private array $velocities = [];

    public function __construct(array $params, float $lr = 0.01, float $beta = 0.9)
    {
        parent::__construct($params, $lr);
        $this->beta = $beta;
        // velocity اولیه = صفر هم‌شکل با هر پارامتر
        foreach ($params as $i => $p) {
            $shape = $p->shape();
            if (count($shape) === 1) {
                $zeros = array_fill(0, $shape[0], 0.0);
            } else {
                $zeros = [];
                for ($r = 0; $r < $shape[0]; $r++) {
                    $zeros[] = array_fill(0, $shape[1], 0.0);
                }
            }
            $this->velocities[$i] = new Tensor($zeros);
        }
    }

    public function step(): void
    {
        foreach ($this->params as $i => $p) {
            $grad = $p->grad();
            $v = $this->velocities[$i];
            // v = beta * v - lr * grad
            $newV = $v->scale($this->beta)->sub($grad->scale($this->lr));
            $this->velocities[$i] = $newV;
            // w = w + v
            $newW = $p->add($newV);
            $p->setData($newW->toArray());
        }
    }
}