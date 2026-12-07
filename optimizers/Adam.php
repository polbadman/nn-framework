<?php
/**
 * Adam.php — Adaptive Moment Estimation
 * ترکیب Momentum + RMSProp
 */
require_once __DIR__ . '/Optimizer.php';

class Adam extends Optimizer
{
    private float $beta1;
    private float $beta2;
    private float $epsilon;
    private array $m = [];
    private array $v = [];
    private int $t = 0;

    public function __construct(array $params, float $lr = 0.001, float $beta1 = 0.9, float $beta2 = 0.999, float $epsilon = 1e-8)
    {
        parent::__construct($params, $lr);
        $this->beta1 = $beta1;
        $this->beta2 = $beta2;
        $this->epsilon = $epsilon;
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
            $this->m[$i] = new Tensor($zeros);
            $this->v[$i] = new Tensor($zeros);
        }
    }

    public function step(): void
    {
        $this->t++;
        foreach ($this->params as $i => $p) {
            $grad = $p->grad();
            $m = $this->m[$i];
            $v = $this->v[$i];

            // m = beta1 * m + (1 - beta1) * grad
            $newM = $m->scale($this->beta1)->add($grad->scale(1 - $this->beta1));
            // v = beta2 * v + (1 - beta2) * grad²
            $gradSq = $grad->mul($grad);
            $newV = $v->scale($this->beta2)->add($gradSq->scale(1 - $this->beta2));

            $this->m[$i] = $newM;
            $this->v[$i] = $newV;

            // bias correction
            $mHat = $newM->scale(1 / (1 - pow($this->beta1, $this->t)));
            $vHat = $newV->scale(1 / (1 - pow($this->beta2, $this->t)));

            // w = w - lr * mHat / (sqrt(vHat) + epsilon)
            $denom = $vHat->map(fn($x) => sqrt($x) + $this->epsilon);
            $update = $mHat->mul($denom->map(fn($x) => 1 / $x))->scale($this->lr);
            $newW = $p->sub($update);
            $p->setData($newW->toArray());
        }
    }
}