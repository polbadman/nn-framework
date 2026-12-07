<?php
/**
 * ============================================================
 * SGD.php — Stochastic Gradient Descent (گرادیان کاهشی تصادفی)
 * ============================================================
 * ساده‌ترین بهینه‌ساز: w = w - lr * grad
 * ============================================================
 */

require_once __DIR__ . '/Optimizer.php';

class SGD extends Optimizer
{
    /**
     * یه قدم آپدیت: هر پارامتر رو با گرادیانش آپدیت می‌کنه
     */
    public function step(): void
    {
        foreach ($this->params as $p) {
            $p->update($this->lr);
        }
    }
}