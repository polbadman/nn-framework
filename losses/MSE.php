<?php
/**
 * ============================================================
 * MSE.php — Mean Squared Error (میانگین مربع خطا)
 * ============================================================
 * فرمول: MSE = (1/n) * Σ (pred_i - target_i)²
 * گرادیان: dMSE/dpred_i = (2/n) * (pred_i - target_i)
 * ============================================================
 */

require_once __DIR__ . '/Loss.php';

class MSE extends Loss
{
    /**
     * کش کردن pred و target برای backward
     */
    private ?Tensor $lastPred = null;
    private ?Tensor $lastTarget = null;


    // ============================================================
    // Forward: محاسبه‌ی خطا
    // ============================================================
    /**
     * @param Tensor $pred پیش‌بینی مدل
     * @param Tensor $target مقدار هدف
     * @return float مقدار MSE
     */
    public function forward(Tensor $pred, Tensor $target): float
    {
        // ۱. کش کردن برای backward
        $this->lastPred = $pred;
        $this->lastTarget = $target;

        // ۲. diff = pred - target
        $diff = $pred->sub($target);

        // ۳. مربع کردن عنصر به عنصر: diff * diff
        $squared = $diff->mul($diff);

        // ۴. میانگین
        return $squared->mean();
    }


    // ============================================================
    // Backward: محاسبه‌ی گرادیان
    // ============================================================
    /**
     * @return Tensor گرادیان خطا نسبت به pred
     */
    public function backward(): Tensor
    {
        if ($this->lastPred === null || $this->lastTarget === null) {
            throw new RuntimeException("backward() بدون forward() صدا زده شد!");
        }

        // dMSE/dpred_i = (2/n) * (pred_i - target_i)
        $n = $this->lastPred->size();
        $diff = $this->lastPred->sub($this->lastTarget);
        return $diff->scale(2.0 / $n);
    }
}