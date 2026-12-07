<?php
/**
 * ============================================================
 * Loss.php — کلاس پایه‌ی توابع خطا
 * ============================================================
 * هر تابع خطا (MSE، CrossEntropy و...) باید این کلاس رو extend کنه
 * و دو متد forward و backward رو پیاده‌سازی کنه.
 * ============================================================
 */

require_once __DIR__ . '/../core/Tensor.php';

abstract class Loss
{
    /**
     * محاسبه‌ی خطا
     *
     * @param Tensor $pred پیش‌بینی مدل
     * @param Tensor $target مقدار هدف (ground truth)
     * @return float مقدار خطا (عدد)
     */
    abstract public function forward(Tensor $pred, Tensor $target): float;

    /**
     * محاسبه‌ی گرادیان خطا نسبت به پیش‌بینی
     *
     * @return Tensor گرادیان (هم‌شکل با pred)
     */
    abstract public function backward(): Tensor;
}