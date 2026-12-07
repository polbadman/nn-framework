<?php
/**
 * ============================================================
 * Module.php — کلاس پایه برای همه‌ی لایه‌های فریم‌ورک
 * ============================================================
 * هر لایه‌ای (Dense, Activation, ...) باید از این کلاس ارث‌بری کنه
 * و این ۳ متد رو پیاده‌سازی کنه:
 *   1. forward($input): محاسبه خروجی
 *   2. backward($grad_output): محاسبه گرادیان ورودی
 *   3. parameters(): برگردوندن لیست وزن‌های قابل آموزش
 * ============================================================
 */

require_once __DIR__ . '/Parameter.php';
require_once __DIR__ . '/Tensor.php';

abstract class Module
{
    /**
     * محاسبه‌ی خروجی لایه (Forward Pass)
     *
     * @param Tensor $input ورودی لایه
     * @return Tensor خروجی لایه
     */
    abstract public function forward(Tensor $input): Tensor;

    /**
     * محاسبه‌ی گرادیان ورودی لایه (Backward Pass)
     * این متد باید گرادیان خطا رو نسبت به ورودی لایه حساب کنه.
     * (یعنی از خطا، مشتق بگیره و به لایه‌ی قبلی پاس بده)
     *
     * @param Tensor $grad_output گرادیان خطا نسبت به خروجی این لایه
     * @return Tensor گرادیان خطا نسبت به ورودی این لایه
     */
    abstract public function backward(Tensor $grad_output): Tensor;

    /**
     * برگردوندن لیست پارامترهای قابل آموزش (وزن‌ها و بایاس‌ها)
     * برای اینکه Optimizer بتونه آپدیتشون کنه.
     *
     * @return Parameter[] لیست پارامترها (ممکنه خالی باشه)
     */
    abstract public function parameters(): array;

    /**
     * صفر کردن گرادیان‌های تمام پارامترهای این لایه
     * قبل از هر backprop جدید صدا زده می‌شه.
     */
    public function zeroGrad(): void
    {
        foreach ($this->parameters() as $param) {
            $param->zeroGrad();
        }
    }

    /**
     * گرفتن نام کلاس (برای دیباگ)
     */
    public function getName(): string
    {
        return static::class;
    }
}