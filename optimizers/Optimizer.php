<?php
/**
 * ============================================================
 * Optimizer.php — کلاس پایه‌ی بهینه‌سازها
 * ============================================================
 * هر بهینه‌ساز (SGD، Momentum، Adam و...) باید این کلاس رو extend کنه
 * و متد step رو پیاده‌سازی کنه.
 * ============================================================
 */

require_once __DIR__ . '/../core/Parameter.php';

abstract class Optimizer
{
    /**
     * لیست پارامترهای قابل آموزش
     * @var Parameter[]
     */
    protected array $params;

    /**
     * نرخ یادگیری
     */
    protected float $lr;

    /**
     * @param Parameter[] $params لیست پارامترها (از Model::parameters())
     * @param float $lr نرخ یادگیری
     */
    public function __construct(array $params, float $lr = 0.01)
    {
        $this->params = $params;
        $this->lr = $lr;
    }

    /**
     * یه قدم آپدیت وزن‌ها
     * هر بهینه‌ساز باید این رو پیاده‌سازی کنه
     */
    abstract public function step(): void;

    /**
     * صفر کردن گرادیان‌های همه‌ی پارامترها
     * قبل از هر backprop جدید صدا زده می‌شه
     */
    public function zeroGrad(): void
    {
        foreach ($this->params as $p) {
            $p->zeroGrad();
        }
    }
}