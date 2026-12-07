<?php
/**
 * ============================================================
 * Parameter.php — نسخه ۰.۱
 * ============================================================
 * یه Tensor که "قابل یادگیری" هست.
 * یعنی علاوه بر داده، گرادیانش رو هم نگه می‌داره.
 * ============================================================
 */

require_once __DIR__ . '/Tensor.php';

class Parameter extends Tensor
{
    /**
     * گرادیان (مشتق خطا نسبت به این وزن)
     * هم‌شکل با داده است: مثلاً اگه داده [2,3] باشه، گرادیان هم [2,3] هست.
     * مقدار اولیه: null (یعنی هنوز محاسبه نشده)
     */
    private ?Tensor $grad = null;


    // ============================================================
    // سازنده
    // ============================================================
    public function __construct(array $data)
    {
        // از سازنده‌ی Tensor استفاده می‌کنیم
        parent::__construct($data);
    }


    // ============================================================
    // گرادیان
    // ============================================================

    /**
     * ذخیره‌ی گرادیان جدید
     * (معمولاً توسط لایه‌ها یا تابع خطا صدا زده می‌شه)
     */
    public function setGrad(Tensor $grad): void
    {
        $this->grad = $grad;
    }

    /**
     * گرفتن گرادیان
     * اگه هنوز محاسبه نشده باشه، یه Tensor صفر برمی‌گردونه
     */
    public function grad(): Tensor
    {
        if ($this->grad === null) {
            // اگه null بود، یه Tensor هم‌شکل با صفر برمی‌گردونیم
            $zeros = array_fill(0, $this->shape()[0], 0.0);
            if ($this->ndim() === 2) {
                $zeros = [];
                for ($i = 0; $i < $this->shape()[0]; $i++) {
                    $zeros[] = array_fill(0, $this->shape()[1], 0.0);
                }
            }
            return new Tensor($zeros);
        }
        return $this->grad;
    }

    /**
     * صفر کردن گرادیان
     * قبل از هر backprop جدید، باید گرادیان قبلی صفر بشه.
     * وگرنه گرادیان‌ها روی هم جمع میشن (که در بعضی موارد خوبه، ولی اینجا نه).
     */
    public function zeroGrad(): void
    {
        $this->grad = null;
    }


    // ============================================================
    // اعمال آپدیت (توسط Optimizer صدا زده می‌شه)
    // ============================================================

    /**
     * کم کردن گرادیان (ضربدر نرخ یادگیری) از مقدار فعلی
     * فرمول: w = w - (lr * grad)
     *
     * @param float $learningRate نرخ یادگیری
     */
    public function update(float $learningRate): void
    {
        $g = $this->grad();
        
        if ($this->ndim() === 1) {
            // بردار
            $newData = [];
            $currentData = $this->toArray();
            for ($i = 0; $i < $this->shape()[0]; $i++) {
                $newData[] = $currentData[$i] - ($learningRate * $g->get($i));
            }
            $this->setData($newData); // استفاده از setData توی Tensor
        } else {
            // ماتریس
            $newData = [];
            $currentData = $this->toArray();
            for ($i = 0; $i < $this->shape()[0]; $i++) {
                $row = [];
                for ($j = 0; $j < $this->shape()[1]; $j++) {
                    $row[] = $currentData[$i][$j] - ($learningRate * $g->get($i, $j));
                }
                $newData[] = $row;
            }
            $this->setData($newData); // استفاده از setData توی Tensor
        }
    }
}