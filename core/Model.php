<?php
/**
 * ============================================================
 * Model.php — کلاس مدل (شبکه = دنباله‌ای از لایه‌ها)
 * ============================================================
 * این کلاس، لایه‌ها رو به ترتیب کنار هم می‌چینه و یه شبکه عصبی می‌سازه.
 * کارش:
 *   1. add(): اضافه کردن لایه به شبکه
 *   2. forward(): پاس دادن ورودی از اول تا آخر
 *   3. backward(): پاس دادن گرادیان از آخر به اول
 *   4. parameters(): برگردوندن تمام پارامترهای شبکه
 * ============================================================
 */

require_once __DIR__ . '/Module.php';
require_once __DIR__ . '/Tensor.php';

class Model
{
    /**
     * لیست لایه‌های شبکه (به ترتیب)
     * @var Module[]
     */
    private array $layers = [];


    // ============================================================
    // اضافه کردن لایه به شبکه
    // ============================================================
    /**
     * @param Module $layer لایه‌ای که باید به شبکه اضافه بشه
     */
    public function add(Module $layer): void
    {
        $this->layers[] = $layer;
    }


    // ============================================================
    // Forward: پاس دادن ورودی از اول تا آخر
    // ============================================================
    /**
     * @param Tensor $input ورودی شبکه
     * @return Tensor خروجی نهایی
     */
    public function forward(Tensor $input): Tensor
    {
        $current = $input;

        // برای هر لایه به ترتیب:
        foreach ($this->layers as $layer) {
            $current = $layer->forward($current);
        }

        return $current;
    }


    // ============================================================
    // Backward: پاس دادن گرادیان از آخر به اول
    // ============================================================
    /**
     * @param Tensor $gradOutput گرادیان خطا نسبت به خروجی نهایی
     * @return Tensor گرادیان خطا نسبت به ورودی شبکه
     */
    public function backward(Tensor $gradOutput): Tensor
    {
        $current = $gradOutput;

        // از آخرین لایه تا اولین لایه (برعکس)
        for ($i = count($this->layers) - 1; $i >= 0; $i--) {
            $current = $this->layers[$i]->backward($current);
        }

        return $current;
    }


    // ============================================================
    // parameters: برگردوندن تمام پارامترهای شبکه
    // ============================================================
    /**
     * همه‌ی پارامترهای قابل آموزش از همه‌ی لایه‌ها رو جمع می‌کنه.
     * @return Parameter[]
     */
    public function parameters(): array
    {
        $params = [];
        foreach ($this->layers as $layer) {
            foreach ($layer->parameters() as $param) {
                $params[] = $param;
            }
        }
        return $params;
    }


    // ============================================================
    // zeroGrad: صفر کردن گرادیان‌های همه‌ی پارامترها
    // ============================================================
    /**
     * قبل از هر backprop جدید، گرادیان‌های قبلی رو صفر می‌کنه.
     */
    public function zeroGrad(): void
    {
        foreach ($this->parameters() as $param) {
            $param->zeroGrad();
        }
    }


    // ============================================================
    // summary: نمایش خلاصه‌ی شبکه
    // ============================================================
    /**
     * یه خلاصه‌ی خوانا از لایه‌های شبکه چاپ می‌کنه.
     */
    public function summary(): void
    {
        echo "=== Model Summary ===\n";
        foreach ($this->layers as $i => $layer) {
            echo "  Layer " . ($i + 1) . ": " . $layer->getName() . "\n";
        }
        echo "  Total parameters: " . count($this->parameters()) . "\n";
        echo "=====================\n";
    }
    // ============================================================
    // save: ذخیره‌ی وزن‌ها به فایل JSON
    // ============================================================
    public function save(string $file): void
    {
        $data = [];
        foreach ($this->parameters() as $param) {
            $data[] = $param->toArray();
        }
        file_put_contents($file, json_encode($data, JSON_PRETTY_PRINT));
    }

    // ============================================================
    // loadWeights: بازیابی وزن‌ها از فایل JSON
    // ============================================================
    public function loadWeights(string $file): void
    {
        if (!file_exists($file)) {
            throw new InvalidArgumentException("فایل مدل پیدا نشد: $file");
        }

        $data = json_decode(file_get_contents($file), true);
        if (!is_array($data)) {
            throw new InvalidArgumentException("فایل مدل معتبر نیست: $file");
        }

        $params = $this->parameters();
        if (count($data) !== count($params)) {
            throw new InvalidArgumentException("تعداد پارامترها با مدل هم‌خوان نیست");
        }

        foreach ($data as $i => $weights) {
            $params[$i]->setData($weights);
        }
    }
}