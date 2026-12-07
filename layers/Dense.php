<?php
/**
 * ============================================================
 * Dense.php — لایه‌ی تمام‌متصل (Fully Connected)
 * ============================================================
 * این لایه، قلب هر شبکه عصبیه. کارش اینه که:
 *   1. ورودی رو در وزن‌ها ضرب می‌کنه (ضرب ماتریسی)
 *   2. بایاس رو اضافه می‌کنه
 *   3. خروجی رو به تابع فعال‌سازی پاس می‌ده (اگه تنظیم شده باشه)
 *
 * فرمول: output = activation(input · weights + bias)
 * ============================================================
 */

require_once __DIR__ . '/../core/Module.php';
require_once __DIR__ . '/../core/Parameter.php';
require_once __DIR__ . '/../core/Tensor.php';

class Dense extends Module
{
    /**
     * ماتریس وزن‌ها
     * ابعاد: [input_size, output_size]
     */
    private Parameter $weights;

    /**
     * بردار بایاس
     * ابعاد: [output_size]
     */
    private Parameter $bias;

    /**
     * تابع فعال‌سازی (اگه null باشه، بدون فعال‌سازی)
     */
    private $activation;

    /**
     * کش کردن ورودی برای استفاده در backward
     */
    private ?Tensor $lastInput = null;

    /**
     * کش کردن خروجی قبل از فعال‌سازی (برای مشتق)
     */
    private ?Tensor $lastZ = null;


    // ============================================================
    // سازنده
    // ============================================================
    /**
     * @param int $inputSize تعداد ورودی‌ها
     * @param int $outputSize تعداد خروجی‌ها (تعداد نرون‌های این لایه)
     * @param callable|null $activation تابع فعال‌سازی (اختیاری)
     */
    public function __construct(int $inputSize, int $outputSize, ?callable $activation = null)
    {
        // مقداردهی اولیه‌ی وزن‌ها با اعداد تصادفی کوچک
        // بازه: [-0.5, 0.5] — برای sigmoid مناسبه
        $weightsData = [];
        for ($i = 0; $i < $inputSize; $i++) {
            $row = [];
            for ($j = 0; $j < $outputSize; $j++) {
                $row[] = (mt_rand() / mt_getrandmax()) - 0.5;
            }
            $weightsData[] = $row;
        }
        $this->weights = new Parameter($weightsData);

        // مقداردهی اولیه‌ی بایاس‌ها با صفر
        $biasData = array_fill(0, $outputSize, 0.0);
        $this->bias = new Parameter($biasData);

        // ذخیره‌ی تابع فعال‌سازی
        $this->activation = $activation;
    }


    // ============================================================
    // Forward: محاسبه‌ی خروجی
    // ============================================================
    /**
     * @param Tensor $input ورودی (بردار)
     * @return Tensor خروجی (بردار)
     */
    public function forward(Tensor $input): Tensor
    {
        // ۱. کش کردن ورودی برای backward
        $this->lastInput = $input;

        // ۲. محاسبه‌ی z = input · weights + bias
        $z = $input->dot($this->weights)->add($this->bias);

        // ۳. کش کردن z برای backward (قبل از فعال‌سازی)
        $this->lastZ = $z;

        // ۴. اعمال تابع فعال‌سازی (اگه تنظیم شده باشه)
        if ($this->activation !== null) {
            return $z->map($this->activation);
        }

        return $z;
    }


    // ============================================================
    // Backward: محاسبه‌ی گرادیان
    // ============================================================
    /**
     * @param Tensor $gradOutput گرادیان خطا نسبت به خروجی این لایه
     * @return Tensor گرادیان خطا نسبت به ورودی این لایه
     */
    public function backward(Tensor $gradOutput): Tensor
    {
        if ($this->lastInput === null || $this->lastZ === null) {
            throw new RuntimeException("backward() بدون forward() صدا زده شد!");
        }

        // ۱. اگه تابع فعال‌سازی داریم، باید گرادیان رو از مشتقش رد کنیم
        if ($this->activation !== null) {
            $zValues = $this->lastZ->toArray();
            $gradValues = $gradOutput->toArray();
            $derivative = [];
            
            for ($i = 0; $i < count($gradValues); $i++) {
                // مشتق sigmoid: s'(x) = s(x) * (1 - s(x))
                // برای سادگی، فرض می‌کنیم activation = sigmoid
                $s = 1 / (1 + exp(-$zValues[$i]));
                $derivative[] = $gradValues[$i] * ($s * (1 - $s));
            }
            $gradOutput = new Tensor($derivative);
        }

        // ۲. گرادیان نسبت به وزن‌ها: input^T · gradOutput
        //    ابعاد: [input_size, output_size]
        // $weightsGrad = $this->lastInput->dot($gradOutput);

        // ۲. گرادیان نسبت به وزن‌ها: outer(input, gradOutput)
        //    ابعاد: [input_size, output_size]
        //    gradWeights[i][j] = input[i] * gradOutput[j]
        $weightsGrad = $this->lastInput->outer($gradOutput);
        // در واقع: gradWeights[i][j] = input[i] * gradOutput[j]
        // این یعنی: gradWeights = outer product of input and gradOutput

        // ۳. گرادیان نسبت به بایاس: gradOutput
        $biasGrad = new Tensor($gradOutput->toArray());

        // ۴. گرادیان نسبت به ورودی: gradOutput · weights^T
        $inputGrad = $gradOutput->dot($this->weights->transpose());

        // ۵. ذخیره‌ی گرادیان‌ها برای آپدیت وزن‌ها
        // (در نسخه‌ی بعدی، این کار توسط Optimizer انجام می‌شه)
        $this->weights->setGrad($weightsGrad);
        $this->bias->setGrad($biasGrad);

        return $inputGrad;
    }


    // ============================================================
    // parameters: برگردوندن وزن‌ها و بایاس
    // ============================================================
    /**
     * @return Parameter[]
     */
    public function parameters(): array
    {
        return [$this->weights, $this->bias];
    }
}