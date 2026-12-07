<?php
/**
 * ============================================================
 * test_gates.php — آموزش گیت‌های AND, OR, XOR
 * ============================================================
 * هدف: اثبات اینکه فریم‌ورک از عهده‌ی مسائل کلاسیک برمیاد.
 * - AND, OR: خطی جداپذیر → بدون لایه مخفی
 * - XOR: غیرخطی → نیاز به لایه مخفی
 * ============================================================
 */

require_once '../core/Tensor.php';
require_once '../core/Parameter.php';
require_once '../core/Module.php';
require_once '../core/Model.php';
require_once '../layers/Dense.php';
require_once '../layers/Activation.php';
require_once '../losses/Loss.php';
require_once '../losses/MSE.php';
require_once '../optimizers/Optimizer.php';
require_once '../optimizers/SGD.php';

$sigmoid = fn($x) => 1 / (1 + exp(-$x));
$sigmoidDerivative = fn($x) => $x * (1 - $x);

// ============================================================
// تابع آموزش یه گیت
// ============================================================
/**
 * @param string $name نام گیت (AND, OR, XOR)
 * @param array $dataset آرایه‌ای از ['input' => Tensor, 'target' => Tensor]
 * @param int $hiddenSize تعداد نرون لایه مخفی (0 = بدون لایه مخفی)
 * @param int $epochs تعداد epoch
 * @param float $lr نرخ یادگیری
 */
function trainGate(string $name, array $dataset, int $hiddenSize, int $epochs, float $lr)
{
    global $sigmoid, $sigmoidDerivative;

    // ساخت مدل
    $model = new Model();
    if ($hiddenSize > 0) {
        $model->add(new Dense(2, $hiddenSize));
        $model->add(new Activation($sigmoid, $sigmoidDerivative));
    }
    $model->add(new Dense($hiddenSize > 0 ? $hiddenSize : 2, 1));
    $model->add(new Activation($sigmoid, $sigmoidDerivative));

    $mse = new MSE();
    $optimizer = new SGD($model->parameters(), $lr);

    echo "\n========== آموزش گیت $name ==========\n";
    echo "تعداد نمونه‌ها: " . count($dataset) . "\n";
    echo "لایه مخفی: " . ($hiddenSize > 0 ? $hiddenSize . " نرون" : "ندارد") . "\n";

    // حلقه‌ی آموزش
    for ($epoch = 1; $epoch <= $epochs; $epoch++) {
        $totalLoss = 0.0;
        foreach ($dataset as $sample) {
            $optimizer->zeroGrad();
            $pred = $model->forward($sample['input']);
            $totalLoss += $mse->forward($pred, $sample['target']);
            $gradOutput = $mse->backward();
            $model->backward($gradOutput);
            $optimizer->step();
        }
        $avgLoss = $totalLoss / count($dataset);

        if ($epoch % 500 == 0 || $epoch == 1) {
            echo "Epoch $epoch: loss = $avgLoss\n";
        }
    }

    // ارزیابی نهایی
    echo "\n--- ارزیابی نهایی ---\n";
    $correct = 0;
    foreach ($dataset as $sample) {
        $pred = $model->forward($sample['input']);
        $predVal = $pred->get(0);
        $targetVal = $sample['target']->get(0);
        $predBin = $predVal >= 0.5 ? 1 : 0;
        $isCorrect = ($predBin == $targetVal);
        if ($isCorrect) $correct++;

        $status = $isCorrect ? "✅" : "❌";
        echo "input: " . $sample['input'] .
             " | pred: " . round($predVal, 4) .
             " | target: " . $targetVal .
             " $status\n";
    }
    echo "دقت: $correct/" . count($dataset) . "\n";
}

// ============================================================
// دیتاست گیت‌ها
// ============================================================

$AND = [
    ['input' => new Tensor([0.0, 0.0]), 'target' => new Tensor([0.0])],
    ['input' => new Tensor([0.0, 1.0]), 'target' => new Tensor([0.0])],
    ['input' => new Tensor([1.0, 0.0]), 'target' => new Tensor([0.0])],
    ['input' => new Tensor([1.0, 1.0]), 'target' => new Tensor([1.0])],
];

$OR = [
    ['input' => new Tensor([0.0, 0.0]), 'target' => new Tensor([0.0])],
    ['input' => new Tensor([0.0, 1.0]), 'target' => new Tensor([1.0])],
    ['input' => new Tensor([1.0, 0.0]), 'target' => new Tensor([1.0])],
    ['input' => new Tensor([1.0, 1.0]), 'target' => new Tensor([1.0])],
];

$XOR = [
    ['input' => new Tensor([0.0, 0.0]), 'target' => new Tensor([0.0])],
    ['input' => new Tensor([0.0, 1.0]), 'target' => new Tensor([1.0])],
    ['input' => new Tensor([1.0, 0.0]), 'target' => new Tensor([1.0])],
    ['input' => new Tensor([1.0, 1.0]), 'target' => new Tensor([0.0])],
];

// ============================================================
// اجرا
// ============================================================
trainGate("AND", $AND, 0, 2000, 1.0);   // بدون لایه مخفی
trainGate("OR",  $OR,  0, 2000, 1.0);   // بدون لایه مخفی
trainGate("XOR", $XOR, 4, 5000, 1.0);   // با ۴ نرون مخفی