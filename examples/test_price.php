<?php
/**
 * test_price.php — regression قیمت
 * ورودی: area (0..1) — خروجی: price (0..1)
 * رابطه: price = (2*area + 1) / 3
 * مدل: Dense(1,4) → ReLU → Dense(4,1)  (بدون Sigmoid روی خروجی!)
 */

require_once '../core/Tensor.php';
require_once '../core/Parameter.php';
require_once '../core/Module.php';
require_once '../core/Model.php';
require_once '../layers/Dense.php';
require_once '../layers/Activation.php';
require_once '../activations/ReLU.php';
require_once '../losses/Loss.php';
require_once '../losses/MSE.php';
require_once '../optimizers/Optimizer.php';
require_once '../optimizers/SGD.php';
require_once '../utils/DataLoader.php';
require_once '../utils/Metrics.php';

// dataset: ۱۰ نمونه، area از 0.1 تا 1.0
$dataset = [];
for ($i = 1; $i <= 10; $i++) {
    $area = $i / 10.0;
    $price = (2 * $area + 1) / 3;  // نرمال‌شده
    $dataset[] = [
        'input'  => new Tensor([$area]),
        'target' => new Tensor([$price]),
    ];
}

// مدل: 1 → 4 (ReLU) → 1 (بدون activation)
$relu = new ReLU();
$model = new Model();
$model->add(new Dense(1, 4));
$model->add(new Activation(fn($x) => $relu->forward(new Tensor([$x]))->get(0), fn($x) => $x > 0 ? 1.0 : 0.0));
$model->add(new Dense(4, 1));
// بدون activation روی خروجی — خروجی پیوسته

$mse = new MSE();
$optimizer = new SGD($model->parameters(), 0.01);
$loader = new DataLoader($dataset, 4, false);

echo "=== Regression قیمت ===\n";

for ($epoch = 1; $epoch <= 10000; $epoch++) {
    $totalLoss = 0.0;
    foreach ($loader->batches() as $batch) {
        foreach ($batch as $sample) {
            $optimizer->zeroGrad();
            $pred = $model->forward($sample['input']);
            $totalLoss += $mse->forward($pred, $sample['target']);
            $gradOutput = $mse->backward();
            $model->backward($gradOutput);
            $optimizer->step();
        }
    }
    if ($epoch % 1000 == 0) {
        $avgLoss = $totalLoss / count($dataset);
        echo "Epoch $epoch: loss = " . round($avgLoss, 6) . "\n";
    }
}

// ارزیابی
echo "\n--- ارزیابی ---\n";
$preds = [];
$targets = [];
foreach ($dataset as $sample) {
    $pred = $model->forward($sample['input']);
    $predVal = $pred->get(0);
    $targetVal = $sample['target']->get(0);
    $preds[] = $predVal;
    $targets[] = $targetVal;
    echo sprintf("area=%.1f | pred=%.4f | target=%.4f | diff=%.4f\n",
        $sample['input']->get(0), $predVal, $targetVal, abs($predVal - $targetVal));
}

echo "\nMSE: " . Metrics::mse($preds, $targets) . "\n";