<?php
/**
 * test_even_odd.php — تشخیص زوج/فرد
 * ورودی: n/10 (نرمال‌شده) — خروجی: 0 (زوج) یا 1 (فرد)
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
require_once '../utils/DataLoader.php';
require_once '../utils/Metrics.php';

$sigmoid = fn($x) => 1 / (1 + exp(-$x));
$sigmoidDerivative = fn($x) => $x * (1 - $x);

// dataset: 0 تا 9، برچسب: زوج=0، فرد=1
$dataset = [];
for ($n = 0; $n <= 9; $n++) {
    $dataset[] = [
        'input'  => new Tensor([$n / 10.0]),
        'target' => new Tensor([$n % 2 == 0 ? 0.0 : 1.0]),
    ];
}
// var_dump(0/10.0);die();
// مدل: 1 → 4 → 1
$model = new Model();
$model->add(new Dense(1, 10));
$model->add(new Activation($sigmoid, $sigmoidDerivative));
$model->add(new Dense(10, 1));
$model->add(new Activation($sigmoid, $sigmoidDerivative));

$mse = new MSE();
$optimizer = new SGD($model->parameters(), 0.5);
$loader = new DataLoader($dataset, 4, false);

echo "=== تشخیص زوج/فرد ===\n";

// آموزش
for ($epoch = 1; $epoch <= 200000; $epoch++) {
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
    $predBin = $predVal >= 0.5 ? 1 : 0;
    $targetVal = (int) $sample['target']->get(0);
    $preds[] = $predBin;
    $targets[] = $targetVal;

    $status = $predBin == $targetVal ? "✅" : "❌";
    // echo "n=" . ($sample['input']->get(0) * 10) . " | pred=" . round($predVal, 4) . " | target=$targetVal $status\n";
    echo sprintf("n= %d  |pred= %.4f |target=%d|%s\n",
        ($sample['input']->get(0) * 10),
        round($predVal, 4),
        $targetVal,
        $status);
}

echo "\nدقت: " . Metrics::accuracy($preds, $targets) * 100 . "%\n";
echo "MSE: " . Metrics::mse($preds, $targets) . "\n";