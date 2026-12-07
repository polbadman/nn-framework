<?php
/**
 * test_multiclass.php — classification چندکلاسه (تشخیص رقم ۰-۹)
 * ورودی: n/10 (نرمال‌شده) — خروجی: one-hot ۱۰ کلاسه
 * مدل: Dense(1, 16) → ReLU → Dense(16, 10) → Softmax
 * Loss: CrossEntropy
 */

require_once '../core/Tensor.php';
require_once '../core/Parameter.php';
require_once '../core/Module.php';
require_once '../core/Model.php';
require_once '../layers/Dense.php';
require_once '../layers/Activation.php';
require_once '../activations/Softmax.php';
require_once '../losses/Loss.php';
require_once '../losses/CrossEntropy.php';
require_once '../optimizers/Optimizer.php';
require_once '../optimizers/SGD.php';
require_once '../utils/DataLoader.php';
require_once '../utils/Metrics.php';

// dataset: ۱۰ نمونه (ارقام ۰-۹)، ورودی نرمال‌شده، خروجی one-hot
$dataset = [];
for ($n = 0; $n <= 9; $n++) {
    $oneHot = array_fill(0, 10, 0.0);
    $oneHot[$n] = 1.0;
    $dataset[] = [
        'input'  => new Tensor([$n / 10.0]),
        'target' => new Tensor($oneHot),
    ];
}

// مدل: 1 → 16 (ReLU) → 10 (بدون activation — logits)
$model = new Model();
$model->add(new Dense(1, 16));
$model->add(new Activation(fn($x) => max(0.0, $x), fn($x) => $x > 0 ? 1.0 : 0.0));
$model->add(new Dense(16, 10));

$softmax = new Softmax();
$ce = new CrossEntropy();
$optimizer = new SGD($model->parameters(), 0.1);
$loader = new DataLoader($dataset, 4, false);

echo "=== Classification چندکلاسه (ارقام ۰-۹) ===\n";

for ($epoch = 1; $epoch <= 5000; $epoch++) {
    $totalLoss = 0.0;
    foreach ($loader->batches() as $batch) {
        foreach ($batch as $sample) {
            $optimizer->zeroGrad();
            $logits = $model->forward($sample['input']);
            $probs = $softmax->forward($logits);
            $totalLoss += $ce->forward($probs, $sample['target']);
            $gradOutput = $ce->backward();  // pred - target
            $model->backward($gradOutput);  // backprop از logits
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
    $logits = $model->forward($sample['input']);
    $probs = $softmax->forward($logits)->toArray();
    $predClass = array_search(max($probs), $probs);
    $targetClass = array_search(1.0, $sample['target']->toArray());
    $preds[] = $predClass;
    $targets[] = $targetClass;

    $status = $predClass == $targetClass ? "✅" : "❌";
    echo sprintf("n=%d | pred=%d | target=%d | %s\n",
        (int)($sample['input']->get(0) * 10), $predClass, $targetClass, $status);
}

echo "\nدقت: " . Metrics::accuracy($preds, $targets) * 100 . "%\n";
// بعد از ارزیابی دقت
$totalCE = 0.0;
foreach ($dataset as $sample) {
    $logits = $model->forward($sample['input']);
    $probs = $softmax->forward($logits);
    $totalCE += $ce->forward($probs, $sample['target']);
}
$avgCE = $totalCE / count($dataset);
echo "CrossEntropy: " . round($avgCE, 6) . "\n";