<?php
/**
 * test_mrbilit.php — نسخه ۲
 * مدل ساده‌تر (۸ نرون)، lr کمتر (0.001)، epoch کمتر (100)
 */

require_once '../core/Tensor.php';
require_once '../core/Parameter.php';
require_once '../core/Module.php';
require_once '../core/Model.php';
require_once '../layers/Dense.php';
require_once '../layers/Activation.php';
require_once '../activations/ReLU.php';
require_once '../activations/Sigmoid.php';
require_once '../losses/Loss.php';
require_once '../losses/CrossEntropy.php';
require_once '../optimizers/Optimizer.php';
require_once '../optimizers/Adam.php';
require_once '../utils/DataLoader.php';
require_once '../utils/Metrics.php';

$file = 'mrbilit_synthetic.csv';
if (!file_exists($file)) {
    die("دیتاست پیدا نشد. اول generate_mrbilit.php رو اجرا کن.\n");
}
$handle = fopen($file, 'r');
$header = fgetcsv($handle);
$dataset = [];
while (($row = fgetcsv($handle)) !== false) {
    $features = [];
    for ($i = 0; $i < 10; $i++) {
        $features[] = (float)$row[$i];
    }
    $target = (float)$row[10];
    $dataset[] = [
        'input'  => new Tensor($features),
        'target' => new Tensor([$target]),
    ];
}
fclose($handle);

// نرمال‌سازی min-max
$mins = []; $maxs = [];
for ($j = 0; $j < 10; $j++) {
    $col = array_map(fn($s) => $s['input']->toArray()[$j], $dataset);
    $mins[$j] = min($col);
    $maxs[$j] = max($col);
}
foreach ($dataset as &$sample) {
    $features = $sample['input']->toArray();
    for ($j = 0; $j < 10; $j++) {
        $range = $maxs[$j] - $mins[$j];
        $features[$j] = $range > 0 ? ($features[$j] - $mins[$j]) / $range : 0.0;
    }
    $sample['input'] = new Tensor($features);
}
unset($sample);

// تقسیم train/test (۸۰/۲۰)
shuffle($dataset);
$split = (int)(count($dataset) * 0.8);
$train = array_slice($dataset, 0, $split);
$test = array_slice($dataset, $split);

echo "=== آموزش مدل مستر بیلط (نسخه 3) ===\n";
echo "Train: " . count($train) . " | Test: " . count($test) . "\n\n";

// مدل: 10 → 8 (ReLU) → 1 (Sigmoid)  ← از ۱۶ به ۸
$model = new Model();
$model->add(new Dense(10, 8));
$model->add(new Activation(fn($x) => max(0.0, $x), fn($x) => $x > 0 ? 1.0 : 0.0));
$model->add(new Dense(8, 1));
$model->add(new Activation(fn($x) => 1 / (1 + exp(-$x)), fn($x) => $x * (1 - $x)));

$ce = new CrossEntropy();
$opt = new Adam($model->parameters(), 0.001);  // ← از ۰.۰۱ به ۰.۰۰۱
$loader = new DataLoader($train, 32, true);

for ($epoch = 1; $epoch <= 100; $epoch++) {  // ← از ۲۰۰ به ۱۰۰
    $totalLoss = 0.0;
    foreach ($loader->batches() as $batch) {
        foreach ($batch as $sample) {
            $opt->zeroGrad();
            $pred = $model->forward($sample['input']);
            $totalLoss += $ce->forward($pred, $sample['target']);
            $gradOutput = $ce->backward();
            $model->backward($gradOutput);
            $opt->step();
        }
    }
    if ($epoch % 10 == 0) {
        echo "Epoch $epoch: train loss = " . round($totalLoss / count($train), 6) . "\n";
    }
}

// ارزیابی روی test
echo "\n--- ارزیابی روی test ---\n";
$preds = [];
$targets = [];
$totalCE = 0.0;
foreach ($test as $sample) {
    $pred = $model->forward($sample['input']);
    $predVal = $pred->get(0);
    $predBin = $predVal >= 0.5 ? 1 : 0;
    $targetVal = (int)$sample['target']->get(0);
    $preds[] = $predBin;
    $targets[] = $targetVal;
    $totalCE += $ce->forward($pred, $sample['target']);
}
echo "دقت: " . round(Metrics::accuracy($preds, $targets) * 100, 2) . "%\n";
echo "CrossEntropy: " . round($totalCE / count($test), 6) . "\n";
// ارزیابی کامل
$cm = Metrics::confusionMatrix($preds, $targets);
echo "\n--- ماتریس درهم‌ریختگی ---\n";
echo "TP: {$cm['TP']} | FP: {$cm['FP']} | FN: {$cm['FN']} | TN: {$cm['TN']}\n";
echo "Precision: " . round(Metrics::precision($preds, $targets) * 100, 2) . "%\n";
echo "Recall: " . round(Metrics::recall($preds, $targets) * 100, 2) . "%\n";
echo "F1-Score: " . round(Metrics::f1Score($preds, $targets) * 100, 2) . "%\n";