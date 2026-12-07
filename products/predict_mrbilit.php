<?php
/**
 * predict_mrbilit.php — محصول نهایی پیش‌بینی کنسل بلیط
 * 
 * کاربرد: یه دیتاست جدید (با همون ۱۰ ویژگی) می‌گیره،
 * مدل رو لود می‌کنه، و برای هر نمونه پیش‌بینی می‌کنه.
 * 
 * استفاده: php predict_mrbilit.php <input.csv> <output.csv>
 */

require_once 'core/Tensor.php';
require_once 'core/Parameter.php';
require_once 'core/Module.php';
require_once 'core/Model.php';
require_once 'layers/Dense.php';
require_once 'layers/Activation.php';
require_once 'activations/ReLU.php';
require_once 'activations/Sigmoid.php';
require_once 'losses/Loss.php';
require_once 'losses/CrossEntropy.php';
require_once 'optimizers/Optimizer.php';
require_once 'optimizers/Adam.php';
require_once 'utils/DataLoader.php';
require_once 'utils/Metrics.php';

// ============================================================
// ۱. بررسی ورودی
// ============================================================
if ($argc < 3) {
    echo "استفاده: php predict_mrbilit.php <input.csv> <output.csv>\n";
    echo "مثال: php predict_mrbilit.php new_data.csv predictions.csv\n";
    exit(1);
}

$inputFile = $argv[1];
$outputFile = $argv[2];

if (!file_exists($inputFile)) {
    die("فایل ورودی پیدا نشد: $inputFile\n");
}

// ============================================================
// ۲. لود مدل آموزش‌دیده
// ============================================================
// ⚠️ در نسخه‌ی واقعی، مدل باید از فایل لود بشه (save/load)
// برای سادگی، اینجا مدل رو دوباره می‌سازیم و روی دیتاست train می‌کنیم
// (در جلسه بعد، save/load رو اضافه می‌کنیم)

echo "=== محصول پیش‌بینی کنسل بلیط ===\n";
echo "ورودی: $inputFile\n";
echo "خروجی: $outputFile\n\n";

// ============================================================
// ۳. لود دیتاست آموزش (برای train مدل)
// ============================================================
$trainFile = 'mrbilit_synthetic.csv';
if (!file_exists($trainFile)) {
    die("دیتاست آموزش پیدا نشد: $trainFile\n");
}

$handle = fopen($trainFile, 'r');
$header = fgetcsv($handle);
$trainData = [];
while (($row = fgetcsv($handle)) !== false) {
    $features = [];
    for ($i = 0; $i < 10; $i++) {
        $features[] = (float)$row[$i];
    }
    $target = (float)$row[10];
    $trainData[] = [
        'input'  => new Tensor($features),
        'target' => new Tensor([$target]),
    ];
}
fclose($handle);

// نرمال‌سازی (min-max) — باید همین نرمال‌سازی برای ورودی جدید هم اعمال بشه
$mins = []; $maxs = [];
for ($j = 0; $j < 10; $j++) {
    $col = array_map(fn($s) => $s['input']->toArray()[$j], $trainData);
    $mins[$j] = min($col);
    $maxs[$j] = max($col);
}
foreach ($trainData as &$sample) {
    $features = $sample['input']->toArray();
    for ($j = 0; $j < 10; $j++) {
        $range = $maxs[$j] - $mins[$j];
        $features[$j] = $range > 0 ? ($features[$j] - $mins[$j]) / $range : 0.0;
    }
    $sample['input'] = new Tensor($features);
}
unset($sample);

// ============================================================
// ۴. ساخت و آموزش مدل (همون مدل test_mrbilit.php)
// ============================================================
$model = new Model();
$model->add(new Dense(10, 8));
$model->add(new Activation(fn($x) => max(0.0, $x), fn($x) => $x > 0 ? 1.0 : 0.0));
$model->add(new Dense(8, 1));
$model->add(new Activation(fn($x) => 1 / (1 + exp(-$x)), fn($x) => $x * (1 - $x)));

$ce = new CrossEntropy();
$opt = new Adam($model->parameters(), 0.001);
$loader = new DataLoader($trainData, 32, true);

echo "در حال آموزش مدل...\n";
for ($epoch = 1; $epoch <= 100; $epoch++) {
    foreach ($loader->batches() as $batch) {
        foreach ($batch as $sample) {
            $opt->zeroGrad();
            $pred = $model->forward($sample['input']);
            $ce->forward($pred, $sample['target']);
            $gradOutput = $ce->backward();
            $model->backward($gradOutput);
            $opt->step();
        }
    }
    if ($epoch % 20 == 0) {
        echo "  Epoch $epoch/100\n";
    }
}
echo "آموزش کامل شد.\n\n";

// ============================================================
// ۵. لود دیتاست جدید و پیش‌بینی
// ============================================================
$handle = fopen($inputFile, 'r');
$header = fgetcsv($handle);
$predictions = [];

echo "در حال پیش‌بینی...\n";
while (($row = fgetcsv($handle)) !== false) {
    $features = [];
    for ($i = 0; $i < 10; $i++) {
        $features[] = (float)$row[$i];
    }

    // نرمال‌سازی با همون min/max آموزش
    for ($j = 0; $j < 10; $j++) {
        $range = $maxs[$j] - $mins[$j];
        $features[$j] = $range > 0 ? ($features[$j] - $mins[$j]) / $range : 0.0;
    }

    $input = new Tensor($features);
    $pred = $model->forward($input);
    $predVal = $pred->get(0);
    $predBin = $predVal >= 0.5 ? 1 : 0;

    $predictions[] = [
        'features' => $features,
        'prob' => $predVal,
        'cancel' => $predBin,
    ];
}
fclose($handle);

// ============================================================
// ۶. ذخیره خروجی
// ============================================================
$fp = fopen($outputFile, 'w');
fputcsv($fp, ['Male', 'Price', 'CouponDiscount', 'Domestic', 'VehicleType',
              'VehicleClass', 'TripReason', 'DaysUntilTrip', 'IsWeekend',
              'PrevCancellations', 'CancelProbability', 'CancelPrediction']);
foreach ($predictions as $p) {
    fputcsv($fp, array_merge($p['features'], [
        round($p['prob'], 4),
        $p['cancel']
    ]));
}
fclose($fp);

// ============================================================
// ۷. خلاصه
// ============================================================
$total = count($predictions);
$cancelCount = array_sum(array_column($predictions, 'cancel'));
echo "\n=== خلاصه پیش‌بینی ===\n";
echo "تعداد نمونه: $total\n";
echo "پیش‌بینی کنسل: $cancelCount (" . round($cancelCount / $total * 100, 1) . "%)\n";
echo "پیش‌بینی عدم کنسل: " . ($total - $cancelCount) . " (" . round(($total - $cancelCount) / $total * 100, 1) . "%)\n";
echo "\nخروجی ذخیره شد: $outputFile\n";