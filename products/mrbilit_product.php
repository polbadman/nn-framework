<?php
/**
 * mrbilit_product.php — محصول یکپارچه پیش‌بینی کنسل بلیط (نسخه ۳)
 * 
 * حالت‌ها:
 *   --mode=generate  → ساخت دیتاست مصنوعی
 *   --mode=train     → آموزش مدل + ذخیره وزن‌ها + نمایش معیارهای ارزیابی
 *   --mode=predict   → پیش‌بینی batch از فایل CSV
 *   --mode=single    → پیش‌بینی تک مشتری + تحلیل همه‌فهم
 */

require_once '../core/Tensor.php';
require_once '../core/Parameter.php';
require_once '../core/Module.php';
require_once '../core/Model.php';
require_once '../layers/Dense.php';
require_once '../layers/Activation.php';
require_once '../losses/Loss.php';
require_once '../losses/CrossEntropy.php';
require_once '../optimizers/Optimizer.php';
require_once '../optimizers/Adam.php';
require_once '../utils/DataLoader.php';
require_once '../utils/Metrics.php';

// ============================================================
// ۱. پارس کردن آرگومان‌ها
// ============================================================
$options = [];
for ($i = 1; $i < $argc; $i++) {
    if (preg_match('/^--(\w+)=(.*)$/', $argv[$i], $m)) {
        $options[$m[1]] = $m[2];
    }
}

$mode = $options['mode'] ?? null;
if (!$mode) {
    echo "استفاده: php mrbilit_product.php --mode=<generate|train|predict|single>\n";
    echo "  --mode=generate --samples=5000       ساخت دیتاست مصنوعی\n";
    echo "  --mode=train                          آموزش مدل + ذخیره + معیار ارزیابی\n";
    echo "  --mode=predict --input=data.csv --output=pred.csv\n";
    echo "  --mode=single --features=...          پیش‌بینی تک مشتری + تحلیل\n";
    exit(1);
}

// ============================================================
// ۲. تنظیمات ثابت محصول (تخصصی برای کنسل بلیط)
// ============================================================
const FEATURE_COUNT = 10;
const MODEL_FILE = 'mrbilit_model.json';
const NORM_FILE = 'mrbilit_normalization.json';
const TRAIN_FILE = 'mrbilit_synthetic.csv';

// اطلاعات ویژگی‌ها (برای اعتبارسنجی، نمایش، و تحلیل)
$featureInfo = [
    ['name' => 'Male', 'range' => '0=زن، 1=مرد', 'min' => 0, 'max' => 1, 'desc' => 'جنسیت'],
    ['name' => 'Price', 'range' => '50-500 (هزار تومان)', 'min' => 50, 'max' => 500, 'desc' => 'قیمت بلیط'],
    ['name' => 'CouponDiscount', 'range' => '0-100', 'min' => 0, 'max' => 100, 'desc' => 'تخفیف کوپن'],
    ['name' => 'Domestic', 'range' => '0=خارجی، 1=داخلی', 'min' => 0, 'max' => 1, 'desc' => 'داخلی/خارجی'],
    ['name' => 'VehicleType', 'range' => '0=هواپیما، 1=قطار، 2=اتوبوس', 'min' => 0, 'max' => 2, 'desc' => 'نوع وسیله'],
    ['name' => 'VehicleClass', 'range' => '0=اقتصادی، 1=بیزینس', 'min' => 0, 'max' => 1, 'desc' => 'کلاس وسیله'],
    ['name' => 'TripReason', 'range' => '0=کاری، 1=تفریحی، 2=زیارتی، 3=پزشکی', 'min' => 0, 'max' => 3, 'desc' => 'دلیل سفر'],
    ['name' => 'DaysUntilTrip', 'range' => '1-90', 'min' => 1, 'max' => 90, 'desc' => 'روز تا سفر'],
    ['name' => 'IsWeekend', 'range' => '0=خیر، 1=بله', 'min' => 0, 'max' => 1, 'desc' => 'آخر هفته'],
    ['name' => 'PrevCancellations', 'range' => '0-5', 'min' => 0, 'max' => 5, 'desc' => 'سابقه کنسل'],
];

// ساختار شبکه (تخصصی برای این مسئله)
function buildModel(): Model {
    $model = new Model();
    $model->add(new Dense(10, 8));
    $model->add(new Activation('relu'));
    $model->add(new Dense(8, 1));
    $model->add(new Activation('sigmoid'));
    return $model;
}

// ============================================================
// ۳. حالت generate: ساخت دیتاست مصنوعی
// ============================================================
if ($mode === 'generate') {
    $samples = (int)($options['samples'] ?? 5000);
    echo "=== ساخت دیتاست مصنوعی ($samples نمونه) ===\n";

    $data = [];
    for ($i = 0; $i < $samples; $i++) {
        $male = mt_rand(0, 1);
        $price = mt_rand(50, 500);
        $coupon = mt_rand(0, 100);
        $domestic = mt_rand(0, 1);
        $vehicleType = mt_rand(0, 2);
        $vehicleClass = mt_rand(0, 1);
        $tripReason = mt_rand(0, 3);
        $daysUntilTrip = mt_rand(1, 90);
        $isWeekend = mt_rand(0, 1);
        $prevCancellations = mt_rand(0, 5);

        $score = 0.0;
        $score += ($daysUntilTrip / 90) * 0.3;
        $score += ($prevCancellations / 5) * 0.25;
        $score += ($tripReason == 0 ? 0.2 : 0.0);
        $score += ($tripReason == 2 ? -0.15 : 0.0);
        $score += ($tripReason == 3 ? -0.2 : 0.0);
        $score += ($isWeekend == 0 ? 0.1 : -0.05);
        $score += ($coupon / 100) * -0.2;
        $score += ($vehicleClass == 1 ? -0.1 : 0.0);
        $score += ($domestic == 0 ? 0.1 : 0.0);
        $score += (mt_rand(-10, 10) / 100);

        $cancel = ($score > 0.45) ? 1 : 0;
        $data[] = [$male, $price, $coupon, $domestic, $vehicleType,
                   $vehicleClass, $tripReason, $daysUntilTrip, $isWeekend,
                   $prevCancellations, $cancel];
    }

    $fp = fopen(TRAIN_FILE, 'w');
    fputcsv($fp, ['Male', 'Price', 'CouponDiscount', 'Domestic', 'VehicleType',
                  'VehicleClass', 'TripReason', 'DaysUntilTrip', 'IsWeekend',
                  'PrevCancellations', 'Cancel']);
    foreach ($data as $row) fputcsv($fp, $row);
    fclose($fp);

    $cancelCount = array_sum(array_column($data, 10));
    echo "دیتاست ساخته شد: " . TRAIN_FILE . "\n";
    echo "کنسل: $cancelCount (" . round($cancelCount / $samples * 100, 1) . "%)\n";
    exit(0);
}

// ============================================================
// ۴. حالت train: آموزش + ذخیره + معیار ارزیابی
// ============================================================
if ($mode === 'train') {
    if (!file_exists(TRAIN_FILE)) {
        die("دیتاست آموزش پیدا نشد: " . TRAIN_FILE . "\n" .
            "اول با --mode=generate بساز.\n");
    }

    echo "=== آموزش مدل ===\n";
    $dataset = [];
    $handle = fopen(TRAIN_FILE, 'r');
    $header = fgetcsv($handle);
    while (($row = fgetcsv($handle)) !== false) {
        $features = [];
        for ($i = 0; $i < FEATURE_COUNT; $i++) $features[] = (float)$row[$i];
        $target = (float)$row[FEATURE_COUNT];
        $dataset[] = ['input' => new Tensor($features), 'target' => new Tensor([$target])];
    }
    fclose($handle);

    $mins = []; $maxs = [];
    for ($j = 0; $j < FEATURE_COUNT; $j++) {
        $col = array_map(fn($s) => $s['input']->toArray()[$j], $dataset);
        $mins[$j] = min($col); $maxs[$j] = max($col);
    }
    file_put_contents(NORM_FILE, json_encode(['mins' => $mins, 'maxs' => $maxs], JSON_PRETTY_PRINT));

    foreach ($dataset as &$sample) {
        $features = $sample['input']->toArray();
        for ($j = 0; $j < FEATURE_COUNT; $j++) {
            $range = $maxs[$j] - $mins[$j];
            $features[$j] = $range > 0 ? ($features[$j] - $mins[$j]) / $range : 0.0;
        }
        $sample['input'] = new Tensor($features);
    }
    unset($sample);

    shuffle($dataset);
    $split = (int)(count($dataset) * 0.8);
    $train = array_slice($dataset, 0, $split);
    $test = array_slice($dataset, $split);

    $model = buildModel();
    $loss = new CrossEntropy();
    $opt = new Adam($model->parameters(), 0.001);
    $loader = new DataLoader($train, 32, true);

    for ($epoch = 1; $epoch <= 100; $epoch++) {
        $totalLoss = 0.0;
        foreach ($loader->batches() as $batch) {
            foreach ($batch as $sample) {
                $opt->zeroGrad();
                $pred = $model->forward($sample['input']);
                $totalLoss += $loss->forward($pred, $sample['target']);
                $gradOutput = $loss->backward();
                $model->backward($gradOutput);
                $opt->step();
            }
        }
        if ($epoch % 20 == 0) {
            echo "Epoch $epoch: loss = " . round($totalLoss / count($train), 6) . "\n";
        }
    }

    // معیار ارزیابی روی test set
    $preds = [];
    $targets = [];
    foreach ($test as $sample) {
        $pred = $model->forward($sample['input']);
        $predBin = $pred->get(0) >= 0.5 ? 1 : 0;
        $preds[] = $predBin;
        $targets[] = (int)$sample['target']->get(0);
    }

    echo "\n--- معیارهای ارزیابی (روی test set) ---\n";
    echo "Accuracy: " . round(Metrics::accuracy($preds, $targets) * 100, 2) . "%\n";
    echo "Precision: " . round(Metrics::precision($preds, $targets) * 100, 2) . "%\n";
    echo "Recall: " . round(Metrics::recall($preds, $targets) * 100, 2) . "%\n";
    echo "F1-Score: " . round(Metrics::f1Score($preds, $targets) * 100, 2) . "%\n";

    $model->save(MODEL_FILE);
    echo "\nمدل ذخیره شد: " . MODEL_FILE . "\n";
    exit(0);
}

// ============================================================
// ۵. حالت predict: پیش‌بینی batch
// ============================================================
if ($mode === 'predict') {
    $inputFile = $options['input'] ?? null;
    $outputFile = $options['output'] ?? 'predictions.csv';
    if (!$inputFile) die("--input=data.csv لازمه\n");
    if (!file_exists($inputFile)) die("فایل ورودی پیدا نشد: $inputFile\n");
    if (!file_exists(MODEL_FILE)) die("فایل مدل پیدا نشد: " . MODEL_FILE . "\nاول --mode=train رو اجرا کن.\n");
    if (!file_exists(NORM_FILE)) die("فایل نرمال‌سازی پیدا نشد: " . NORM_FILE . "\n");

    $model = buildModel();
    $model->loadWeights(MODEL_FILE);

    $norm = json_decode(file_get_contents(NORM_FILE), true);
    $mins = $norm['mins']; $maxs = $norm['maxs'];

    $handle = fopen($inputFile, 'r');
    $header = fgetcsv($handle);
    $predictions = [];

    while (($row = fgetcsv($handle)) !== false) {
        $features = [];
        for ($i = 0; $i < FEATURE_COUNT; $i++) $features[] = (float)$row[$i];

        for ($j = 0; $j < FEATURE_COUNT; $j++) {
            $range = $maxs[$j] - $mins[$j];
            $features[$j] = $range > 0 ? ($features[$j] - $mins[$j]) / $range : 0.0;
        }

        $input = new Tensor($features);
        $pred = $model->forward($input);
        $predVal = $pred->get(0);
        $predBin = $predVal >= 0.5 ? 1 : 0;

        $predictions[] = array_merge($features, [round($predVal, 4), $predBin]);
    }
    fclose($handle);

    $fp = fopen($outputFile, 'w');
    fputcsv($fp, ['Male', 'Price', 'CouponDiscount', 'Domestic', 'VehicleType',
                  'VehicleClass', 'TripReason', 'DaysUntilTrip', 'IsWeekend',
                  'PrevCancellations', 'CancelProbability', 'CancelPrediction']);
    foreach ($predictions as $p) fputcsv($fp, $p);
    fclose($fp);

    $total = count($predictions);
    $cancelCount = array_sum(array_column($predictions, 11));
    echo "=== پیش‌بینی batch ===\n";
    echo "تعداد نمونه: $total\n";
    echo "کنسل: $cancelCount (" . round($cancelCount / $total * 100, 1) . "%)\n";
    echo "خروجی: $outputFile\n";
    exit(0);
}

// ============================================================
// ۶. حالت single: پیش‌بینی تک مشتری + تحلیل همه‌فهم
// ============================================================
if ($mode === 'single') {
    // اگه features ندادی، راهنما کامل نشون بده
    if (!isset($options['features'])) {
        echo "=== پیش‌بینی تک مشتری ===\n";
        echo "برای پیش‌بینی، ۱۰ ویژگی زیر را با --features= و با کاما جدا کنید:\n\n";
        foreach ($featureInfo as $i => $f) {
            echo sprintf("  %2d. %-18s (%s) — %s\n",
                $i + 1, $f['name'], $f['range'], $f['desc']);
        }
        echo "\nمثال: --features=1,234,45,1,0,0,1,45,1,2\n";
        exit(1);
    }

    if (!file_exists(MODEL_FILE)) die("فایل مدل پیدا نشد: " . MODEL_FILE . "\nاول --mode=train رو اجرا کن.\n");
    if (!file_exists(NORM_FILE)) die("فایل نرمال‌سازی پیدا نشد: " . NORM_FILE . "\n");

    $features = array_map('floatval', explode(',', $options['features']));
    if (count($features) !== FEATURE_COUNT) {
        die("تعداد ویژگی‌ها باید " . FEATURE_COUNT . " باشه (دادی: " . count($features) . ")\n");
    }

    // اعتبارسنجی محدوده (با پیام دقیق)
    $warnings = [];
    foreach ($features as $j => $val) {
        if ($val < $featureInfo[$j]['min'] || $val > $featureInfo[$j]['max']) {
            $warnings[] = "{$featureInfo[$j]['name']}=$val خارج از محدوده [" . $featureInfo[$j]['min'] . "-" . $featureInfo[$j]['max'] . "] است!";
        }
    }
    if (!empty($warnings)) {
        echo "⚠️ هشدار:\n";
        foreach ($warnings as $w) echo "  - $w\n";
        echo "\n";
    }

    $model = buildModel();
    $model->loadWeights(MODEL_FILE);

    $norm = json_decode(file_get_contents(NORM_FILE), true);
    $mins = $norm['mins']; $maxs = $norm['maxs'];

    $rawFeatures = $features; // برای تحلیل
    for ($j = 0; $j < FEATURE_COUNT; $j++) {
        $range = $maxs[$j] - $mins[$j];
        $features[$j] = $range > 0 ? ($features[$j] - $mins[$j]) / $range : 0.0;
    }

    $input = new Tensor($features);
    $pred = $model->forward($input);
    $predVal = $pred->get(0);
    $predBin = $predVal >= 0.5 ? 1 : 0;

    echo "=== پیش‌بینی تک مشتری ===\n";
    echo "احتمال کنسل: " . round($predVal * 100, 2) . "%\n";
    echo "پیش‌بینی: " . ($predBin ? "کنسل می‌کند" : "کنسل نمی‌کند") . "\n";
    echo "JSON: " . json_encode(['probability' => round($predVal, 4), 'cancel' => $predBin]) . "\n";

    // ============================================================
    // تحلیل همه‌فهم (مثل تحلیل من)
    // ============================================================
    echo "\n=== تحلیل ===\n";
    echo "چرا single احتمال " . round($predVal * 100, 2) . "% داد؟\n\n";

    echo "ویژگی‌های ورودی:\n";
    foreach ($rawFeatures as $j => $val) {
        $label = $featureInfo[$j]['name'];
        $desc = '';
        if ($j == 0) $desc = $val == 1 ? 'مرد' : 'زن';
        elseif ($j == 1) $desc = $val < 150 ? 'کم' : ($val < 350 ? 'متوسط' : 'زیاد');
        elseif ($j == 2) $desc = $val < 30 ? 'کم' : ($val < 60 ? 'متوسط' : 'زیاد');
        elseif ($j == 3) $desc = $val == 1 ? 'داخلی' : 'خارجی';
        elseif ($j == 4) $desc = $val == 0 ? 'هواپیما' : ($val == 1 ? 'قطار' : 'اتوبوس');
        elseif ($j == 5) $desc = $val == 1 ? 'بیزینس' : 'اقتصادی';
        elseif ($j == 6) $desc = $val == 0 ? 'کاری' : ($val == 1 ? 'تفریحی' : ($val == 2 ? 'زیارتی' : 'پزشکی'));
        elseif ($j == 7) $desc = $val < 30 ? 'نزدیک' : ($val < 60 ? 'متوسط' : 'دور');
        elseif ($j == 8) $desc = $val == 1 ? 'آخر هفته' : 'غیرتعطیل';
        elseif ($j == 9) $desc = $val > 5 ? '⚠️ خیلی زیاد — از ۵ بیشتر!' : ($val > 2 ? 'زیاد' : 'کم');

        echo "  - $label=$val ($desc)\n";
    }

    echo "\n=== مشکل ===\n";
    $hasProblem = false;

    // بررسی outlier
    foreach ($rawFeatures as $j => $val) {
        if ($val < $featureInfo[$j]['min'] || $val > $featureInfo[$j]['max']) {
            echo "⚠️ {$featureInfo[$j]['name']}=$val خارج از محدوده‌ی آموزش ({$featureInfo[$j]['min']}-{$featureInfo[$j]['max']}) هست! ";
            echo "نرمال‌سازی این رو بزرگ‌تر از ۱ می‌کنه → مدل گیج می‌شه → احتمال " . round($predVal * 100, 2) . "٪ (چون outlier).\n";
            $hasProblem = true;
        }
    }

    // دلایل منطقی
    if (!$hasProblem) {
        if ($predVal >= 0.8) {
            echo "🔴 احتمال کنسل بالا. دلایل:\n";
            if ($rawFeatures[9] > 3) echo "  - سابقه‌ی کنسل زیاد ({$rawFeatures[9]} بار)\n";
            if ($rawFeatures[7] > 45) echo "  - زمان زیاد تا سفر ({$rawFeatures[7]} روز)\n";
            if ($rawFeatures[6] == 0) echo "  - سفر کاری (قابل تغییر)\n";
            if ($rawFeatures[2] < 30) echo "  - تخفیف کم (تعهد پایین)\n";
        } elseif ($predVal >= 0.5) {
            echo "🟡 احتمال کنسل متوسط. دلایل:\n";
            if ($rawFeatures[9] > 3) echo "  - سابقه‌ی کنسل زیاد\n";
            if ($rawFeatures[7] > 45) echo "  - زمان زیاد تا سفر\n";
        } else {
            echo "🟢 احتمال کنسل پایین. دلایل:\n";
            if ($rawFeatures[2] > 60) echo "  - تخفیف زیاد (تعهد بالا)\n";
            if ($rawFeatures[6] == 2 || $rawFeatures[6] == 3) echo "  - سفر زیارتی/پزشکی (ضروری)\n";
            if ($rawFeatures[7] < 30) echo "  - سفر نزدیک (برنامه‌ریزی‌شده)\n";
        }
    }

    exit(0);
}

die("حالت ناشناخته: $mode\n");