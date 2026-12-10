<?php
/**
 * generate_mrbilit.php — نسخه ۲
 * ۵۰۰۰ نمونه، نویز کمتر (۱۰ به جای ۳۰)
 */

$samples = 5000;  // ← از ۲۰۰۰ به ۵۰۰۰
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
    $score += (mt_rand(-10, 10) / 100);  // ← نویز از ۳۰ به ۱۰

    $cancel = ($score > 0.45) ? 1 : 0;

    $data[] = [
        $male, $price, $coupon, $domestic, $vehicleType,
        $vehicleClass, $tripReason, $daysUntilTrip, $isWeekend,
        $prevCancellations, $cancel
    ];
}

$fp = fopen('mrbilit_synthetic.csv', 'w');
fputcsv($fp, ['Male', 'Price', 'CouponDiscount', 'Domestic', 'VehicleType',
              'VehicleClass', 'TripReason', 'DaysUntilTrip', 'IsWeekend',
              'PrevCancellations', 'Cancel']);
foreach ($data as $row) {
    fputcsv($fp, $row);
}
fclose($fp);

$cancelCount = array_sum(array_column($data, 10));
echo "دیتاست تولید شد: mrbilit_synthetic.csv\n";
echo "تعداد نمونه: $samples\n";
echo "کنسل شده: $cancelCount (" . round($cancelCount / $samples * 100, 1) . "%)\n";
echo "کنسل نشده: " . ($samples - $cancelCount) . " (" . round(($samples - $cancelCount) / $samples * 100, 1) . "%)\n";