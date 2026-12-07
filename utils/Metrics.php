<?php
/**
 * Metrics.php — معیارهای ارزیابی (نسخه ۲)
 * اضافه شد: precision, recall, f1Score, confusionMatrix
 */

class Metrics
{
    public static function accuracy(array $predictions, array $targets): float
    {
        if (count($predictions) !== count($targets)) {
            throw new InvalidArgumentException("تعداد پیش‌بینی‌ها و هدف‌ها باید یکی باشه");
        }
        $n = count($targets);
        if ($n === 0) return 0.0;
        $correct = 0;
        for ($i = 0; $i < $n; $i++) {
            if ($predictions[$i] == $targets[$i]) $correct++;
        }
        return $correct / $n;
    }

    public static function mse(array $predictions, array $targets): float
    {
        if (count($predictions) !== count($targets)) {
            throw new InvalidArgumentException("تعداد پیش‌بینی‌ها و هدف‌ها باید یکی باشه");
        }
        $n = count($targets);
        if ($n === 0) return 0.0;
        $sum = 0.0;
        for ($i = 0; $i < $n; $i++) {
            $diff = $predictions[$i] - $targets[$i];
            $sum += $diff * $diff;
        }
        return $sum / $n;
    }

    // ============================================================
    // precision: از بین پیش‌بینی‌های مثبت، چند تا واقعاً مثبتن؟
    // precision = TP / (TP + FP)
    // ============================================================
    public static function precision(array $predictions, array $targets): float
    {
        if (count($predictions) !== count($targets)) {
            throw new InvalidArgumentException("تعداد پیش‌بینی‌ها و هدف‌ها باید یکی باشه");
        }
        $tp = 0; $fp = 0;
        for ($i = 0; $i < count($predictions); $i++) {
            if ($predictions[$i] == 1 && $targets[$i] == 1) $tp++;
            if ($predictions[$i] == 1 && $targets[$i] == 0) $fp++;
        }
        $denom = $tp + $fp;
        return $denom > 0 ? $tp / $denom : 0.0;
    }

    // ============================================================
    // recall: از بین واقعی‌های مثبت، چند تا درست پیش‌بینی شدن؟
    // recall = TP / (TP + FN)
    // ============================================================
    public static function recall(array $predictions, array $targets): float
    {
        if (count($predictions) !== count($targets)) {
            throw new InvalidArgumentException("تعداد پیش‌بینی‌ها و هدف‌ها باید یکی باشه");
        }
        $tp = 0; $fn = 0;
        for ($i = 0; $i < count($predictions); $i++) {
            if ($predictions[$i] == 1 && $targets[$i] == 1) $tp++;
            if ($predictions[$i] == 0 && $targets[$i] == 1) $fn++;
        }
        $denom = $tp + $fn;
        return $denom > 0 ? $tp / $denom : 0.0;
    }

    // ============================================================
    // f1Score: تعادل بین Precision و Recall
    // F1 = 2 * (P * R) / (P + R)
    // ============================================================
    public static function f1Score(array $predictions, array $targets): float
    {
        $p = self::precision($predictions, $targets);
        $r = self::recall($predictions, $targets);
        $denom = $p + $r;
        return $denom > 0 ? 2 * ($p * $r) / $denom : 0.0;
    }

    // ============================================================
    // confusionMatrix: جدول TP/FP/FN/TN
    // ============================================================
    public static function confusionMatrix(array $predictions, array $targets): array
    {
        if (count($predictions) !== count($targets)) {
            throw new InvalidArgumentException("تعداد پیش‌بینی‌ها و هدف‌ها باید یکی باشه");
        }
        $tp = 0; $fp = 0; $fn = 0; $tn = 0;
        for ($i = 0; $i < count($predictions); $i++) {
            if ($predictions[$i] == 1 && $targets[$i] == 1) $tp++;
            if ($predictions[$i] == 1 && $targets[$i] == 0) $fp++;
            if ($predictions[$i] == 0 && $targets[$i] == 1) $fn++;
            if ($predictions[$i] == 0 && $targets[$i] == 0) $tn++;
        }
        return ['TP' => $tp, 'FP' => $fp, 'FN' => $fn, 'TN' => $tn];
    }
}