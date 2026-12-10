# Changelog

## [1.1.0] - 2026-12-09

### Added
- `DataLoader::fromJson()` — خواندن مستقیم از فایل JSON
- `DataLoader::fromCsvStream()` — خواندن تدریجی از فایل CSV (Generator، مناسب دیتاست بزرگ)
- `Model::save()` — ذخیره‌ی وزن‌ها به فایل JSON
- `Model::loadWeights()` — بازیابی وزن‌ها از فایل JSON
- `mrbilit_product.php` — محصول یکپارچه با ۴ حالت:
  - `--mode=generate` — ساخت دیتاست مصنوعی (نویز + مهندسی ویژگی)
  - `--mode=train` — آموزش مدل + ذخیره وزن‌ها + ذخیره min/max
  - `--mode=predict` — پیش‌بینی batch از فایل CSV
  - `--mode=single` — پیش‌بینی تک مشتری (خروجی JSON)
- `test_stream.php` — تست `fromJson` و `fromCsvStream`
- `test_save_load.php` — تست ذخیره و بازیابی مدل

### Changed
- `DataLoader` — بازنویسی با `fromCsv()` به عنوان متد static
- `predict_mrbilit.php` — بازنویسی برای استفاده از مدل ذخیره‌شده (به جای آموزش مجدد)
- `README.md` — به‌روزرسانی با مثال‌های جدید

### Fixed
- رفع مشکل `Activation` با `string` (حالا `relu`, `sigmoid`, `tanh` را می‌پذیرد)
- رفع مشکل overfitting در مدل مستر بیلط (۵ راه‌حل: نمونه بیشتر، نویز کمتر، نرون کمتر، lr کمتر، epoch کمتر)

## [1.0.0] - 2026-12-07

### Added
- Tensor با عملیات dot, outer, transpose, map, add, sub, mul, scale, mean, sum
- لایه Dense
- لایه Activation
- فعال‌سازی‌های ReLU, Sigmoid, Tanh, Softmax
- توابع خطای MSE, CrossEntropy
- بهینه‌سازهای SGD, Momentum, Adam
- DataLoader (batch, shuffle)
- Metrics (accuracy, mse, precision, recall, f1Score, confusionMatrix)
- Model (ترکیب لایه‌ها)
- مثال‌های test_gates, test_even_odd, test_price, test_multiclass
- محصول predict_mrbilit (پیش‌بینی کنسل بلیط)

### Changed
- اصلاح Dense::backward (outer به جای dot)
- اصلاح Activation::backward (lastOutput به جای lastInput)
- بهبود Metrics با precision, recall, f1Score, confusionMatrix
