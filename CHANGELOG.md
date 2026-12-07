# Changelog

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