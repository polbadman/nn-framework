# nn_framework

فریم‌ورک شبکه‌های عصبی سبک و ساده برای PHP.

## ویژگی‌ها
- Tensor چندبعدی با عملیات ریاضی (dot, outer, transpose, ...)
- لایه‌ها: Dense, Activation
- فعال‌سازی: ReLU, Sigmoid, Tanh, Softmax
- توابع خطا: MSE, CrossEntropy
- بهینه‌سازها: SGD, Momentum, Adam
- ابزارها: DataLoader, Metrics (accuracy, precision, recall, F1)
- مدل: Model (ترکیب لایه‌ها)

## نصب
composer require nn-framework/nn-framework

## استفاده
```php
$model = new Model();
$model->add(new Dense(2, 8));
$model->add(new Activation('relu'));
$model->add(new Dense(8, 1));
$model->add(new Activation('sigmoid'));

$optimizer = new Adam($model->parameters(), 0.001);
$loss = new CrossEntropy();

// آموزش
// تعریف مدل
$model = new Model();
$model->add(new Dense(2, 8));
$model->add(new Activation('relu'));
$model->add(new Dense(8, 1));
$model->add(new Activation('sigmoid'));

// تعریف optimizer و loss
$optimizer = new Adam($model->parameters(), 0.001);
$loss = new CrossEntropy();

// داده‌ی نمونه
$input = new Tensor([0.5, 1.0]);
$target = new Tensor([1.0]);

// حلقه‌ی آموزش
for ($epoch = 1; $epoch <= 100; $epoch++) {
    $optimizer->zeroGrad();
    $pred = $model->forward($input);
    $loss->forward($pred, $target);
    $gradOutput = $loss->backward();
    $model->backward($gradOutput);
    $optimizer->step();
}
```
## مثال‌ها
- examples/test_gates.php — AND, OR, XOR
- examples/test_even_odd.php — تشخیص زوج/فرد
- examples/test_price.php — regression قیمت
- examples/test_multiclass.php — classification چندکلاسه
- examples/test_mrbilit.php — پیش‌بینی کنسل بلیط

## مجوز
MIT
