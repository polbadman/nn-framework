<?php

require_once '../core/Tensor.php';
require_once '../core/Parameter.php';
require_once '../core/Module.php';
require_once '../core/Model.php';
require_once '../layers/Dense.php';
require_once '../layers/Activation.php';
require_once '../losses/Loss.php';
require_once '../losses/CrossEntropy.php';
require_once '../losses/MSE.php';
require_once '../optimizers/Optimizer.php';
require_once '../optimizers/SGD.php';
require_once '../optimizers/Adam.php';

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

echo "=== آموزش مدل (۱۰۰ epoch) ===\n";

// حلقه‌ی آموزش
for ($epoch = 1; $epoch <= 100; $epoch++) {
    $optimizer->zeroGrad();
    $pred = $model->forward($input);
    $lossVal = $loss->forward($pred, $target);
    $gradOutput = $loss->backward();
    $model->backward($gradOutput);
    $optimizer->step();

    if ($epoch % 10 == 0) {
        echo "Epoch $epoch: loss = " . round($lossVal, 6) . "\n";
    }
}

// نتیجه نهایی
echo "\n--- نتیجه نهایی ---\n";
$pred = $model->forward($input);
echo "پیش‌بینی: " . round($pred->get(0), 4) . "\n";
echo "هدف: " . $target->get(0) . "\n";