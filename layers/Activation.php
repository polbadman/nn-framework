<?php
/**
 * ============================================================
 * Activation.php — لایه‌ی تابع فعال‌سازی (نسخه ۲)
 * ============================================================
 * این نسخه هم string (مثل 'relu', 'sigmoid', 'tanh') می‌پذیره
 * هم callable (مثل fn($x) => max(0, $x)).
 * ============================================================
 */

require_once __DIR__ . '/../core/Module.php';
require_once __DIR__ . '/../core/Tensor.php';

class Activation extends Module
{
    private $activation;
    private $derivative;
    private ?Tensor $lastInput = null;
    private ?Tensor $lastOutput = null;

    /**
     * @param string|callable $activation تابع فعال‌سازی
     * @param callable|null $derivative مشتق (اگه string باشه، خودکار)
     */
    public function __construct($activation, $derivative = null)
    {
        // اگه string بود، به callable تبدیل کن
        if (is_string($activation)) {
            $map = [
                'relu' => [
                    fn($x) => max(0.0, $x),
                    fn($x) => $x > 0 ? 1.0 : 0.0,
                ],
                'sigmoid' => [
                    fn($x) => 1 / (1 + exp(-$x)),
                    fn($x) => $x * (1 - $x),
                ],
                'tanh' => [
                    fn($x) => tanh($x),
                    fn($x) => 1 - $x * $x,
                ],
            ];
            $key = strtolower($activation);
            if (!isset($map[$key])) {
                throw new InvalidArgumentException(
                    "فعال‌سازی ناشناخته: '$activation'. " .
                    "استفاده کن از: relu, sigmoid, tanh"
                );
            }
            [$activation, $derivative] = $map[$key];
        }

        // اگه callable بود، مستقیم استفاده کن
        if (!is_callable($activation)) {
            throw new InvalidArgumentException("activation باید string یا callable باشه");
        }
        if ($derivative !== null && !is_callable($derivative)) {
            throw new InvalidArgumentException("derivative باید callable باشه");
        }

        $this->activation = $activation;
        $this->derivative = $derivative;
    }

    public function forward(Tensor $input): Tensor
    {
        $this->lastInput = $input;
        $output = $input->map($this->activation);
        $this->lastOutput = $output;
        return $output;
    }

    public function backward(Tensor $gradOutput): Tensor
    {
        if ($this->lastInput === null || $this->lastOutput === null) {
            throw new RuntimeException("backward() بدون forward()");
        }
        // اگه derivative نداشتیم، خطا
        if ($this->derivative === null) {
            throw new RuntimeException("مشتق تعریف نشده — نمی‌تونم backward کنم");
        }
        $derivativeValues = $this->lastOutput->map($this->derivative);
        return $gradOutput->mul($derivativeValues);
    }

    public function parameters(): array { return []; }
}