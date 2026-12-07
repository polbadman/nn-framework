<?php
/**
 * ============================================================
 * Tensor.php — نسخه ۰.۱
 * ============================================================
 * یه آرایه‌ی چندبعدی ساده که پایه‌ی کل فریم‌ورک ماست.
 * فعلاً فقط ۱بعدی و ۲بعدی رو پشتیبانی می‌کنه.
 *
 * فلسفه: ساده، شفاف، قابل فهم.
 * هر متد یه کار مشخص انجام می‌ده. هیچ جادویی توش نیست.
 * ============================================================
 */

class Tensor
{
    /**
     * داده‌ی اصلی — آرایه‌ی تودرتو
     * برای بردار: [1, 2, 3]
     * برای ماتریس: [[1, 2], [3, 4]]
     */
    private array $data;

    /**
     * ابعاد — مثلاً [2, 3] یعنی ۲ سطر و ۳ ستون
     * برای بردار [1,2,3]: shape = [3]
     * برای ماتریس [[1,2],[3,4]]: shape = [2,2]
     */
    private array $shape;


    // ============================================================
    // سازنده
    // ============================================================
    public function __construct(array $data)
    {
        // داده رو ذخیره می‌کنیم
        $this->data = $data;

        // شکل رو خودکار تشخیص می‌دیم
        $this->shape = $this->detectShape($data);
    }


    // ============================================================
    // تشخیص خودکار shape از روی آرایه
    // ============================================================
    private function detectShape(array $data): array
    {
        // اگه آرایه خالی باشه → shape = [0]
        if (count($data) === 0) {
            return [0];
        }

        // اگه عنصر اول آرایه باشه → یعنی بردار (۱بعدی)
        // نکته: is_array() چک می‌کنه که آیا عنصر خودش آرایه هست یا نه
        if (!is_array($data[0])) {
            return [count($data)];  // مثلاً [3] برای [1,2,3]
        }

        // اگه عنصر اول آرایه باشه → یعنی ماتریس (۲بعدی)
        // تعداد سطرها = count(data)، تعداد ستون‌ها = count(data[0])
        return [count($data), count($data[0])];
    }


    // ============================================================
    // گترها — فقط برای خوندن
    // ============================================================
    public function shape(): array
    {
        return $this->shape;
    }

    public function ndim(): int
    {
        return count($this->shape);
    }

    /**
     * آیا بردار ۱بعدیه؟ (برای چک کردن قبل از عملیات)
     */
    public function isVector(): bool
    {
        return $this->ndim() === 1;
    }

    /**
     * آیا ماتریس ۲بعدیه؟
     */
    public function isMatrix(): bool
    {
        return $this->ndim() === 2;
    }


    // ============================================================
    // دسترسی به داده
    // ============================================================
    /**
     * تنظیم داده‌ی جدید (توسط Parameter برای آپدیت وزن‌ها استفاده می‌شه)
     */
    public function setData(array $newData): void
    {
        $this->data = $newData;
        $this->shape = $this->detectShape($newData); // shape رو هم آپدیت می‌کنیم
    }
    /**
     * برگردوندن داده به صورت آرایه‌ی خام
     * برای چاپ یا ذخیره استفاده می‌شه
     */
    public function toArray(): array
    {
        return $this->data;
    }

    /**
     * گرفتن یه عنصر خاص
     * $t->get(0, 1)  →  عنصر سطر ۰، ستون ۱
     * $t->get(2)     →  عنصر سوم بردار
     */
    public function get(int $i, ?int $j = null)
    {
        if ($j === null) {
            // بردار
            return $this->data[$i] ?? null;
        }
        // ماتریس
        return $this->data[$i][$j] ?? null;
    }


    // ============================================================
    // عملیات element-wise (روی هر عنصر جداگانه)
    // ============================================================

    /**
     * جمع دو Tensor با هم
     * [[1,2],[3,4]] + [[5,6],[7,8]] = [[6,8],[10,12]]
     *
     * شرط: هر دو باید هم‌شکل باشن
     */
    public function add(Tensor $other): Tensor
    {
        $this->assertSameShape($other);  // چک می‌کنیم شکل‌ها یکی باشن

        if ($this->isVector()) {
            // بردار: حلقه روی عناصر
            $result = [];
            for ($i = 0; $i < $this->shape[0]; $i++) {
                $result[] = $this->data[$i] + $other->data[$i];
            }
            return new Tensor($result);
        }

        // ماتریس: حلقه تودرتو (سطر × ستون)
        $result = [];
        for ($i = 0; $i < $this->shape[0]; $i++) {
            $row = [];
            for ($j = 0; $j < $this->shape[1]; $j++) {
                $row[] = $this->data[$i][$j] + $other->data[$i][$j];
            }
            $result[] = $row;
        }
        return new Tensor($result);
    }

    /**
     * تفریق دو Tensor
     * عیناً مثل add، فقط با منفی
     */
    public function sub(Tensor $other): Tensor
    {
        $this->assertSameShape($other);

        if ($this->isVector()) {
            $result = [];
            for ($i = 0; $i < $this->shape[0]; $i++) {
                $result[] = $this->data[$i] - $other->data[$i];
            }
            return new Tensor($result);
        }

        $result = [];
        for ($i = 0; $i < $this->shape[0]; $i++) {
            $row = [];
            for ($j = 0; $j < $this->shape[1]; $j++) {
                $row[] = $this->data[$i][$j] - $other->data[$i][$j];
            }
            $result[] = $row;
        }
        return new Tensor($result);
    }

    /**
     * ضرب element-wise (نه ماتریسی!)
     * [[1,2],[3,4]] * [[5,6],[7,8]] = [[5,12],[21,32]]
     *
     * توجه: این با dot() فرق داره!
     * dot = ضرب ماتریسی، mul = ضرب عنصر به عنصر
     */
    public function mul(Tensor $other): Tensor
    {
        $this->assertSameShape($other);

        if ($this->isVector()) {
            $result = [];
            for ($i = 0; $i < $this->shape[0]; $i++) {
                $result[] = $this->data[$i] * $other->data[$i];
            }
            return new Tensor($result);
        }

        $result = [];
        for ($i = 0; $i < $this->shape[0]; $i++) {
            $row = [];
            for ($j = 0; $j < $this->shape[1]; $j++) {
                $row[] = $this->data[$i][$j] * $other->data[$i][$j];
            }
            $result[] = $row;
        }
        return new Tensor($result);
    }

    /**
     * ضرب در یه عدد ثابت (scalar)
     * $t->scale(3)  →  همه عناصر × ۳
     */
    public function scale(float $scalar): Tensor
    {
        if ($this->isVector()) {
            $result = [];
            for ($i = 0; $i < $this->shape[0]; $i++) {
                $result[] = $this->data[$i] * $scalar;
            }
            return new Tensor($result);
        }

        $result = [];
        for ($i = 0; $i < $this->shape[0]; $i++) {
            $row = [];
            for ($j = 0; $j < $this->shape[1]; $j++) {
                $row[] = $this->data[$i][$j] * $scalar;
            }
            $result[] = $row;
        }
        return new Tensor($result);
    }


    // ============================================================
    // عملیات ماتریسی
    // ============================================================

    /**
     * ضرب ماتریسی (dot product)
     *
     * برای بردار × بردار: خروجی یه عدده (inner product)
     *   [1,2,3] · [4,5,6] = 1*4 + 2*5 + 3*6 = 32
     *
     * برای ماتریس × بردار: خروجی بردار
     *   [[1,2],[3,4]] · [5,6] = [1*5+2*6, 3*5+4*6] = [17, 39]
     *
     * برای ماتریس × ماتریس: خروجی ماتریس
     *   [A·B]_ij = sum(A[i][k] * B[k][j] for k)
     */
    public function dot(Tensor $other): Tensor
    {
        // حالت ۱: بردار × بردار → عدد (اما توی Tensor بسته‌بندی می‌کنیم)
        if ($this->isVector() && $other->isVector()) {
            if ($this->shape[0] !== $other->shape[0]) {
                throw new InvalidArgumentException(
                    "Vector dot: طول‌ها باید یکی باشن. " .
                    "این: {$this->shape[0]}، اون: {$other->shape[0]}"
                );
            }
            $sum = 0.0;
            for ($i = 0; $i < $this->shape[0]; $i++) {
                $sum += $this->data[$i] * $other->data[$i];
            }
            // یه Tensor ۱×۱ برمی‌گردونیم
            return new Tensor([$sum]);
        }

        // حالت ۲: ماتریس × بردار → بردار
        if ($this->isMatrix() && $other->isVector()) {
            if ($this->shape[1] !== $other->shape[0]) {
                throw new InvalidArgumentException(
                    "Matrix×Vector: ستون‌های ماتریس ({$this->shape[1]}) " .
                    "باید با طول بردار ({$other->shape[0]}) برابر باشه"
                );
            }
            $result = [];
            for ($i = 0; $i < $this->shape[0]; $i++) {
                $sum = 0.0;
                for ($k = 0; $k < $this->shape[1]; $k++) {
                    $sum += $this->data[$i][$k] * $other->data[$k];
                }
                $result[] = $sum;
            }
            return new Tensor($result);
        }

        // حالت ۳: بردار × ماتریس → بردار
        if ($this->isVector() && $other->isMatrix()) {
            if ($this->shape[0] !== $other->shape[0]) {
                throw new InvalidArgumentException(
                    "Vector×Matrix: طول بردار ({$this->shape[0]}) " .
                    "باید با سطرهای ماتریس ({$other->shape[0]}) برابر باشه"
                );
            }
            $result = [];
            for ($j = 0; $j < $other->shape[1]; $j++) {
                $sum = 0.0;
                for ($k = 0; $k < $this->shape[0]; $k++) {
                    $sum += $this->data[$k] * $other->data[$k][$j];
                }
                $result[] = $sum;
            }
            return new Tensor($result);
        }

        // حالت ۴: ماتریس × ماتریس → ماتریس
        if ($this->isMatrix() && $other->isMatrix()) {
            if ($this->shape[1] !== $other->shape[0]) {
                throw new InvalidArgumentException(
                    "Matrix×Matrix: ستون‌های اولی ({$this->shape[1]}) " .
                    "باید با سطرهای دومی ({$other->shape[0]}) برابر باشه"
                );
            }
            $result = [];
            for ($i = 0; $i < $this->shape[0]; $i++) {
                $row = [];
                for ($j = 0; $j < $other->shape[1]; $j++) {
                    $sum = 0.0;
                    for ($k = 0; $k < $this->shape[1]; $k++) {
                        $sum += $this->data[$i][$k] * $other->data[$k][$j];
                    }
                    $row[] = $sum;
                }
                $result[] = $row;
            }
            return new Tensor($result);
        }

        throw new InvalidArgumentException("dot: ترکیب shapeها پشتیبانی نمی‌شه");
    }
    /**
     * ============================================================
     * outer: ضرب خارجی دو بردار
     * ============================================================
     * a [n] × b [m] → ماتریس [n, m]
     * result[i][j] = a[i] * b[j]
     *
     * @param Tensor $other بردار دوم
     * @return Tensor ماتریس حاصل
     */
    public function outer(Tensor $other): Tensor
    {
        // فقط برای دو بردار ۱-بعدی
        if (count($this->shape) !== 1 || count($other->shape) !== 1) {
            throw new InvalidArgumentException(
                "outer فقط برای دو بردار ۱-بعدی کار می‌کنه. " .
                "این: " . json_encode($this->shape) . "، اون: " . json_encode($other->shape)
            );
        }

        $a = $this->data;
        $b = $other->data;

        $result = [];
        foreach ($a as $ai) {
            $row = [];
            foreach ($b as $bj) {
                $row[] = $ai * $bj;
            }
            $result[] = $row;
        }

        return new Tensor($result); // shape: [len(a), len(b)]
    }
    /**
     * ترانهاده (transpose)
     * [[1,2,3],      [[1,4],
     *  [4,5,6]]  →    [2,5],
     *                 [3,6]]
     *
     * برای بردار: همون بردار (بدون تغییر)
     * این متد در backprop خیلی مهمه!
     */
    public function transpose(): Tensor
    {
        if ($this->isVector()) {
            // بردار ترانهاده نداره (یا بهتره بگیم خودشه)
            return new Tensor($this->data);
        }

        $rows = $this->shape[0];
        $cols = $this->shape[1];

        // ماتریس جدید با ابعاد برعکس
        $result = [];
        for ($j = 0; $j < $cols; $j++) {
            $row = [];
            for ($i = 0; $i < $rows; $i++) {
                $row[] = $this->data[$i][$j];  // برعکس می‌خونیم
            }
            $result[] = $row;
        }
        return new Tensor($result);
    }


    // ============================================================
    // توابع آماری و کاربردی
    // ============================================================

    /**
     * اعمال یه تابع روی هر عنصر (map)
     * مثال: $t->map(fn($x) => 1 / (1 + exp(-$x)))  →  sigmoid
     *
     * این متد برای activation استفاده می‌شه
     */
    public function map(callable $fn): Tensor
    {
        if ($this->isVector()) {
            $result = [];
            for ($i = 0; $i < $this->shape[0]; $i++) {
                $result[] = $fn($this->data[$i]);
            }
            return new Tensor($result);
        }

        $result = [];
        for ($i = 0; $i < $this->shape[0]; $i++) {
            $row = [];
            for ($j = 0; $j < $this->shape[1]; $j++) {
                $row[] = $fn($this->data[$i][$j]);
            }
            $result[] = $row;
        }
        return new Tensor($result);
    }

    /**
     * مجموع همه‌ی عناصر
     * برای loss استفاده می‌شه
     */
    public function sum(): float
    {
        if ($this->isVector()) {
            return array_sum($this->data);
        }

        $sum = 0.0;
        for ($i = 0; $i < $this->shape[0]; $i++) {
            for ($j = 0; $j < $this->shape[1]; $j++) {
                $sum += $this->data[$i][$j];
            }
        }
        return $sum;
    }

    /**
     * میانگین
     */
    public function mean(): float
    {
        $count = $this->size();
        return $count > 0 ? $this->sum() / $count : 0.0;
    }

    /**
     * تعداد کل عناصر
     */
    public function size(): int
    {
        $total = 1;
        foreach ($this->shape as $dim) {
            $total *= $dim;
        }
        return $total;
    }


    // ============================================================
    // ابزارهای کمکی
    // ============================================================

    /**
     * چک می‌کنه دو Tensor هم‌شکل باشن
     * اگه نباشن، خطا می‌ده — برای جلوگیری از باگ‌های سکوت
     */
    private function assertSameShape(Tensor $other): void
    {
        if ($this->shape !== $other->shape) {
            throw new InvalidArgumentException(
                "شکل‌ها یکی نیستن: " .
                "[" . implode(',', $this->shape) . "] vs " .
                "[" . implode(',', $other->shape) . "]"
            );
        }
    }

    /**
     * چاپ خواناتر برای دیباگ
     */
    public function __toString(): string
    {
        $shapeStr = '[' . implode(', ', $this->shape) . ']';
        return "Tensor(shape=$shapeStr): " . json_encode($this->data);
    }

    /**
     * کپی از Tensor (برای جلوگیری از mutate ناخواسته)
     */
    public function clone(): Tensor
    {
        // json trick برای deep copy ساده
        return new Tensor(json_decode(json_encode($this->data), true));
    }
}