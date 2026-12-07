<?php
/**
 * DataLoader.php — بارگذاری و دسته‌بندی داده‌ها (نسخه ۲)
 * اضافه شد: fromCsv() برای خواندن مستقیم از فایل CSV
 */

class DataLoader
{
    private array $dataset;
    private int $batchSize;
    private bool $shuffle;

    public function __construct(array $dataset, int $batchSize = 1, bool $shuffle = false)
    {
        if ($batchSize < 1) {
            throw new InvalidArgumentException("batchSize باید حداقل ۱ باشه");
        }
        $this->dataset = $dataset;
        $this->batchSize = $batchSize;
        $this->shuffle = $shuffle;
    }

    /**
     * ساخت DataLoader از فایل CSV
     *
     * @param string $file مسیر فایل CSV
     * @param int $batchSize اندازه‌ی هر batch
     * @param bool $shuffle آیا ترتیب تصادفی بشه؟
     * @param int $featureCount تعداد ویژگی‌ها (برای جدا کردن target)
     * @param int|null $targetIndex اندیس ستون target (اگه null، featureCount رو به عنوان target استفاده کن)
     * @return self
     */
    public static function fromCsv(
        string $file,
        int $batchSize = 1,
        bool $shuffle = false,
        int $featureCount = 10,
        ?int $targetIndex = null
    ): self {
        if (!file_exists($file)) {
            throw new InvalidArgumentException("فایل پیدا نشد: $file");
        }

        $handle = fopen($file, 'r');
        $header = fgetcsv($handle);  // هدر رو رد کن

        $dataset = [];
        while (($row = fgetcsv($handle)) !== false) {
            $features = [];
            for ($i = 0; $i < $featureCount; $i++) {
                $features[] = (float)$row[$i];
            }
            $targetIdx = $targetIndex ?? $featureCount;
            $target = (float)$row[$targetIdx];

            $dataset[] = [
                'input'  => new Tensor($features),
                'target' => new Tensor([$target]),
            ];
        }
        fclose($handle);

        return new self($dataset, $batchSize, $shuffle);
    }

    public function batches(): array
    {
        $indices = array_keys($this->dataset);
        if ($this->shuffle) {
            shuffle($indices);
        }

        $batches = [];
        $total = count($indices);
        for ($start = 0; $start < $total; $start += $this->batchSize) {
            $batch = [];
            $end = min($start + $this->batchSize, $total);
            for ($i = $start; $i < $end; $i++) {
                $batch[] = $this->dataset[$indices[$i]];
            }
            $batches[] = $batch;
        }
        return $batches;
    }

    public function count(): int
    {
        return (int)ceil(count($this->dataset) / $this->batchSize);
    }
}