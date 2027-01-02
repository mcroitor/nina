# Digit recognition (0–9)

The byte perceptron maps 35 pixels (5 × 7) to ten Softmax scores summing to 255.
Each output has its own trainable bias. The highest score selects the digit.
Training starts from scratch and reports results for clean templates and noisy
variants. These synthetic examples do not measure accuracy on handwriting.

## 🚀 Quick Start

### 1. Train the Model
```bash
php examples/digit_recognition/train_digits.php
```
The trainer writes `examples/digit_recognition/digit_model.nina` after checking the clean templates.

### 2. Run the Full 0–9 Showcase
```bash
php examples/digit_recognition/recognize_digit.php
```

### 3. Classify a Pattern File or Noisy Digit
```bash
# Recognize from a 5x7 text pattern file
php examples/digit_recognition/recognize_digit.php examples/digit_recognition/patterns/digit_8.txt

# Recognize a specific digit with synthetic pixel noise (0.0 - 0.5)
php examples/digit_recognition/recognize_digit.php --digit 7 --noise 0.2
```

---

## 📁 Directory Structure

* `common.php` — `5×7` digit bitmaps (canonical & LCD variants), network builder, dataset generator, and evaluation helpers.
* `train_digits.php` — Training script with `Adam` and `StepDecaySchedule`.
* `recognize_digit.php` — CLI inference tool and visual showcase.
* `digit_model.nina` — NINA 2.1 model.
* `patterns/digit_0.txt` .. `digit_9.txt` — Editable `5×7` text bitmaps for testing.
