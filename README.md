# Quick Start Guide - LeNet-5 MNIST Assignment

## ⚠️ Important: Python Version

You need Python 3.10 or 3.11.

---

### Step 1: Install Python 3.10
```bash
brew install python@3.10
```

### Step 2: Create virtual environment with Python 3.10
```bash

python3.10 -m venv venv_py310
source venv_py310/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the code
```bash
python lenet5_mnist.py
```


## What the Code Does

1. **Downloads MNIST dataset** automatically (60,000 training + 10,000 test images)
2. **Pads images** from 28×28 to 32×32 pixels
3. **Builds LeNet-5** architecture with:
   - 3 Convolutional layers
   - 2 Average Pooling layers
   - 2 Dense (Fully Connected) layers
4. **Trains for 10 epochs** (~2-5 minutes on CPU)
5. **Reports test accuracy** (expected: ~98-99%)
