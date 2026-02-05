# Linear Regression in C++

A clean, from-scratch implementation of linear regression using gradient descent optimization in C++.

## Overview

This project demonstrates a complete understanding of linear regression fundamentals including:
- **Gradient Descent** optimization algorithm
- **Cost Function** (Mean Squared Error)
- **Model Evaluation** metrics (R², MSE, MAE)
- **Hyperparameter tuning** (learning rate impact)

## Features

- ✅ Pure C++ implementation (no external ML libraries)
- ✅ Gradient descent from scratch
- ✅ Multiple evaluation metrics
- ✅ Three practical examples included
- ✅ Clean, readable code

## Quick Start

### Compile
```bash
g++ -std=c++11 -Wall -Wextra -O2 linear_regression_complete.cpp -o linear_regression
```

### Run
```bash
./linear_regression
```

## Examples Included

### 1. Exam Scores Prediction
Predicts student exam scores based on study hours.

**Dataset**: 10 samples of study hours vs exam scores  
**Result**: R² = 0.985

### 2. Salary Prediction
Predicts salary based on years of experience.

**Dataset**: 12 samples of experience vs salary  
**Result**: R² = 0.989

### 3. Learning Rate Comparison
Demonstrates the impact of different learning rates on model convergence.

**Learning Rates Tested**: 0.001, 0.01, 0.1

## Code Structure

```cpp
class LinearRegression {
    // Core methods:
    fit()                    // Train model using gradient descent
    predict()                // Make predictions
    r_squared()              // Calculate R² score
    mean_squared_error()     // Calculate MSE
    mean_absolute_error()    // Calculate MAE
}
```

## Algorithm Details

### Linear Model
```
y = mx + b
```
- `m` = slope
- `b` = intercept

### Gradient Descent Update Rules
```
m = m - α × (1/n) × Σ(ŷᵢ - yᵢ) × xᵢ
b = b - α × (1/n) × Σ(ŷᵢ - yᵢ)
```
- `α` = learning rate
- `n` = number of samples
- `ŷᵢ` = predicted value
- `yᵢ` = actual value

### Cost Function (MSE)
```
J(m,b) = (1/2n) × Σ(ŷᵢ - yᵢ)²
```

## Requirements

- C++ compiler with C++11 support (g++, clang++)
- No external dependencies

## Sample Output

```
=== Example 1: Exam Scores vs Study Hours ===
Training... Done!
Model: y = 6.7573x + 34.6696
R² = 0.9850

Predictions:
2.5 hours → 51.6 score
5.5 hours → 71.8 score
8.5 hours → 92.1 score
```

## Learning Outcomes

This implementation demonstrates understanding of:
- Machine learning fundamentals
- Optimization algorithms (gradient descent)
- Model evaluation and validation
- C++ programming and OOP principles

## License

MIT License - Free to use for educational purposes

## Author

Adithyan

---

**Note**: This is an educational implementation focused on understanding core concepts. For production use, consider libraries like scikit-learn (Python) or dlib (C++).
