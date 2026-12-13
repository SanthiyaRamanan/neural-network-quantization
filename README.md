# Neural Network Quantization

Comparing FP32, FP16 and INT8 versions of a small MNIST classifier.

## How to run
    pip install -r requirements.txt
    python quantize.py

## Results (Google Colab, CPU)
| Model | Size     | Accuracy | Test time |
|-------|----------|----------|-----------|
| FP32  | 399.7 KB | 97.03 %  | 1.87 s    |
| FP16  | 200.9 KB | 97.03 %  | 1.99 s    |
| INT8  | 104.0 KB | 97.00 %  | 2.47 s    |

## Observations
- INT8 reduced the saved model size by about 74% with a 0.03 point accuracy change.
- INT8 was not faster in this run. A likely reason is that the model is very small, so conversion overhead outweighs the savings (not measured separately).

## Limitations
- Times are from a single run and include data loading.
