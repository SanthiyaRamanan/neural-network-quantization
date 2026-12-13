import copy
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig

torch.manual_seed(42)

t = transforms.ToTensor()
train_data = datasets.MNIST("data", train=True, download=True, transform=t)
test_data = datasets.MNIST("data", train=False, download=True, transform=t)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(3):
    for images, labels in train_loader:
        loss = loss_fn(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print("Epoch", epoch + 1, "loss:", loss.item())


def evaluate(m, dtype=torch.float32):
    correct = 0
    start = time.perf_counter()
    with torch.no_grad():
        for images, labels in test_loader:
            out = m(images.to(dtype))
            correct += (out.argmax(1) == labels).sum().item()
    seconds = time.perf_counter() - start
    return 100 * correct / len(test_data), seconds


def report(name, m, dtype=torch.float32):
    path = f"{name.lower()}.pth"
    torch.save(m.state_dict(), path)
    accuracy, seconds = evaluate(m, dtype)
    size = os.path.getsize(path) / 1024
    print(f"{name}: size {size:.1f} KB, accuracy {accuracy:.2f} %, time {seconds:.2f} s")


report("FP32", model)

model_fp16 = copy.deepcopy(model).half()
report("FP16", model_fp16, torch.float16)

model_int8 = copy.deepcopy(model).eval()
quantize_(model_int8, Int8DynamicActivationInt8WeightConfig())
report("INT8", model_int8)
