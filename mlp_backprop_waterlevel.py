# mlp_backprop_waterlevel.py (No external libraries used)
import csv
import random
import math
import copy

# Hyperparameters (can be changed dynamically)
EPOCHS = 500
HIDDEN_SIZES = [4, 8, 12]
LEARNING_RATES = [0.1, 0.05, 0.01]
MOMENTUMS = [0.0, 0.5, 0.9]

INPUT_SIZE = 8
OUTPUT_SIZE = 1

# Load CSV data
def load_data(filename):
    dataset = []
    with open(filename) as f:
        reader = csv.reader(f)
        next(reader)  # skip header if exists
        for row in reader:
            if len(row) < 9:
                continue
            inputs = list(map(float, row[:8]))
            output = [float(row[8])]
            dataset.append((inputs, output))
    return dataset

# Normalize data 0-1
def normalize(dataset):
    mins = [min([d[0][i] for d in dataset]) for i in range(INPUT_SIZE)]
    maxs = [max([d[0][i] for d in dataset]) for i in range(INPUT_SIZE)]
    for i in range(len(dataset)):
        inputs = [(dataset[i][0][j] - mins[j]) / (maxs[j] - mins[j] + 1e-6) for j in range(INPUT_SIZE)]
        dataset[i] = (inputs, dataset[i][1])
    return dataset

# Initialize weights with small random values
def init_weights(rows, cols):
    return [[random.uniform(-1, 1) for _ in range(cols)] for _ in range(rows)]

# Activation function
sigmoid = lambda x: 1.0 / (1.0 + math.exp(-x))
dsigmoid = lambda y: y * (1.0 - y)

# Forward pass
def forward(inputs, w_ih, w_ho):
    hidden = [sigmoid(sum(inputs[i] * w_ih[i][j] for i in range(INPUT_SIZE))) for j in range(len(w_ih[0]))]
    output = [sum(hidden[j] * w_ho[j][k] for j in range(len(w_ho))) for k in range(OUTPUT_SIZE)]
    return hidden, output

# Backward pass + update weights
def backward(inputs, targets, hidden, outputs, w_ih, w_ho, delta_wih, delta_who, lr, momentum):
    # Output error
    output_errors = [targets[k] - outputs[k] for k in range(OUTPUT_SIZE)]

    # Hidden error
    hidden_errors = [
        dsigmoid(hidden[j]) * sum(output_errors[k] * w_ho[j][k] for k in range(OUTPUT_SIZE))
        for j in range(len(hidden))
    ]

    # Update w_ho
    for j in range(len(w_ho)):
        for k in range(OUTPUT_SIZE):
            delta = lr * output_errors[k] * hidden[j] + momentum * delta_who[j][k]
            w_ho[j][k] += delta
            delta_who[j][k] = delta

    # Update w_ih
    for i in range(INPUT_SIZE):
        for j in range(len(w_ih[0])):
            delta = lr * hidden_errors[j] * inputs[i] + momentum * delta_wih[i][j]
            w_ih[i][j] += delta
            delta_wih[i][j] = delta

# Train for one epoch
def train_epoch(data, w_ih, w_ho, delta_wih, delta_who, lr, momentum):
    mse = 0.0
    for inputs, targets in data:
        hidden, outputs = forward(inputs, w_ih, w_ho)
        backward(inputs, targets, hidden, outputs, w_ih, w_ho, delta_wih, delta_who, lr, momentum)
        mse += sum((targets[k] - outputs[k]) ** 2 for k in range(OUTPUT_SIZE))
    return mse / len(data)

# K-fold cross-validation
def cross_validate(dataset, k=10, hidden_size=8, lr=0.1, momentum=0.5):
    fold_size = len(dataset) // k
    random.shuffle(dataset)
    mse_total = 0.0

    for fold in range(k):
        test_data = dataset[fold*fold_size : (fold+1)*fold_size]
        train_data = dataset[:fold*fold_size] + dataset[(fold+1)*fold_size:]

        w_ih = init_weights(INPUT_SIZE, hidden_size)
        w_ho = init_weights(hidden_size, OUTPUT_SIZE)
        delta_wih = [[0.0]*hidden_size for _ in range(INPUT_SIZE)]
        delta_who = [[0.0]*OUTPUT_SIZE for _ in range(hidden_size)]

        for _ in range(EPOCHS):
            train_epoch(train_data, w_ih, w_ho, delta_wih, delta_who, lr, momentum)

        mse = 0.0
        for inputs, targets in test_data:
            _, outputs = forward(inputs, w_ih, w_ho)
            mse += sum((targets[k] - outputs[k]) ** 2 for k in range(OUTPUT_SIZE))

        mse_total += mse / len(test_data)

    return mse_total / k

# Run experiments
def run_all():
    dataset = load_data("data.csv")
    dataset = normalize(dataset)

    for h in HIDDEN_SIZES:
        for lr in LEARNING_RATES:
            for m in MOMENTUMS:
                avg_mse = cross_validate(copy.deepcopy(dataset), hidden_size=h, lr=lr, momentum=m)
                print(f"Hidden={h}, LR={lr}, Momentum={m}, Avg MSE={avg_mse:.6f}")

if __name__ == "__main__":
    random.seed(42)
    run_all()
