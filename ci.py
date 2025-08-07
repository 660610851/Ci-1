# --- ไม่มีการใช้ไลบรารีภายนอก ---

# ฟังก์ชัน Sigmoid และอนุพันธ์
def sigmoid(x):
    if x < -100: return 0.0
    if x > 100: return 1.0
    exp = 1.0
    for i in range(1, 20):
        exp += (x ** i) / factorial(i)
    return 1.0 / (1.0 + 1.0 / exp)

def sigmoid_derivative(output):
    return output * (1.0 - output)

def factorial(n):
    result = 1.0
    for i in range(2, n + 1):
        result *= i
    return result

# ฟังก์ชันสุ่มเลข (LCG)
rand_seed = 42
def rand():
    global rand_seed
    rand_seed = (1103515245 * rand_seed + 12345) % (2**31)
    return rand_seed / (2**31)

def uniform(a, b):
    return a + (b - a) * rand()

def shuffle(data):
    for i in range(len(data) - 1, 0, -1):
        j = int(rand() * (i + 1))
        data[i], data[j] = data[j], data[i]

# MLP Class
class MLP:
    def __init__(self, input_size, hidden_size, learning_rate=0.01, momentum=0.0):
        self.in_size = input_size
        self.hid_size = hidden_size
        self.out_size = 1
        self.lr = learning_rate
        self.momentum = momentum

        self.w_ih = [[uniform(-0.1, 0.1) for _ in range(self.in_size)] for _ in range(self.hid_size)]
        self.w_ho = [[uniform(-0.1, 0.1) for _ in range(self.hid_size)] for _ in range(self.out_size)]
        self.b_h = [uniform(-0.1, 0.1) for _ in range(self.hid_size)]
        self.b_o = [uniform(-0.1, 0.1) for _ in range(self.out_size)]

        self.prev_ih_delta = [[0.0]*self.in_size for _ in range(self.hid_size)]
        self.prev_ho_delta = [[0.0]*self.hid_size for _ in range(self.out_size)]

    def forward(self, inputs):
        self.inputs = inputs
        self.hid_in = [sum(self.w_ih[i][j] * inputs[j] for j in range(self.in_size)) + self.b_h[i] for i in range(self.hid_size)]
        self.hid_out = [sigmoid(x) for x in self.hid_in]
        self.out_in = [sum(self.w_ho[i][j] * self.hid_out[j] for j in range(self.hid_size)) + self.b_o[i] for i in range(self.out_size)]
        self.out_out = [sigmoid(x) for x in self.out_in]
        return self.out_out

    def backward(self, target):
        output_errors = [(target[0] - self.out_out[0]) * sigmoid_derivative(self.out_out[0])]
        hidden_errors = [output_errors[0] * self.w_ho[0][i] * sigmoid_derivative(self.hid_out[i]) for i in range(self.hid_size)]

        for i in range(self.out_size):
            for j in range(self.hid_size):
                delta = self.lr * output_errors[i] * self.hid_out[j] + self.momentum * self.prev_ho_delta[i][j]
                self.w_ho[i][j] += delta
                self.prev_ho_delta[i][j] = delta
            self.b_o[i] += self.lr * output_errors[i]

        for i in range(self.hid_size):
            for j in range(self.in_size):
                delta = self.lr * hidden_errors[i] * self.inputs[j] + self.momentum * self.prev_ih_delta[i][j]
                self.w_ih[i][j] += delta
                self.prev_ih_delta[i][j] = delta
            self.b_h[i] += self.lr * hidden_errors[i]

        return (target[0] - self.out_out[0]) ** 2

    def train(self, dataset, epochs=2000):
        for epoch in range(epochs):
            total_error = 0
            shuffle(dataset)
            for row in dataset:
                inputs = row[:-1]
                target = [row[-1]]
                self.forward(inputs)
                total_error += self.backward(target)
            if epoch % 200 == 0 or epoch == epochs - 1:
                print("Epoch", epoch, "Training MSE:", total_error / len(dataset))

    def predict(self, inputs):
        return self.forward(inputs)[0]

# Normalization
def normalize_dataset(dataset):
    trans = list(zip(*dataset))
    min_vals = [min(col) for col in trans]
    max_vals = [max(col) for col in trans]
    norm = []
    for row in dataset:
        norm_row = []
        for i, val in enumerate(row):
            if max_vals[i] == min_vals[i]:
                norm_row.append(0.0)
            else:
                norm_row.append((val - min_vals[i]) / (max_vals[i] - min_vals[i]))
        norm.append(norm_row)
    return norm

# Load data
def load_data(filename):
    data = []
    with open(filename, 'r') as f:
        for line in f:
            if line.strip():
                parts = line.strip().split()
                if len(parts) == 9:
                    data.append([float(x) for x in parts])
    return data

# Cross-validation + Turtle chart
def cross_validate(data, hidden_nodes=6, learning_rate=0.01, momentum=0.0, epochs=2000, k=10):
    fold_size = len(data) // k
    mses = []
    print("\n--- 10-Fold Cross Validation ---")
    for i in range(k):
        test = data[i * fold_size:(i + 1) * fold_size]
        train = data[:i * fold_size] + data[(i + 1) * fold_size:]
        model = MLP(len(data[0]) - 1, hidden_nodes, learning_rate, momentum)
        print(f"\nTraining fold {i+1}")
        model.train(train, epochs)
        mse = 0
        for row in test:
            pred = model.predict(row[:-1])
            mse += (pred - row[-1]) ** 2
        mse /= len(test)
        print(f"Fold {i+1} MSE: {mse:.6f}")
        mses.append(mse)

    avg = sum(mses) / k
    print("\nAverage MSE over 10 folds:", round(avg, 6))

    # วาดกราฟด้วย turtle
    draw_chart(mses, avg)

    # Train final model
    print("\n--- Final Training and Prediction ---")
    final_model = MLP(len(data[0]) - 1, hidden_nodes, learning_rate, momentum)
    final_model.train(data, epochs)

    print("\nSample predictions (normalized):")
    for i in range(10):
        inputs = data[i][:-1]
        target = data[i][-1]
        pred = final_model.predict(inputs)
        print(f"Actual: {round(target, 4)} | Predicted: {round(pred, 4)}")

# ฟังก์ชันวาดกราฟ bar chart ด้วย turtle
def draw_chart(mses, avg):
    import turtle
    screen = turtle.Screen()
    screen.title("10-Fold Cross Validation MSE")
    t = turtle.Turtle()
    t.speed(0)
    t.penup()
    t.goto(-200, -200)

    max_mse = max(mses)
    scale = 300 / max_mse if max_mse != 0 else 1
    bar_width = 30

    # วาดแท่งกราฟ
    for i, mse in enumerate(mses):
        height = mse * scale
        t.goto(-200 + i * (bar_width + 10), -200)
        t.pendown()
        t.begin_fill()
        t.fillcolor("skyblue")
        t.forward(bar_width)
        t.left(90)
        t.forward(height)
        t.left(90)
        t.forward(bar_width)
        t.left(90)
        t.forward(height)
        t.left(90)
        t.end_fill()
        t.penup()
        t.goto(-200 + i * (bar_width + 10), -220)
        t.write(f"F{i+1}", align="left", font=("Arial", 10, "normal"))

    # เส้นค่าเฉลี่ย
    avg_y = avg * scale - 200
    t.goto(-220, avg_y)
    t.pendown()
    t.pencolor("red")
    t.forward(400)
    t.penup()
    t.goto(200, avg_y + 5)
    t.write(f"Avg={avg:.4f}", align="left", font=("Arial", 10, "normal"))

    turtle.done()

# main
if __name__ == "__main__":
    dataset = load_data("data.txt")
    dataset = normalize_dataset(dataset)
    shuffle(dataset)
    cross_validate(dataset, hidden_nodes=6, learning_rate=0.01, momentum=0.0, epochs=2000, k=10)

    model = MLP(input_size=len(dataset[0]) - 1, hidden_size=6, learning_rate=0.01, momentum=0.0)
    model.train(dataset, epochs=2000)

    new_data = [0.5, 0.3, 0.1, 0.6, 0.7, 0.2, 0.8, 0.4]
    predicted = model.predict(new_data)

    print("\nnormalized :", predicted)
