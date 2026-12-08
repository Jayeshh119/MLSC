#newton's method in python
import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return x**2 - 8*x + 20

def df(x):
    return 2*x - 8

def d2f(x):
    return 2

x = 10.0
tol = 1e-6
pts = [x]

for i in range(1, 101):
    if d2f(x) == 0:
        print("Second derivative is zero; cannot divide.")
        break

    x_new = x - df(x) / d2f(x)
    pts.append(x_new)

    if abs(x_new - x) < tol:
        x = x_new
        break

    x = x_new

# Display output
print("Optimal x:", x)
print("Minimum value:", f(x))
print("Iterations:", i)

# Plot graph
vals = np.linspace(-2, 12, 100)

plt.plot(vals, f(vals))
plt.scatter(pts, f(np.array(pts)), color="red")

plt.xlabel("x")
plt.ylabel("f(x)")
plt.title("Newton's Method")
plt.show()