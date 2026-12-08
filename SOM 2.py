import numpy as np
import matplotlib.pyplot as plt
from minisom import MiniSom
from sklearn.preprocessing import MinMaxScaler

# 1. Input data
data = np.array([
    [0.2, 0.8],
    [0.5, 0.4],
    [0.9, 0.1]
])

# 2. Normalization
X = MinMaxScaler().fit_transform(data)

# 3. Create SOM
som = MiniSom(2, 2, 2, learning_rate=0.5, random_seed=42)

# 4. Train SOM
som.random_weights_init(X)
som.train_random(X, 100)

# 5. Display results
print("Quantization Error:", som.quantization_error(X))

for x in X:
    print("Winning Neuron:", som.winner(x))

# 6. Visualization
plt.pcolor(som.distance_map().T, cmap="coolwarm")
plt.colorbar()
plt.title("SOM Distance Map")
plt.show()