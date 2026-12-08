#SOM1 
import pandas as pd
import matplotlib.pyplot as plt
from minisom import MiniSom
from sklearn.preprocessing import MinMaxScaler

# Option B: Create your own dataset
df = pd.DataFrame({
     'Height': [150, 160, 170, 180, 190],
     'Weight': [45, 50, 65, 75, 90]
})

# STEP 2: SELECT NUMERICAL DATA
X = df.select_dtypes(include="number").fillna(0)

# STEP 3: NORMALIZATION
X = MinMaxScaler().fit_transform(X) 

# STEP 4: CREATE SOM
som = MiniSom(5, 5, X.shape[1], sigma=1.0, learning_rate=0.5)

# STEP 5: TRAIN SOM
som.random_weights_init(X)
som.train_random(X, 100)

# STEP 6: DISPLAY RESULTS
print("Quantization Error:", som.quantization_error(X))

print("Winning Neurons:")
for sample in X:
    print(som.winner(sample))

# STEP 7: VISUALIZE SOM
plt.pcolor(som.distance_map().T, cmap="coolwarm")
plt.colorbar()
plt.title("SOM Distance Map")
plt.savefig("som.png")
plt.show()