#fuzzy controller in python
import numpy as np 
import skfuzzy as fuzz  # type: ignore[import-not-found]
from skfuzzy import control as ctrl  # type: ignore[import-not-found]
import matplotlib.pyplot as plt 
# 1. Variables & Ranges (max + 1) 
temp = ctrl.Antecedent(np.arange(0, 41, 1), "temp") 
hum = ctrl.Antecedent(np.arange(0, 101, 1), "hum") 
fan = ctrl.Consequent(np.arange(0, 101, 1), "fan") 
# 2. Membership Functions 
temp["cold"] = fuzz.trimf(temp.universe, [0, 0, 20]) 
temp["warm"] = fuzz.trimf(temp.universe, [10, 25, 35]) 
temp["hot"]  = fuzz.trimf(temp.universe, [25, 40, 40]) 
hum["dry"]    = fuzz.trimf(hum.universe, [0, 0, 50]) 
hum["normal"] = fuzz.trimf(hum.universe, [20, 50, 80]) 
hum["wet"]    = fuzz.trimf(hum.universe, [50, 100, 100]) 
fan["slow"]   = fuzz.trimf(fan.universe, [0, 0, 50]) 
fan["medium"] = fuzz.trimf(fan.universe, [20, 50, 80]) 
fan["fast"]   = fuzz.trimf(fan.universe, [50, 100, 100]) 
# 3. Rules (& = AND, | = OR, ~ = NOT) 
r1 = ctrl.Rule(temp["hot"] & hum["wet"], fan["fast"]) 
r2 = ctrl.Rule(temp["warm"] | hum["normal"], fan["medium"]) 
r3 = ctrl.Rule(temp["cold"] & hum["dry"], fan["slow"])

# 4. Control System & Simulation 
system = ctrl.ControlSystem([r1, r2, r3]) 
sim = ctrl.ControlSystemSimulation(system) 
# 5. Crisp Inputs & Output 
sim.input["temp"] = 32 
sim.input["hum"] = 70 
sim.compute() 
print("Output:", round(sim.output["fan"], 4)) 
# 6. Graph 
plt.figure(figsize=(4,7)) 
fan.view(sim=sim) 
plt.show() 