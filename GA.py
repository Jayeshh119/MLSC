#GA
import random

grades = [45, 67, 89, 76, 92, 55, 81, 95, 62, 73]

random.seed(42)
population = random.sample(grades, 6)

print("Initial Population:", population)

for gen in range(1, 6):

    # Selection
    parents = sorted(population, reverse=True)[:2]

    # Crossover
    child1 = (parents[0] + parents[1]) // 2
    child2 = parents[0]

    # Mutation
    if random.random() < 0.3:
        child1 = random.choice(grades)

    if random.random() < 0.3:
        child2 = random.choice(grades)

    # Next Generation
    population = parents + [child1, child2] + random.choices(grades, k=2)

    print("Gen:", gen, "Parents:", parents, "Population:", population)

# Best Result
print("Best Score Found:", max(population))