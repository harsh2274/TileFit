import pandas as pd
import matplotlib.pyplot as plt

# Read the results from the CSV file
results = pd.read_csv("results.csv")

# Compute the average time and speedup for each thread count
average_results = results.groupby("Threads").mean().reset_index()

# Plot the average time and speedup under different threads
fig, ax1 = plt.subplots()

ax1.set_xlabel("Threads")
ax1.set_ylabel("Time (ms)", color="tab:blue")
ax1.plot(average_results["Threads"], average_results["Time (ms)"], color="tab:blue", marker="o")
ax1.tick_params(axis="y", labelcolor="tab:blue")

ax2 = ax1.twinx()
ax2.set_ylabel("Speedup", color="tab:red")
ax2.plot(average_results["Threads"], average_results["Speedup"], color="tab:red", marker="o")
ax2.tick_params(axis="y", labelcolor="tab:red")

fig.tight_layout()
plt.show()
