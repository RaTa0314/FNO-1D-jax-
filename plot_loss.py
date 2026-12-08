import os
import numpy as np
import matplotlib.pyplot as plt

run_name = "exp_discretization"
plot_file = "train_loss.npz"
save_file = "train_loss.png"


run_dir = os.path.join("runs", run_name)
load_path = os.path.join(run_dir, plot_file)
save_path = os.path.join(run_dir, save_file)

data = np.load(load_path)
loss = data["train_loss"]

plt.plot(loss)
plt.xlabel("epoch")
plt.ylabel("loss")
plt.yscale("log")
plt.title(run_name + "/" + plot_file)
plt.savefig(save_path, dpi = 150)
plt.show()