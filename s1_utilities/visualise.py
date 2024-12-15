import matplotlib.pyplot as plt

def plot_bias(x, biases):
    """Plots biases against an independent variable 'x'."""
    plt.figure(figsize=(8, 6))
    plt.plot(x, biases, marker='o', linestyle='-', color='blue', label='Bias')
    plt.axhline(0, color="red", linestyle="--", linewidth=1.5, label='Zero Bias')
    plt.xlabel(r"$\mu_N$", fontsize=14, labelpad=10)
    plt.ylabel("Bias", fontsize=14, labelpad=10)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(visible=True, linestyle='--', linewidth=0.5, alpha=0.7)
    plt.legend(fontsize=12, loc='best')
    plt.tight_layout()

def plot_errors(x, errors):
    """Plots errors against an independent varialbe 'x'."""
    plt.figure(figsize=(8, 6))
    plt.plot(x, errors, marker='o', linestyle='-', color='red')
    plt.xlabel(r"$\mu_N$", fontsize=14, labelpad=10)
    plt.ylabel("Expected Uncertainty", fontsize=14, labelpad=10)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(visible=True, linestyle='--', linewidth=0.5, alpha=0.7)
    plt.ylim(0, None)
    plt.tight_layout()