import matplotlib.pyplot as plt

def plot_bias(n, biases, uncertainties):
    """
    Plots biases and their uncertainties against 'n'.
    """
    plt.figure(figsize=(8, 6))
    plt.errorbar(n, biases, yerr=uncertainties, fmt='o', linestyle='-', color='royalblue', 
                 ecolor='black', elinewidth=1.5, capsize=4, label='Bias')
    plt.axhline(0, color="red", linestyle="--", linewidth=1.5, label='Zero Bias')
    plt.xlabel(r"$\mu_N$", fontsize=14, labelpad=10)
    plt.ylabel("Bias", fontsize=14, labelpad=10)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(visible=True, linestyle='--', linewidth=0.5, alpha=0.7)
    plt.legend(fontsize=12, loc='best')
    plt.tight_layout()
    plt.show()


def plot_errors(n, errors, uncertainties):
    """
    Plots errors and their uncertainties against 'n'.
    """
    plt.figure(figsize=(8, 6))
    plt.errorbar(n, errors, yerr=uncertainties, fmt='o', linestyle='-', color='red', 
                ecolor='black', elinewidth=2.5, capsize=6, alpha=0.7, label='Expected Uncertainty')

    plt.ylabel("Expected Uncertainty", fontsize=14, labelpad=10)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(visible=True, linestyle='--', linewidth=0.5, alpha=0.7)
    plt.ylim(0, None)
    plt.legend(fontsize=12, loc='best')
    plt.tight_layout()
    plt.show()