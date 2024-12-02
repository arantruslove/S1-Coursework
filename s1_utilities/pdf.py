import numpy as np
from scipy.stats import crystalball, expon, uniform, norm


class SB_PDF:
    """Class for the signal + background PDF."""

    def __init__(
        self, f, mu, sigma, beta, m, lam, mu_b, sigma_b, x_min, x_max, y_min, y_max
    ):
        """Initialize the parameters for the signal + background PDF."""
        self.f = f
        self.mu = mu
        self.sigma = sigma
        self.beta = beta
        self.m = m
        self.lam = lam
        self.mu_b = mu_b
        self.sigma_b = sigma_b
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max

    # PDF Evaluations
    def g_s(self, x):
        """PDF of the X component of the signal."""
        cdf_min = crystalball.cdf(
            self.x_min, self.beta, self.m, loc=self.mu, scale=self.sigma
        )
        cdf_max = crystalball.cdf(
            self.x_max, self.beta, self.m, loc=self.mu, scale=self.sigma
        )
        trunc_scale = 1 / (cdf_max - cdf_min)
        return (
            crystalball.pdf(x, self.beta, self.m, loc=self.mu, scale=self.sigma)
            * trunc_scale
        )

    def h_s(self, y):
        """PDF of the Y component of the signal."""
        cdf_min = expon.cdf(self.y_min, scale=1 / self.lam)
        cdf_max = expon.cdf(self.y_max, scale=1 / self.lam)
        trunc_scale = 1 / (cdf_max - cdf_min)
        return expon.pdf(y, scale=1 / self.lam) * trunc_scale

    def g_b(self, x):
        """PDF of the X component of the background."""
        return uniform.pdf(x, loc=self.x_min, scale=self.x_max - self.x_min)

    def h_b(self, y):
        """PDF of the Y component of the background."""
        cdf_min = norm.cdf(self.y_min, loc=self.mu_b, scale=self.sigma_b)
        cdf_max = norm.cdf(self.y_max, loc=self.mu_b, scale=self.sigma_b)
        trunc_scale = 1 / (cdf_max - cdf_min)
        return norm.pdf(y, loc=self.mu_b, scale=self.sigma_b) * trunc_scale

    def signal(self, x, y):
        """Joint PDF (X, Y) of the signal."""
        return self.g_s(x) * self.h_s(y)

    def background(self, x, y):
        """Joint PDF (X, Y) of the background."""
        return self.g_b(x) * self.h_b(y)

    def total(self, x, y):
        """PDF of signal + background as a function of X and Y."""
        return self.f * self.signal(x, y) + (1 - self.f) * self.background(x, y)

    # Sampling
    def g_s_sample(self, n):
        """Sample n points from the X component of the signal."""
        p = np.random.uniform(0, 1, n)

        # Scale inputs for truncation
        cdf_min = crystalball.cdf(
            self.x_min, self.beta, self.m, loc=self.mu, scale=self.sigma
        )
        cdf_max = crystalball.cdf(
            self.x_max, self.beta, self.m, loc=self.mu, scale=self.sigma
        )
        p_scaled = (cdf_max - cdf_min) * p + cdf_min

        return crystalball.ppf(
            p_scaled, self.beta, self.m, loc=self.mu, scale=self.sigma
        )

    def g_b_sample(self, n):
        """Sample n points from the X component of the background."""
        return np.random.uniform(self.x_min, self.x_max, n)

    def h_s_sample(self, n):
        """Sample n points from the Y component of the signal."""
        p = np.random.uniform(0, 1, n)

        # Scale inputs for truncation
        cdf_min = expon.cdf(self.y_min, scale=1 / self.lam)
        cdf_max = expon.cdf(self.y_max, scale=1 / self.lam)
        p_scaled = (cdf_max - cdf_min) * p + cdf_min

        return expon.ppf(p_scaled, scale=1 / self.lam)

    def h_b_sample(self, n):
        """Sample n points from the Y component of the background."""
        p = np.random.uniform(0, 1, n)

        # Scale inputs for truncation
        cdf_min = norm.cdf(self.y_min, loc=self.mu_b, scale=self.sigma_b)
        cdf_max = norm.cdf(self.y_max, loc=self.mu_b, scale=self.sigma_b)
        p_scaled = (cdf_max - cdf_min) * p + cdf_min

        return norm.ppf(p_scaled, loc=self.mu_b, scale=self.sigma_b)

    def sample(self, n):
        """Sample n points from the total PDF (signal + background)."""

        # Splitting into signal and background samples based on f
        n_signal = int(n * self.f)
        n_background = n - n_signal

        # Generating x samples
        x_signal = self.g_s_sample(n_signal)
        x_background = self.g_b_sample(n_background)
        x_samples = np.concatenate((x_signal, x_background))

        # Generating y samples
        y_signal = self.h_s_sample(n_signal)
        y_background = self.h_b_sample(n_background)
        y_samples = np.concatenate((y_signal, y_background))

        # Shuffle x and y
        indices = np.random.permutation(n)
        x_samples = x_samples[indices]
        y_samples = y_samples[indices]

        return x_samples, y_samples
