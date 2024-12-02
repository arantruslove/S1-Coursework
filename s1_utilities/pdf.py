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
