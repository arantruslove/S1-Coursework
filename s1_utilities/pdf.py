import numpy as np
from scipy.stats import crystalball, expon, uniform, norm


def check_input(func):
    """Checks that the input x falls between x_min and x_max."""

    def wrapper(*args):
        x, x_min, x_max = args[0], args[-2], args[-1]
        if not np.all((x_min <= x) & (x <= x_max)):
            raise ValueError(
                f"input contains values outside the range [{x_min}, {x_max}]"
            )
        return func(*args)

    return wrapper


@check_input
def g_s(x, mu, sigma, beta, m, x_min=0, x_max=5):
    """PDF of the X component of the signal."""
    # Renormalisation factor due to truncation
    cdf_min = crystalball.cdf(x_min, beta, m, loc=mu, scale=sigma)
    cdf_max = crystalball.cdf(x_max, beta, m, loc=mu, scale=sigma)
    trunc_scale = 1 / (cdf_max - cdf_min)
    return crystalball.pdf(x, beta, m, loc=mu, scale=sigma) * trunc_scale


@check_input
def h_s(y, lam, y_min=0, y_max=10):
    """PDF of the Y component of the signal."""
    # Renormalisation factor due to truncation
    cdf_min = expon.cdf(y_min, scale=1 / lam)
    cdf_max = expon.cdf(y_max, scale=1 / lam)
    trunc_scale = 1 / (cdf_max - cdf_min)
    return expon.pdf(y, scale=1 / lam) * trunc_scale


@check_input
def g_b(x, x_min=0, x_max=5):
    """PDF of the X component of the background."""
    return uniform.pdf(x, loc=x_min, scale=x_max - x_min)


@check_input
def h_b(y, mu, sigma, y_min=0, y_max=10):
    """PDF of the Y component of the background."""
    # Renormalisation factor due to truncation
    cdf_min = norm.cdf(y_min, loc=mu, scale=sigma)
    cdf_max = norm.cdf(y_max, loc=mu, scale=sigma)
    trunc_scale = 1 / (cdf_max - cdf_min)
    return norm.pdf(y, loc=mu, scale=sigma) * trunc_scale


def signal_pdf(x, y, mu, sigma, beta, m, lam, x_min=0, x_max=5, y_min=0, y_max=10):
    """Joint PDF (X, Y) of the signal."""
    p_x = g_s(x, mu, sigma, beta, m, x_min, x_max)
    p_y = h_s(y, lam, y_min, y_max)
    return p_x * p_y


def background_pdf(x, y, mu, sigma, x_min=0, x_max=5, y_min=0, y_max=10):
    """Joint PDF (X, Y) of the background."""
    p_x = g_b(x, x_min, x_max)
    p_y = h_b(y, mu, sigma, y_min, y_max)
    return p_x * p_y


def total_pdf(
    x, y, f, mu, sigma, beta, m, lam, mu_b, sigma_b, x_min=0, x_max=5, y_min=0, y_max=10
):
    """PDF of signal + background as a function of X and Y."""
    if not 0 <= f <= 1:
        raise ValueError(f"f is {f} but must fall in the range [0, 1]")

    p_s = signal_pdf(x, y, mu, sigma, beta, m, lam, x_min, x_max, y_min, y_max)
    p_b = background_pdf(x, y, mu_b, sigma_b, x_min, x_max, y_min, y_max)
    return f * p_s + (1 - f) * p_b
