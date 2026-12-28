import jax.numpy as jnp
from scipy.fft import next_fast_len


def convolve_same(input_signal, kernel):
    """Return the centered linear convolution with the input signal's length.

    Note:
        this function is substitute of jnp.convolve, which requires cuDNN

    Args:
        input_signal (1D array): original input signal
        kernel (1D array): convolution kernel

    Returns:
        1D array: centered convolution with the same length as input_signal
    """
    input_length = len(input_signal)
    filter_length = len(kernel)
    fft_length = next_fast_len(input_length + filter_length - 1, real=True)
    convolved_signal = jnp.fft.irfft(
        jnp.fft.rfft(input_signal, n=fft_length) * jnp.fft.rfft(kernel, n=fft_length),
        n=fft_length,
    )
    n = (filter_length - 1) // 2
    convolved_signal = convolved_signal[n:n + input_length]
    return convolved_signal
