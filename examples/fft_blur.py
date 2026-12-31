"""Gaussian blur of any radius via mtlpy.fft.

A Gaussian blur is a multiplication in frequency space, so the cost doesn't
depend on sigma. Edges wrap around, because the FFT treats the image as
periodic; pad it first if that matters.
"""
import numpy as np

import mtlpy
from mtlpy import fft


def gaussian_response(shape, sigma):
    """The blur's gain at each rfft2 bin (the transform of a unit-sum Gaussian)."""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    return np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2)).astype(np.float32)


def main():
    device = mtlpy.Device()
    image = np.zeros((1080, 1920), dtype=np.float32)
    image[400:680, 800:1120] = 1.0

    response = device.buffer(gaussian_response(image.shape, sigma=25.0))
    spectrum = fft.rfft2(device.buffer(image))
    spectrum *= response                          # complex64 * float32, in place
    blurred = fft.irfft2(spectrum, s=image.shape).numpy()

    print(f"mean before {image.mean():.6f}, after {blurred.mean():.6f}")   # unchanged
    print(f"peak before {image.max():.3f}, after {blurred.max():.3f}")
    print(f"at the edge of the square: {blurred[540, 800]:.3f}")           # about 0.5


if __name__ == "__main__":
    main()
