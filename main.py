import numpy as np
import matplotlib.pyplot as plt

def dft(x):
    """
    Compute the Discrete Fourier Transform of the 1D array x.
    """
    N = len(x)
    n = np.arange(N)
    k = n.reshape((N, 1))
    e = np.exp(-2j * np.pi * k * n / N)
    
    X = np.dot(e, x)
    
    return X

# Create a sample signal
# A sum of two sine waves
sampling_rate = 100  # Hz
t = np.arange(0, 1, 1/sampling_rate)
f1 = 5  # Hz
f2 = 15 # Hz
signal = np.sin(2 * np.pi * f1 * t) + 0.5 * np.sin(2 * np.pi * f2 * t)

# Compute the DFT
dft_result = dft(signal)

# Compute the frequencies for the x-axis of the DFT plot
N = len(signal)
frequencies = np.arange(N) * sampling_rate / N

# Plot the results
plt.figure(figsize=(12, 6))

# Plot the original signal
plt.subplot(1, 2, 1)
plt.plot(t, signal)
plt.title("Original Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")

# Plot the magnitude of the DFT
plt.subplot(1, 2, 2)
# We only plot the first half of the frequencies due to symmetry
plt.scatter(frequencies[:N // 2], np.abs(dft_result)[:N // 2] * 1/N)
plt.title("Discrete Fourier Transform (Magnitude)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid()

plt.tight_layout()
plt.savefig('fourier_transform.png')
