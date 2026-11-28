import numpy as np
import matplotlib.pyplot as plt

# 2x2 MIMO-OFDM system configuration
N = 64
CP = 16
num_symbols = 100
num_tx = 2
num_rx = 2
SNR_dB = 20

# Generate random input bits for two transmit antennas
input_bits = np.random.randint(
    0, 2, (num_tx, num_symbols, N * 2)
)

# QPSK modulation
bit_pairs = input_bits.reshape(num_tx, num_symbols, N, 2)

qpsk_symbols = (
    (1 - 2 * bit_pairs[..., 0]) +
    1j * (1 - 2 * bit_pairs[..., 1])
) / np.sqrt(2)

# OFDM modulation: IFFT
ifft_output = np.fft.ifft(qpsk_symbols, axis=2)

# Add cyclic prefix
cyclic_prefix = ifft_output[:, :, -CP:]

ofdm_transmitted = np.concatenate(
    (cyclic_prefix, ifft_output), axis=2
)

# OFDM receiver: remove cyclic prefix
received_time = ofdm_transmitted[:, :, CP:]

# FFT
tx_frequency = np.fft.fft(received_time, axis=2)

# Generate 2x2 Rayleigh fading channel
H = (
    np.random.randn(num_symbols, N, num_rx, num_tx) +
    1j * np.random.randn(num_symbols, N, num_rx, num_tx)
) / np.sqrt(2)

# Transmit signals through MIMO channel
tx_data = np.transpose(tx_frequency, (1, 2, 0))

received_signal = np.einsum(
    'snrt,snt->snr', H, tx_data
)

# Add AWGN noise
snr_linear = 10 ** (SNR_dB / 10)
noise_power = 1 / snr_linear

noise = np.sqrt(noise_power / 2) * (
    np.random.randn(num_symbols, N, num_rx) +
    1j * np.random.randn(num_symbols, N, num_rx)
)

received_signal += noise

# Zero Forcing (ZF) MIMO detection
estimated_symbols = np.linalg.solve(
    H, received_signal[..., np.newaxis]
)[..., 0]

# QPSK demodulation
recovered_bits = np.stack(
    (
        estimated_symbols.real < 0,
        estimated_symbols.imag < 0
    ),
    axis=-1
).astype(int)

recovered_bits = recovered_bits.reshape(
    num_symbols, N, num_tx, 2
).transpose(2, 0, 1, 3).reshape(num_tx, num_symbols, N * 2)

# Calculate BER
errors = np.sum(input_bits != recovered_bits)
total_bits = input_bits.size
ber = errors / total_bits

# Display results
print("2x2 MIMO-OFDM SIMULATION")
print("--------------------------------")
print("Number of transmit antennas:", num_tx)
print("Number of receive antennas:", num_rx)
print("Number of subcarriers:", N)
print("Cyclic prefix length:", CP)
print("Number of OFDM symbols:", num_symbols)
print("SNR:", SNR_dB, "dB")

print("\nTRANSMISSION RESULTS")
print("--------------------------------")
print("Transmitted signal shape:", ofdm_transmitted.shape)
print("Received signal shape:", received_signal.shape)

print("\nRECEIVER PERFORMANCE")
print("--------------------------------")
print("Total transmitted bits:", total_bits)
print("Recovered bits:", recovered_bits.size)
print("Bit errors:", errors)
print("Bit Error Rate (BER):", ber)

# Plot transmitted OFDM signals
plt.figure(figsize=(10, 4))

plt.plot(np.real(ofdm_transmitted[0, 0]),
         label="Transmit Antenna 1")

plt.plot(np.real(ofdm_transmitted[1, 0]),
         label="Transmit Antenna 2")

plt.title("2x2 MIMO-OFDM Transmitted Signals")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot received QPSK constellation
plt.figure(figsize=(6, 6))

plt.scatter(
    estimated_symbols.real.flatten(),
    estimated_symbols.imag.flatten(),
    s=10
)

plt.title("Received QPSK Constellation - 2x2 MIMO")
plt.xlabel("In-phase")
plt.ylabel("Quadrature")
plt.grid(True)
plt.axis("equal")
plt.tight_layout()
plt.show()
