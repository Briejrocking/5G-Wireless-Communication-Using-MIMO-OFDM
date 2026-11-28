import numpy as np
import matplotlib.pyplot as plt

# OFDM system configuration
N = 64
CP = 16
num_symbols = 100

# Generate random input bits
input_bits = np.random.randint(0, 2, N * 2 * num_symbols)

# QPSK modulation
bit_pairs = input_bits.reshape(-1, 2)

qpsk_symbols = (
    (1 - 2 * bit_pairs[:, 0]) +
    1j * (1 - 2 * bit_pairs[:, 1])
) / np.sqrt(2)

# Arrange QPSK symbols into OFDM blocks
ofdm_blocks = qpsk_symbols.reshape(num_symbols, N)

# Convert frequency-domain symbols into time-domain signals
ifft_output = np.fft.ifft(ofdm_blocks, axis=1)

# Add cyclic prefix
cyclic_prefix = ifft_output[:, -CP:]

ofdm_transmitted = np.concatenate(
    (cyclic_prefix, ifft_output), axis=1
)

# OFDM receiver

# Remove cyclic prefix
received_signal = ofdm_transmitted[:, CP:]

# Convert time-domain signal back to frequency domain
fft_output = np.fft.fft(received_signal, axis=1)

# Recover QPSK symbols
received_symbols = fft_output.flatten()

# QPSK demodulation
recovered_bits = np.column_stack((
    received_symbols.real < 0,
    received_symbols.imag < 0
)).astype(int).flatten()

# Calculate bit error rate
errors = np.sum(input_bits != recovered_bits)
total_bits = len(input_bits)
ber = errors / total_bits

# Display simulation results
print("OFDM TRANSMITTER AND RECEIVER")
print("--------------------------------")
print("Number of subcarriers:", N)
print("Cyclic prefix length:", CP)
print("Number of OFDM symbols:", num_symbols)
print("Transmitted signal shape:", ofdm_transmitted.shape)

print("\nRECEIVER PERFORMANCE")
print("--------------------------------")
print("Total transmitted bits:", total_bits)
print("Recovered bits:", len(recovered_bits))
print("Bit errors:", errors)
print("Bit Error Rate (BER):", ber)

# Plot transmitted OFDM signal
plt.figure(figsize=(10, 4))
plt.plot(np.real(ofdm_transmitted[0]))
plt.title("OFDM Transmitted Signal")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude")
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot received QPSK constellation
plt.figure(figsize=(6, 6))
plt.scatter(
    received_symbols.real,
    received_symbols.imag,
    s=10
)
plt.title("Received QPSK Constellation")
plt.xlabel("In-phase")
plt.ylabel("Quadrature")
plt.grid(True)
plt.axis("equal")
plt.tight_layout()
plt.show()
