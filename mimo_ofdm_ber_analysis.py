import numpy as np
import matplotlib.pyplot as plt

# 2x2 MIMO-OFDM configuration
N = 64
CP = 16
num_symbols = 1000
num_tx = 2
num_rx = 2

SNR_values = [0, 5, 10, 15, 20, 25, 30]

np.random.seed(42)

# Generate random input bits
input_bits = np.random.randint(
    0, 2, (num_tx, num_symbols, N * 2)
)

# QPSK modulation
bit_pairs = input_bits.reshape(
    num_tx, num_symbols, N, 2
)

qpsk_symbols = (
    (1 - 2 * bit_pairs[..., 0]) +
    1j * (1 - 2 * bit_pairs[..., 1])
) / np.sqrt(2)

# OFDM modulation using IFFT
ifft_output = np.fft.ifft(qpsk_symbols, axis=2)

# Add cyclic prefix
cyclic_prefix = ifft_output[:, :, -CP:]

ofdm_transmitted = np.concatenate(
    (cyclic_prefix, ifft_output), axis=2
)

# Remove cyclic prefix and perform FFT
received_time = ofdm_transmitted[:, :, CP:]

tx_frequency = np.fft.fft(received_time, axis=2)

# Prepare data for MIMO channel
tx_data = np.transpose(tx_frequency, (1, 2, 0))

# Generate Rayleigh fading channel
H = (
    np.random.randn(num_symbols, N, num_rx, num_tx) +
    1j * np.random.randn(num_symbols, N, num_rx, num_tx)
) / np.sqrt(2)

# Store BER results
ber_values = []

print("2x2 MIMO-OFDM BER vs SNR ANALYSIS")
print("-----------------------------------")
print("Transmit antennas:", num_tx)
print("Receive antennas:", num_rx)
print("Subcarriers:", N)
print("OFDM symbols:", num_symbols)

# Test different SNR values
for snr_db in SNR_values:

    # Convert SNR from dB to linear scale
    snr_linear = 10 ** (snr_db / 10)

    # Calculate noise power
    noise_power = 1 / snr_linear

    # MIMO channel transmission
    received_signal = np.einsum(
        'snrt,snt->snr', H, tx_data
    )

    # Add AWGN noise
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(num_symbols, N, num_rx) +
        1j * np.random.randn(num_symbols, N, num_rx)
    )

    received_signal_noisy = received_signal + noise

    # Zero Forcing MIMO detection
    estimated_symbols = np.linalg.solve(
        H, received_signal_noisy[..., np.newaxis]
    )[..., 0]

    # QPSK demodulation
    recovered_bits = np.stack(
        (
            estimated_symbols.real < 0,
            estimated_symbols.imag < 0
        ),
        axis=-1
    ).astype(int)

    recovered_bits = recovered_bits.transpose(
        2, 0, 1, 3
    ).reshape(num_tx, num_symbols, N * 2)

    # Calculate BER
    errors = np.sum(input_bits != recovered_bits)
    total_bits = input_bits.size

    ber = errors / total_bits

    ber_values.append(ber)

    print(
        f"SNR: {snr_db:2d} dB | "
        f"Errors: {errors:6d} | "
        f"BER: {ber:.8f}"
    )

# Display BER results
print("\nBER ANALYSIS COMPLETED")
print("-----------------------------------")

# Plot BER vs SNR
plt.figure(figsize=(9, 6))

plot_ber = np.maximum(
    ber_values, 0.5 / total_bits
)

plt.semilogy(
    SNR_values,
    plot_ber,
    marker='o',
    linewidth=2,
    markersize=7,
    label='2x2 MIMO-OFDM (ZF)'
)

plt.title("BER vs SNR Performance of 2x2 MIMO-OFDM")
plt.xlabel("SNR (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.xticks(SNR_values)
plt.grid(True, which='both')
plt.legend()
plt.tight_layout()
plt.show()

# Plot transmitted signals
plt.figure(figsize=(10, 4))

plt.plot(
    np.real(ofdm_transmitted[0, 0]),
    label="Transmit Antenna 1"
)

plt.plot(
    np.real(ofdm_transmitted[1, 0]),
    label="Transmit Antenna 2"
)

plt.title("2x2 MIMO-OFDM Transmitted Signals")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
