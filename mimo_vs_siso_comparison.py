import numpy as np
import matplotlib.pyplot as plt

# System configuration
N = 64
num_symbols = 1000
SNR_values = [0, 5, 10, 15, 20, 25, 30]

np.random.seed(42)

# Generate QPSK data
bits = np.random.randint(
    0, 2, (2, num_symbols, N, 2)
)

symbols = (
    (1 - 2 * bits[..., 0]) +
    1j * (1 - 2 * bits[..., 1])
) / np.sqrt(2)

# Frequency-domain transmitted data
tx_data = symbols.transpose(1, 2, 0)

# Generate Rayleigh fading channel
H = (
    np.random.randn(num_symbols, N, 2, 2) +
    1j * np.random.randn(num_symbols, N, 2, 2)
) / np.sqrt(2)

# Generate SISO channel
h_siso = (
    np.random.randn(num_symbols, N) +
    1j * np.random.randn(num_symbols, N)
) / np.sqrt(2)

ber_siso = []
ber_mimo = []

# SNR simulation
for snr_db in SNR_values:

    snr = 10 ** (snr_db / 10)
    noise_power = 1 / snr

    # ---------------- SISO ----------------

    siso_signal = symbols[0].transpose(0, 1)

    received_siso = h_siso * siso_signal

    noise_siso = np.sqrt(noise_power / 2) * (
        np.random.randn(num_symbols, N) +
        1j * np.random.randn(num_symbols, N)
    )

    received_siso += noise_siso

    estimated_siso = received_siso / h_siso

    recovered_siso = np.stack(
        (
            estimated_siso.real < 0,
            estimated_siso.imag < 0
        ), axis=-1
    ).astype(int)

    errors_siso = np.sum(
        bits[0] != recovered_siso
    )

    ber_siso.append(errors_siso / (num_symbols * N * 2))

    # ---------------- 2x2 MIMO ----------------

    received_mimo = np.einsum(
        'snrt,snt->snr', H, tx_data
    )

    noise_mimo = np.sqrt(noise_power / 2) * (
        np.random.randn(num_symbols, N, 2) +
        1j * np.random.randn(num_symbols, N, 2)
    )

    received_mimo += noise_mimo

    estimated_mimo = np.linalg.solve(
        H, received_mimo[..., np.newaxis]
    )[..., 0]

    recovered_mimo = np.stack(
        (
            estimated_mimo.real < 0,
            estimated_mimo.imag < 0
        ), axis=-1
    ).astype(int)

    recovered_mimo = recovered_mimo.transpose(
        2, 0, 1, 3
    )

    errors_mimo = np.sum(
        bits != recovered_mimo
    )

    ber_mimo.append(
        errors_mimo / bits.size
    )

    print(
        f"SNR: {snr_db:2d} dB | "
        f"SISO BER: {ber_siso[-1]:.6f} | "
        f"MIMO BER: {ber_mimo[-1]:.6f}"
    )

# Plot comparison
plt.figure(figsize=(9, 6))

plt.semilogy(
    SNR_values,
    np.maximum(ber_siso, 0.5 / (num_symbols * N * 2)),
    marker='o',
    linewidth=2,
    label='SISO-OFDM'
)

plt.semilogy(
    SNR_values,
    np.maximum(ber_mimo, 0.5 / bits.size),
    marker='s',
    linewidth=2,
    label='2x2 MIMO-OFDM (ZF)'
)

plt.title("SISO vs 2x2 MIMO-OFDM Performance")
plt.xlabel("SNR (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.xticks(SNR_values)
plt.grid(True, which='both')
plt.legend()
plt.tight_layout()
plt.show()

print("\nSISO vs MIMO comparison completed!")
