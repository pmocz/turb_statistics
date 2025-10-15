import h5py
import numpy as np
import matplotlib.pyplot as plt

# Isotropic Turbulence (Navier-Stokes)
# Read 1D skewer data as a function of time from file isotropic1024coarse.h5
# JHU Turbulence Database
# https://turbulence.idies.jhu.edu/datasets/homogeneousTurbulence/isotropic
# https://turbulence.idies.jhu.edu/cutout/jobs
# Philip Mocz (2025)

# boxsize = 2pi
# Reynolds number ~ 433
# dt =  0.002

# Process all three skewer directions: x, y, z
files = {
    "x": "isotropic1024coarse_x_skewer.h5",
    #    "y": "isotropic1024coarse_y_skewer.h5",
    "z": "isotropic1024coarse_z_skewer.h5",
}

all_keys = files.keys()

skewer_data = {}

for axis, filename in files.items():
    # Optionally print datasets in the file
    with h5py.File(filename, "r") as f:

        def print_datasets(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"{axis}: {name}")

        f.visititems(print_datasets)

    # Combine data Velocity_0001 ... Velocity_5024 into single array
    data = []
    for i in range(1, 5025):
        dataset_name = f"Velocity_{i:04d}"
        with h5py.File(filename, "r") as f:
            data.append(f[dataset_name][:])
    data = np.array(data)
    # drop dimensions of size 1
    data = np.squeeze(data)
    assert data.shape == (5024, 1024, 3)

    n_t = data.shape[0]
    n_x = data.shape[1]
    boxsize = 2 * np.pi
    dt = 0.002
    dx = boxsize / n_x
    t_end = dt * n_t

    print(f"{axis}-skewer data shape:", data.shape)
    skewer_data[axis] = data

# Create plot (imshow) of vx, vy, vz with color range -max(data) to max(data):
vmax = max(np.abs(skewer_data[axis]).max() for axis in skewer_data)
vmin = -vmax

# Plot for all skewer axes
for axis in all_keys:
    data = skewer_data[axis]
    plt.figure(figsize=(6, 8))
    plt.subplot(3, 1, 1)
    plt.imshow(
        data[:, :, 0].T,
        origin="lower",
        aspect=1,
        extent=[0, t_end, 0, 2 * np.pi],
        cmap="bwr",
        vmin=vmin,
        vmax=vmax,
    )
    plt.colorbar(label="vx")
    plt.ylabel("space")
    plt.title(f"Isotropic Turbulence Velocity Field 1D Skewer ({axis}) vs Time")
    plt.subplot(3, 1, 2)
    plt.imshow(
        data[:, :, 1].T,
        origin="lower",
        aspect=1,
        extent=[0, t_end, 0, 2 * np.pi],
        cmap="bwr",
        vmin=vmin,
        vmax=vmax,
    )
    plt.colorbar(label="vy")
    plt.ylabel("space")
    plt.subplot(3, 1, 3)
    plt.imshow(
        data[:, :, 2].T,
        origin="lower",
        aspect=1,
        extent=[0, t_end, 0, 2 * np.pi],
        cmap="bwr",
        vmin=vmin,
        vmax=vmax,
    )
    plt.colorbar(label="vz")
    plt.xlabel("time")
    plt.ylabel("space")
    plt.tight_layout()
    plt.savefig(f"turb_spacetime_{axis}_skewer.png", dpi=300)
    plt.show()


# Calculate the power spectrum for each velocity component, average over time and over the 3 skewers
k_vals = np.fft.fftfreq(n_x, d=dx)  # wave numbers
k_vals = np.fft.fftshift(k_vals)
power_spectra_all = []

for axis in all_keys:
    data_axis = skewer_data[axis]
    power_spectrum = np.zeros((n_t, n_x))
    for t in range(n_t):
        for comp in range(3):
            fft_comp = np.fft.fft(data_axis[t, :, comp])
            fft_comp = np.fft.fftshift(fft_comp)
            power_spectrum[t] += np.abs(fft_comp) ** 2
    power_spectrum /= 3  # average over 3 components
    power_spectrum = np.mean(power_spectrum, axis=0)  # average over time
    power_spectra_all.append(power_spectrum)

# Average over the 3 skewers
power_spectrum_avg = np.mean(power_spectra_all, axis=0)

# Plot the power spectrum with k^{-5/3} reference
plt.figure(figsize=(6, 6))
plt.loglog(k_vals[n_x // 2 :], power_spectrum_avg[n_x // 2 :], label="spatial spectrum")

# Reference k^{-5/3} line
k_ref = k_vals[n_x // 2 + 1 :]  # skip k=0 to avoid division by zero
ref = power_spectrum_avg[n_x // 2 + 1] * (k_ref / k_ref[0]) ** (-5 / 3)
plt.loglog(k_ref, ref, "k--", label=r"$k^{-5/3}$")

plt.xlabel("$k$")
plt.ylabel("power")
plt.title("Spatial Spectrum")
plt.ylim(1e-1, 1e6)
plt.legend()
plt.savefig("turb_spatial_spectrum.png", dpi=300)
plt.show()


# Compute the temporal spectrum at all spatial points and average over 3 skewers
freq_spectra_all = []

for axis in all_keys:
    data_axis = skewer_data[axis]
    freq_spectrum = np.zeros((n_t, n_x, 3))
    for x_index in range(n_x):
        for comp in range(3):
            fft_time = np.fft.fft(data_axis[:, x_index, comp])
            freq_spectrum[:, x_index, comp] = np.abs(fft_time) ** 2
    # Average over spatial points and components
    freq_spectrum_avg = np.mean(freq_spectrum, axis=(1, 2))
    freq_spectra_all.append(freq_spectrum_avg)

# Average over the 3 skewers
freq_spectrum_avg_all = np.mean(freq_spectra_all, axis=0)
freqs = np.fft.fftfreq(n_t, d=dt)
freqs = np.fft.fftshift(freqs)
freq_spectrum_avg_all = np.fft.fftshift(freq_spectrum_avg_all)

# Plot the temporal spectrum
plt.figure(figsize=(6, 6))
plt.loglog(
    freqs[n_t // 2 :], freq_spectrum_avg_all[n_t // 2 :], label="temporal spectrum"
)

# Reference f^{-5/3} line
ref_freq = freq_spectrum_avg_all[n_t // 2 + 1] * (
    freqs[n_t // 2 + 1 :] / freqs[n_t // 2 + 1]
) ** (-5 / 3)
plt.loglog(freqs[n_t // 2 + 1 :], ref_freq, "k--", label=r"$f^{-5/3}$")

# Reference f^{-3/2} line
ref_freq_k3_2 = freq_spectrum_avg_all[n_t // 2 + 1] * (
    freqs[n_t // 2 + 1 :] / freqs[n_t // 2 + 1]
) ** (-3 / 2)
plt.loglog(freqs[n_t // 2 + 1 :], ref_freq_k3_2, "r--", label=r"$f^{-3/2}$")

plt.xlabel("$f$")
plt.ylabel("power")
plt.title("Temporal Spectrum")
plt.ylim(1e-1, 1e6)
plt.legend()
plt.savefig("turb_temporal_spectrum.png", dpi=300)
plt.show()
