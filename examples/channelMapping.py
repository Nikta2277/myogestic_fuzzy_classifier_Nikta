import zarr
import numpy as np

zarr_path = "data/datasets/<YOUR_FILE>.zarr"  # change
z = zarr.open(zarr_path, mode="r")

# pick any feature key that exists
keys = list(z["training"]["emg"].keys())
print("Feature keys:", keys)

key = keys[0]  # or set explicitly
arr = z["training"]["emg"][key]

print("Feature:", key)
print("arr shape:", arr.shape)  # expected (N, 32, 1) or similar

# take one sample and flatten channel vector
x = np.asarray(arr[0]).squeeze(-1)  # (32,)
print("x shape:", x.shape)
print("First 16 channel values:", x[:16])

# compare “views” as your current split assumes
for v in range(4):
    ch0, ch1 = 8*v, 8*(v+1)
    print(f"View {v} channels {ch0}:{ch1} values:", x[ch0:ch1])
