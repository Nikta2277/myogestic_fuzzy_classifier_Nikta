import zarr, numpy as np

zarr_path = r"C:\Users\yh02ymyr\Desktop\myogestic2\MyoGestic\myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.zarr"
z = zarr.open(zarr_path, mode="r")
g = z["training"]

print("splits:", list(z.group_keys()))
print("training array keys:", list(g.array_keys()))
print("training group keys:", list(g.group_keys()))

emg = g["emg"]
emg_keys = list(emg.array_keys())
print("emg keys:", emg_keys)

k = emg_keys[0]
print("example emg key:", k)
print("feature array shape:", emg[k].shape, "dtype:", emg[k].dtype)

s = np.asarray(emg[k][0])
print("one sample shape:", s.shape, "dtype:", s.dtype)
print("one sample first 10:", s.reshape(-1)[:10])

for key in ["label", "class", "one_hot_class"]:
    if key in g:
        arr = g[key]
        s0 = np.asarray(arr[0]).reshape(-1)
        print("LABEL:", key, "shape:", arr.shape, "dtype:", arr.dtype, "sample0:", s0[:10])
