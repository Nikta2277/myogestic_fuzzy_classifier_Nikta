import sys, zarr
p = sys.argv[1]
z = zarr.open(p, "r")
print("opened:", p)
print("top groups:", list(z.group_keys()))
for s in ["training","validation","test"]:
    if s in z:
        print("---", s, "---")
        print("emg keys (first 20):", list(z[s]["emg"].keys())[:20])
        k = list(z[s]["emg"].keys())[0]
        print("example feature:", k, "shape:", z[s]["emg"][k].shape)
        print("labels shape:", z[s]["label"].shape)
