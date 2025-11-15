import cv2, glob, numpy as np

mask_paths = glob.glob(r"H:\OMG-Seg\data\BraTS_MMSeg\annotations\train\*.png")

for path in mask_paths[:10]:
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    unique_vals = np.unique(mask)
    print(path, unique_vals)
