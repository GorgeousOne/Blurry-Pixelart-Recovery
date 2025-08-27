import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt
from scipy.signal import find_peaks


def find_pixel_signal_robust(peaks: np.ndarray) -> float:
	if len(peaks) < 2:
		return float("nan")  # not enough data

	deltas = peaks[1:] - peaks[:-1]
	if len(deltas) < 10:  # not enough values to meaningfully trim
		return np.mean(deltas)

	# sort and trim
	sorted_deltas = np.sort(deltas)
	n = len(peaks)
	cut = n // 10  # 10%

	trimmed = sorted_deltas[cut : n - cut]
	period = np.mean(trimmed)

	offsets = peaks % period
	offsets = np.sort(offsets)[cut : n - cut]
	offset = np.mean(offsets)

	return period, offset, deltas

def robust_average_block(img, top_left, size, trim_fraction=20):
	"""
	img: np.array(H,W,3) for RGB or (H,W) for grayscale
	top_left: (y, x) coordinate of the top-left corner of the block
	size: (height, width) of the block
	trim_fraction: fraction of farthest pixels to trim (0-0.5)

	Returns:
		avg_color: np.array of shape (3,) for RGB or scalar for grayscale
	"""
	y0_f, x0_f = top_left
	h_f, w_f = size
	assert y0_f < img.shape[0] and x0_f < img.shape[1], f"{top_left} out of bounds for image shape {img.shape[:2]}"
	y0 = max(0, int(np.ceil(y0_f)) + 1)
	x0 = max(0, int(np.ceil(x0_f)) + 1)
	y1 = min(img.shape[0], int(np.floor(y0_f + h_f)) - 1)
	x1 = min(img.shape[1], int(np.floor(x0_f + w_f)) - 1)

	# Extract the block
	block = img[y0:y1, x0:x1]
	# BLOCK = cv.resize(block, (block.shape[0]*32, block.shape[1]*32), interpolation = cv.INTER_NEAREST)
	# cv.imwrite(f'blocks/block{y0}-{x0}.png', BLOCK)

	pixels = block.reshape(-1, 3)  # shape (N,3) -> from 2D to 1D pixels
	median = np.median(pixels, axis=0)
	distances = np.linalg.norm(pixels - median, axis=1)
	cutoff = np.percentile(distances, 100-trim_fraction)
	trimmed_pixels = pixels[distances <= cutoff]
	return np.mean(trimmed_pixels, axis=0)

def downscale_image(img, period_x, period_y, offset_x, offset_y):
	h, w, _ = img.shape
	offset_neg_x = offset_x #- period_x
	offset_neg_y = offset_y #- period_y

	steps_x = int((w - offset_neg_x) // period_x)
	steps_y = int((h - offset_neg_y) // period_y)
	print("steps", steps_x, steps_y)

	downscaled = np.zeros((steps_y, steps_x, 3), np.uint8)

	for y in range(steps_y):
		for x in range(steps_x):
			dx = offset_neg_x + x * period_x
			dy = offset_neg_y + y * period_y
			# print(offset_neg_x, offset_neg_y, dx, dy)
			downscaled[y, x] = robust_average_block(img, (dy, dx), (period_y, period_x))
	return downscaled

# img_path = 'pixelart1.png'
# img_path = 'res/grid-cubic-x2.7.png'
img_path = 'res/pixelart1.png'

# img_bgr = cv.imread('pixelart1.png')
img_bgr = cv.imread(img_path)
assert img_bgr is not None, "file could not be read, check with os.path.exists()"
img_rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)
img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)

# Sobel in X and Y
sobel_x = cv.Sobel(img, cv.CV_64F, 1, 0, ksize=5)
sobel_y = cv.Sobel(img, cv.CV_64F, 0, 1, ksize=5)

sobel_norm = cv.normalize(sobel_y, None, 0, 255, cv.NORM_MINMAX)
sobel_uint8 = np.uint8(sobel_norm)

# take absolute value because edges can swing pos/neg
sobelx_abs = np.abs(sobel_x)
sobely_abs = np.abs(sobel_y)

# sum over rows/cols
profile_x = sobelx_abs.sum(axis=0)   # collapse rows -> 1D profile along cols
profile_y = sobely_abs.sum(axis=1)

thresh = 0.1
profile_x = profile_x / np.max(profile_x)  # normalize
profile_y = profile_y / np.max(profile_y)
peaks_x, _ = find_peaks(profile_x, height=thresh)
peaks_y, _ = find_peaks(profile_y, height=thresh)

# --- visualization ---
plt.figure(figsize=(10,8))

plt.subplot(3,4,10), plt.imshow(img, cmap='gray', interpolation='nearest')
plt.title("Original"), plt.axis("off")

plt.subplot(3,4,5)
plt.plot(profile_y, label="Y row-sum")
plt.plot(peaks_y, profile_y[peaks_y], "rx")
plt.title("Row sums"), plt.legend()

plt.subplot(3,4,6)
plt.plot(profile_x, label="X col-sum")
plt.plot(peaks_x, profile_x[peaks_x], "rx")
plt.title("Column sums"), plt.legend()

period_x, offset_x, deltas_x = find_pixel_signal_robust(peaks_x)
period_y, offset_y, deltas_y = find_pixel_signal_robust(peaks_y)

print("px", period_x, "py", period_y)

plt.subplot(3,4,7)
plt.plot(deltas_x, "o-", label="X deltas")
plt.axhline(period_x, color="red", linestyle="--", label=f"X mean={period_x:.2f}")

plt.subplot(3,4,8)
plt.plot(deltas_y, "o-", label="Y deltas")
plt.axhline(period_y, color="green", linestyle="--", label=f"Y mean={period_y:.2f}")

# not_period_x, offset_x, rms_x = fit_period_linear(peaks_x)
# not_period_y, offset_y, rms_y = fit_period_linear(peaks_y)

n_lines_x = int((img.shape[1] - offset_x) / period_x) + 1
n_lines_y = int((img.shape[0] - offset_y) / period_y) + 1

line_pos_xs = offset_x + np.arange(n_lines_x) * period_x
line_pos_ys = offset_y + np.arange(n_lines_y) * period_y

line_pos_xs = line_pos_xs[line_pos_xs < img.shape[1]]  # inside image width
line_pos_ys = line_pos_ys[line_pos_ys < img.shape[0]]  # inside image width

plt.subplot(3,4,11)#, plt.axis("off")
plt.imshow(img, cmap='gray', interpolation='nearest')
for x in line_pos_xs:
	plt.axvline(x=x, color='red', alpha=0.7, linewidth=0.5)

plt.subplot(3,4,12)#, plt.axis("off")
plt.imshow(img, cmap='gray', interpolation='nearest')
for y in line_pos_ys:
	plt.axhline(y=y, color='red', alpha=0.7, linewidth=0.5)


plt.subplot(3,4,1)
plt.imshow(sobel_x, cmap='gray', interpolation='nearest')
plt.title("Sobel X")#, plt.axis("off")
for x in line_pos_xs:
	plt.axvline(x=x, color='red', alpha=0.7, linewidth=0.5)

plt.subplot(3,4,2)
plt.imshow(sobel_y, cmap='gray', interpolation='nearest')
plt.title("Sobel Y")#, plt.axis("off")
for y in line_pos_ys:
	plt.axhline(y=y, color='red', alpha=0.7, linewidth=0.5)

plt.subplot(3,4,3), plt.axis("off")
plt.imshow(img_rgb)
for y in line_pos_ys:
	plt.axhline(y=y, color='red', alpha=0.7, linewidth=0.5)
for x in line_pos_xs:
	plt.axvline(x=x, color='red', alpha=0.7, linewidth=0.5)

plt.subplot(3,4,4), plt.axis("off")
downscale = downscale_image(img_rgb, period_x, period_y, offset_x, offset_y)
plt.imshow(downscale)


# high_res = cv.resize(downscale, (downscale.shape[1]*8, downscale.shape[0]*8), interpolation = cv.INTER_NEAREST)
# cv.imwrite('downscale.png', cv.cvtColor(high_res, cv.COLOR_RGB2BGR))


plt.tight_layout()
plt.show()
