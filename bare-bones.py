import numpy as np
import cv2 as cv
from scipy.signal import find_peaks
from matplotlib import pyplot as plt

def robust_signal(peaks: np.ndarray) -> float:
	if len(peaks) < 2:
		return float("nan")  # not enough data

	deltas = peaks[1:] - peaks[:-1]
	n = len(peaks)
	cut = 0 if n < 10 else n // 10  # 10%
	# sort and trim
	deltas = np.sort(deltas)[cut : n - cut]
	period = np.mean(deltas)

	offsets = peaks % period
	offsets = np.sort(offsets)[cut : n - cut]
	offset = np.mean(offsets)
	return period, offset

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
	y0 = max(0, int(np.round(y0_f)))
	x0 = max(0, int(np.round(x0_f)))
	y1 = min(img.shape[0], int(np.round(y0_f + h_f)))
	x1 = min(img.shape[1], int(np.round(x0_f + w_f)))

	block = img[y0:y1, x0:x1]

	pixels = block.reshape(-1, 3)  # shape (N,3) -> from 2D to 1D pixels
	median = np.median(pixels, axis=0)
	distances = np.linalg.norm(pixels - median, axis=1)
	cutoff = np.percentile(distances, 100-trim_fraction)
	trimmed_pixels = pixels[distances <= cutoff]
	return np.mean(trimmed_pixels, axis=0)

def downscale_image(img, period_x, period_y, offset_x, offset_y):
	"""
	img: np.array(H,W,3) for RGB
	period_x, period_y: estimated pixel size in pixels
	offset_x, offset_y: estimated pixel offset in pixels
	Returns:
	"""
	h, w, _ = img.shape
	offset_neg_x = offset_x - period_x
	offset_neg_y = offset_y - period_y

	steps_x = int((w - offset_neg_x) // period_x)
	steps_y = int((h - offset_neg_y) // period_y)

	downscaled = np.zeros((steps_y, steps_x, 3), np.uint8)

	for y in range(steps_y):
		for x in range(steps_x):
			dx = offset_neg_x + x * period_x
			dy = offset_neg_y + y * period_y
			# print(offset_neg_x, offset_neg_y, dx, dy)
			downscaled[y, x] = robust_average_block(img, (dy, dx), (period_y, period_x))
	return downscaled

def find_pixel_signals(img, axis):
	sobel = cv.Sobel(img, cv.CV_64F, 1-axis, axis, ksize=5)
	sobel_abs = np.abs(sobel)

	profile = sobel_abs.sum(axis=axis)
	profile = profile / np.max(profile)

	thresh = 0.1
	peaks, _ = find_peaks(profile, height=thresh)
	if axis == 1:
		print(profile)
		print(peaks)
	period, offset = robust_signal(peaks)
	return period, offset

def detect_pixelart(img_path):
	img_bgr = cv.imread(img_path)
	assert img_bgr is not None, "file could not be read, check with os.path.exists()"
	img_rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)
	img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)
	period_x, offset_x = find_pixel_signals(img, 0)
	period_y, offset_y = find_pixel_signals(img, 1)

	print("px", period_x, "py", period_y)
	print("offx", offset_x, "offy", offset_y)
	downscale = downscale_image(img_rgb, period_x, period_y, offset_x, offset_y)
	print("taking my merry time")
	plt.imshow(downscale, interpolation='nearest')
	plt.show()
	# high_res = cv.resize(downscale, (downscale.shape[1]*8, downscale.shape[0]*8), interpolation = cv.INTER_NEAREST)
	# cv.imwrite('downscale.png', cv.cvtColor(high_res, cv.COLOR_RGB2BGR))

# img_path = 'res/fungi.jpg'
# img_path = 'res/grid-cubic-x2.7.png'
img_path = 'res/pixelart1.png'
detect_pixelart(img_path)
