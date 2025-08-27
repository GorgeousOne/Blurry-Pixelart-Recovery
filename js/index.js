// waits until OpenCV.js is ready
function onOpenCvReady() {
	console.log("OpenCV.js is ready!");
}

function robustPixelSignal(peaks) {
	if (peaks.length < 2) return [NaN, NaN];

	const deltas = [];
	for (let i = 1; i < peaks.length; i++) deltas.push(peaks[i] - peaks[i - 1]);

	const n = peaks.length;
	const cut = n < 10 ? 0 : Math.floor(n / 10);

	deltas.sort((a, b) => a - b);
	const trimmed = deltas.slice(cut, n - cut);
	const period = trimmed.reduce((a, b) => a + b, 0) / trimmed.length;

	const offsets = peaks.map(p => p % period).sort((a, b) => a - b);
	const trimmedOffsets = offsets.slice(cut, n - cut);
	const offset = trimmedOffsets.reduce((a, b) => a + b, 0) / trimmedOffsets.length;

	return [period, offset];
}

function robustAverageBlock(img, topLeft, size, trimFraction = 20) {
	const [y0f, x0f] = topLeft;
	const [hf, wf] = size;

	const y0 = Math.max(0, Math.round(y0f));
	const x0 = Math.max(0, Math.round(x0f));
	const y1 = Math.min(img.rows, Math.round(y0f + hf));
	const x1 = Math.min(img.cols, Math.round(x0f + wf));

	const rect = new cv.Rect(x0, y0, x1 - x0, y1 - y0);
	const block = img.roi(rect);

	let pixels = [];
	for (let r = 0; r < block.rows; r++) {
		for (let c = 0; c < block.cols; c++) {
			pixels.push(block.ucharPtr(r, c));
		}
	}

	// compute median roughly
	const median = pixels[Math.floor(pixels.length / 2)];
	const distances = pixels.map(p =>
		Math.sqrt((p[0] - median[0]) ** 2 + (p[1] - median[1]) ** 2 + (p[2] - median[2]) ** 2)
	);

	const sorted = [...distances].sort((a, b) => a - b);
	const cutoff = sorted[Math.floor((100 - trimFraction) / 100 * sorted.length)];

	const trimmed = pixels.filter((_, i) => distances[i] <= cutoff);
	const mean = trimmed.reduce((acc, p) => [acc[0] + p[0], acc[1] + p[1], acc[2] + p[2]], [0, 0, 0]);
	return mean.map(v => v / trimmed.length);
}

function downscaleImg(img, periodX, periodY, offsetX, offsetY) {
	const h = img.rows, w = img.cols;

	const stepsX = Math.floor((w - offsetX) / periodX);
	const stepsY = Math.floor((h - offsetY) / periodY);

	const downscaled = new cv.Mat(stepsY, stepsX, cv.CV_8UC3);

	for (let y = 0; y < stepsY; y++) {
		for (let x = 0; x < stepsX; x++) {
			const dx = offsetX + x * periodX;
			const dy = offsetY + y * periodY;
			const avg = robustAverageBlock(img, [dy, dx], [periodY, periodX]);
			downscaled.ucharPtr(y, x)[0] = avg[0];
			downscaled.ucharPtr(y, x)[1] = avg[1];
			downscaled.ucharPtr(y, x)[2] = avg[2];
		}
	}
	return downscaled;
}

function findPeaks(vals, thresh=0.1) {
	//https://github.com/scipy/scipy/blob/main/scipy/signal/_peak_finding_utils.pyx
	const peaks = [];
	const i_max = vals.length - 1;
	let i = 1;

	while (i < i_max) {
		// Test if previous sample is smaller
		if (vals[i] > thresh && vals[i] > vals[i - 1]) {
			let i_ahead = i+1;
			// Find next sample that is unequal to x[i]
			while(i_ahead < i_max && vals[i_ahead] == vals[i]) {
				console.log(i_ahead);
				i_ahead++;
			}
			if (vals[i_ahead] < vals[i]) {
				// peaks.push(Math.floor((i + i_ahead-1) / 2));
				peaks.push((i + i_ahead-1) / 2);
				// Skip samples that can't be maximum
				i = i_ahead;
			}
		}
		i++;
	}
	return peaks;
}

function findPixelSignals(img, axis) {
	const ksize = 5;
	const dx = 1 - axis;
	const dy = axis;

	let sobel = new cv.Mat();
	cv.Sobel(img, sobel, cv.CV_64F, dx, dy, ksize);
	// let abs = new cv.Mat();
	// cv.convertScaleAbs(sobel, abs);
	// let buf = cv.imencode('.png', abs); // OpenCV.js (wasm build) may not support imencode though

	let sobelAbs = new cv.Mat();
	cv.convertScaleAbs(sobel, sobelAbs);

	let profile = [];
	if (axis === 0) {
		for (let x = 0; x < sobelAbs.cols; x++) {
			let sum = 0;
			for (let y = 0; y < sobelAbs.rows; y++) {
				sum += sobelAbs.ucharAt(y, x);
			}
			profile.push(sum);
		}
	} else {
		for (let y = 0; y < sobelAbs.rows; y++) {
			let sum = 0;
			for (let x = 0; x < sobelAbs.cols; x++) {
				sum += sobelAbs.ucharAt(y, x);
			}
			profile.push(sum);
		}
	}

	const maxVal = Math.max(...profile);
	profile = profile.map(v => v / maxVal);

	const peaks = findPeaks(profile);
	// if (axis == 0) {
		// console.log(profile);
		console.log(peaks);
	// }
	sobel.delete();
	sobelAbs.delete();
	return robustPixelSignal(peaks);
}

async function detectPixelArt(imgElement) {

	let src = cv.imread(imgElement);
	let gray = new cv.Mat();
	cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

	const [periodX, offsetX] = findPixelSignals(gray, 1);
	const [periodY, offsetY] = findPixelSignals(gray, 0);
	console.log("px", periodX, "py", periodY);
	console.log("offx", offsetX, "offy", offsetY);

	const downscaled = downscaleImg(src, periodX, periodY, offsetX, offsetY);
	const factor = Math.max(1, Math.floor(700 / downscaled.cols))
	const big = new cv.Mat()
	// cv.resize(downscaled, big, cv.Size(), factor, factor, cv.INTER_NEAREST);
	cv.resize(downscaled, big, new cv.Size(0, 0), factor, factor, cv.INTER_NEAREST);
	console.log(factor, big.size());
	cv.imshow("canvasOutput", big);

	src.delete();
	gray.delete();
	downscaled.delete();
	big.delete();
}

const spinner = document.getElementById("loadcat");

const yourFunction = async () => {
  await delay(3000);
  console.log("Waited 3s");
};

document.getElementById("fileInput").addEventListener("change", (e) => {
	spinner.style.display = "block";
	const file = e.target.files[0];
	if (!file) return;
	const img = new Image();
	img.onload = () => {
		detectPixelArt(img).then(
		// yourFunction().then(
			function(value) { spinner.style.display = "none"; },
			function(error) { spinner.style.display = "none"; }
		);
	}
	img.src = URL.createObjectURL(file);
});