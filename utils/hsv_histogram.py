import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
image = cv2.imread('assets/table_with_balls.png')
hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv_image)

# Compute histograms to find peaks
h_hist = cv2.calcHist([h], [0], None, [180], [0, 180])
s_hist = cv2.calcHist([s], [0], None, [256], [0, 256])
v_hist = cv2.calcHist([v], [0], None, [256], [0, 256])

h_peak = np.argmax(h_hist)
s_peak = np.argmax(s_hist)
v_peak = np.argmax(v_hist)

print(f"HSV peaks: {h_peak}, {s_peak}, {v_peak}")

# Define margin ranges to test
h_margins = range(5, 20, 5)
s_margins = range(20, 80, 20)
v_margins = range(20, 80, 20)

# Store results
results = []

for hm in h_margins:
    for sm in s_margins:
        for vm in v_margins:
            lower = np.array([max(h_peak - hm, 0), max(s_peak - sm, 0), max(v_peak - vm, 0)])
            upper = np.array([min(h_peak + hm, 179), min(s_peak + sm, 255), min(v_peak + vm, 255)])

            mask = cv2.inRange(hsv_image, lower, upper)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            largest_contour = max(contours, key=cv2.contourArea) if contours else None

            area = cv2.contourArea(largest_contour) if largest_contour is not None else 0

            results.append({
                'h_margin': hm,
                's_margin': sm,
                'v_margin': vm,
                'area': area,
                'contour': largest_contour
            })

# Sort results by contour area descending
results = sorted(results, key=lambda x: x['area'], reverse=True)

# Plot all in one figure
top_n = min(9, len(results))  # plot max 9 images
cols = 3
rows = (top_n + cols - 1) // cols

plt.figure(figsize=(15, 5 * rows))

for i in range(top_n):
    res = results[i]

    lower = np.array([max(h_peak - res['h_margin'], 0), max(s_peak - res['s_margin'], 0), max(v_peak - res['v_margin'], 0)])
    upper = np.array([min(h_peak + res['h_margin'], 179), min(s_peak + res['s_margin'], 255), min(v_peak + res['v_margin'], 255)])

    mask = cv2.inRange(hsv_image, lower, upper)
    result_image = image.copy()

    if res['contour'] is not None:
        cv2.drawContours(result_image, [res['contour']], -1, (0, 255, 0), 3)

    plt.subplot(rows, cols, i+1)
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.title(f"H:{res['h_margin']} S:{res['s_margin']} V:{res['v_margin']} Area:{int(res['area'])}")
    plt.axis('off')

plt.tight_layout()
plt.show()
