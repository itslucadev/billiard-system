import itertools

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

# --- Example data (shortened version can be pasted) ---
frames = [
    [
        {
            "tracker_id": 3,
            "xyxy": [
                3000.079345703125,
                584.2618408203125,
                3085.82177734375,
                670.0043334960938,
            ],
            "center": [3042.95068359375, 627.133056640625],
            "radius": 43.0,
        },
        {
            "tracker_id": 2,
            "xyxy": [
                797.7841186523438,
                780.3935546875,
                884.202392578125,
                866.8118286132812,
            ],
            "center": [840.9932861328125, 823.6026611328125],
            "radius": 44.0,
        },
        {
            "tracker_id": 1,
            "xyxy": [
                3142.987548828125,
                790.9825439453125,
                3232.987548828125,
                880.9825439453125,
            ],
            "center": [3187.987548828125, 835.9825439453125],
            "radius": 45.0,
        },
    ],
    [
        {
            "tracker_id": 3,
            "xyxy": [
                3015.44677734375,
                598.5689086914062,
                3101.82177734375,
                684.94384765625,
            ],
            "center": [3058.63427734375, 641.75634765625],
            "radius": 44.0,
        },
        {
            "tracker_id": 2,
            "xyxy": [
                799.2816772460938,
                780.23486328125,
                883.9890747070312,
                864.9422607421875,
            ],
            "center": [841.6353759765625, 822.5885620117188],
            "radius": 40.0,
        },
        {
            "tracker_id": 1,
            "xyxy": [3142.3671875, 791.636962890625, 3232.3671875, 881.636962890625],
            "center": [3187.3671875, 836.636962890625],
            "radius": 45.0,
        },
    ],
    [
        {
            "tracker_id": 3,
            "xyxy": [
                3030.594970703125,
                613.342041015625,
                3117.42724609375,
                700.1742553710938,
            ],
            "center": [3074.01123046875, 656.7581787109375],
            "radius": 44.0,
        },
        {
            "tracker_id": 2,
            "xyxy": [798.40625, 780.034423828125, 884.0471801757812, 865.6754150390625],
            "center": [841.2266845703125, 822.8549194335938],
            "radius": 44.0,
        },
        {
            "tracker_id": 1,
            "xyxy": [
                3142.13037109375,
                791.2324829101562,
                3232.13037109375,
                881.2324829101562,
            ],
            "center": [3187.13037109375, 836.2324829101562],
            "radius": 45.0,
        },
    ],
    [
        {
            "tracker_id": 3,
            "xyxy": [
                3045.67724609375,
                627.0029907226562,
                3132.841064453125,
                714.1669311523438,
            ],
            "center": [3089.25927734375, 670.5849609375],
            "radius": 44.0,
        },
        {
            "tracker_id": 2,
            "xyxy": [
                797.9136962890625,
                779.7980346679688,
                884.2294311523438,
                866.11376953125,
            ],
            "center": [841.071533203125, 822.9559326171875],
            "radius": 44.0,
        },
        {
            "tracker_id": 1,
            "xyxy": [
                3142.04052734375,
                791.7313842773438,
                3232.04052734375,
                881.7313842773438,
            ],
            "center": [3187.04052734375, 836.7313842773438],
            "radius": 45.0,
        },
    ],
    [
        {
            "tracker_id": 3,
            "xyxy": [
                3060.745361328125,
                641.5588989257812,
                3148.150390625,
                728.9638671875,
            ],
            "center": [3104.44775390625, 685.2613525390625],
            "radius": 44.0,
        },
        {
            "tracker_id": 2,
            "xyxy": [
                797.6111450195312,
                779.5911865234375,
                884.4158325195312,
                866.3958740234375,
            ],
            "center": [841.0134887695312, 822.9935302734375],
            "radius": 44.0,
        },
        {
            "tracker_id": 1,
            "xyxy": [
                3142.0068359375,
                791.9203491210938,
                3232.0068359375,
                881.9203491210938,
            ],
            "center": [3187.0068359375, 836.9203491210938],
            "radius": 45.0,
        },
    ],
    [
        {
            "tracker_id": 3,
            "xyxy": [
                3075.438232421875,
                656.0848388671875,
                3162.4658203125,
                743.1123657226562,
            ],
            "center": [3118.9521484375, 699.5986328125],
            "radius": 43.0,
        },
        {
            "tracker_id": 2,
            "xyxy": [
                797.4127807617188,
                780.0802001953125,
                884.5723266601562,
                867.23974609375,
            ],
            "center": [840.9925537109375, 823.6599731445312],
            "radius": 44.0,
        },
        {
            "tracker_id": 1,
            "xyxy": [
                3141.994873046875,
                791.337646484375,
                3231.994873046875,
                881.337646484375,
            ],
            "center": [3186.994873046875, 836.337646484375],
            "radius": 45.0,
        },
    ],
    [
        {
            "tracker_id": 3,
            "xyxy": [
                3090.842041015625,
                670.1455078125,
                3178.1474609375,
                757.4509887695312,
            ],
            "center": [3134.49462890625, 713.7982177734375],
            "radius": 44.0,
        },
        {
            "tracker_id": 2,
            "xyxy": [
                797.2770385742188,
                780.2025756835938,
                884.6943969726562,
                867.6199340820312,
            ],
            "center": [840.9857177734375, 823.9112548828125],
            "radius": 44.0,
        },
        {
            "tracker_id": 1,
            "xyxy": [
                3142.643798828125,
                791.1155395507812,
                3232.643798828125,
                881.1155395507812,
            ],
            "center": [3187.643798828125, 836.1155395507812],
            "radius": 45.0,
        },
    ],
    [
        {
            "tracker_id": 3,
            "xyxy": [
                3106.017822265625,
                684.1845703125,
                3193.525634765625,
                771.6921997070312,
            ],
            "center": [3149.771728515625, 727.9383544921875],
            "radius": 44.0,
        },
        {
            "tracker_id": 2,
            "xyxy": [
                797.1818237304688,
                779.54833984375,
                884.7865600585938,
                867.153076171875,
            ],
            "center": [840.9841918945312, 823.3507080078125],
            "radius": 44.0,
        },
        {
            "tracker_id": 1,
            "xyxy": [
                3142.237060546875,
                791.6846313476562,
                3232.237060546875,
                881.6846313476562,
            ],
            "center": [3187.237060546875, 836.6846313476562],
            "radius": 45.0,
        },
    ],
    [
        {
            "tracker_id": 3,
            "xyxy": [3121.11279296875, 698.22216796875, 3208.767578125, 785.876953125],
            "center": [3164.940185546875, 742.049560546875],
            "radius": 44.0,
        },
        {
            "tracker_id": 2,
            "xyxy": [
                797.1140747070312,
                779.2650146484375,
                884.8551025390625,
                867.0060424804688,
            ],
            "center": [840.984619140625, 823.135498046875],
            "radius": 44.0,
        },
        {
            "tracker_id": 1,
            "xyxy": [
                3142.08203125,
                791.2477416992188,
                3232.08203125,
                881.2477416992188,
            ],
            "center": [3187.08203125, 836.2477416992188],
            "radius": 45.0,
        },
    ],
    [
        {
            "tracker_id": 3,
            "xyxy": [
                3137.486328125,
                714.875244140625,
                3225.248046875,
                802.6370849609375,
            ],
            "center": [3181.3671875, 758.7561645507812],
            "radius": 44.0,
        },
        {
            "tracker_id": 2,
            "xyxy": [
                798.7924194335938,
                779.5537109375,
                884.4848022460938,
                865.2460327148438,
            ],
            "center": [841.6386108398438, 822.39990234375],
            "radius": 40.0,
        },
        {
            "tracker_id": 1,
            "xyxy": [
                3144.140869140625,
                788.628173828125,
                3232.517822265625,
                877.005126953125,
            ],
            "center": [3188.329345703125, 832.816650390625],
            "radius": 42.0,
        },
    ],
]

# --- Step 1: Group data by tracker_id ---
tracks = {}
for frame in frames:
    for ball in frame:
        tid = ball["tracker_id"]
        if tid not in tracks:
            tracks[tid] = {"centers": [], "radii": []}
        tracks[tid]["centers"].append(ball["center"])
        tracks[tid]["radii"].append(ball["radius"])

# --- Step 2: Detect collisions ---
collisions = []  # list of (frame_idx, id1, id2, collision_point)

for frame_idx, frame in enumerate(frames):
    for ball_a, ball_b in itertools.combinations(frame, 2):
        a = np.array(ball_a["center"])
        b = np.array(ball_b["center"])
        dist = np.linalg.norm(a - b)
        if dist <= (ball_a["radius"] + ball_b["radius"]):
            # Approximate collision point midway between centers
            midpoint = (a + b) / 2
            collisions.append(
                {
                    "frame": frame_idx,
                    "id1": ball_a["tracker_id"],
                    "id2": ball_b["tracker_id"],
                    "point": midpoint,
                }
            )

# --- Step 3: Plot trajectories and capsules ---
fig, ax = plt.subplots(figsize=(10, 6))
colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}

for tid, data in tracks.items():
    centers = np.array(data["centers"])
    radii = np.array(data["radii"])
    color = colors.get(tid, "gray")

    # Draw trajectory line
    ax.plot(centers[:, 0], centers[:, 1], "-", lw=2, color=color, label=f"Ball {tid}")

    # Draw translucent circle for each ball position (the capsule)
    for (cx, cy), r in zip(centers, radii):
        circ = Circle((cx, cy), r, color=color, alpha=0.15)
        ax.add_patch(circ)

# --- Step 4: Plot collisions ---
for col in collisions:
    px, py = col["point"]
    ax.plot(
        px,
        py,
        "ro",
        markersize=8,
        label=f"Collision {col['id1']}–{col['id2']}" if col == collisions[0] else "",
    )

# --- Step 5: Style plot ---
ax.set_aspect("equal", "datalim")
ax.set_title("Ball Trajectories with Capsules & Collision Detection")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.legend()
plt.gca().invert_yaxis()  # matches image coordinates
plt.show()

# Print collision summary
if collisions:
    print("Detected collisions:")
    for c in collisions:
        print(
            f" Frame {c['frame']}: Ball {c['id1']} and Ball {c['id2']} at point {c['point']}"
        )
else:
    print("No collisions detected.")
