import cv2
import time
from collections import deque
import numpy as np
import math
import matplotlib.pyplot as plt

actual_diameter = 0.0684
pixels_per_metre = 650.6

gravity_data = []

motion_started = False
motion_finished = False

previous_motion_sample = None
low_speed_start = None
low_speed_data_index = None
last_motion_detection_time = None

motion_start_threshold = 30
motion_stop_threshold = 15
stop_duration = 0.25
detection_timeout = 0.2

kalman = cv2.KalmanFilter(4, 2)
kalman.measurementMatrix = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0]
], np.float32)

kalman.transitionMatrix = np.eye(4, dtype=np.float32)
kalman.processNoiseCov = np.zeros((4, 4), np.float32)
kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 5
kalman.errorCovPost = np.eye(4, dtype=np.float32)
kalman_initialized = False

resolutions = {
    "1": (640, 480),   #480p (SD)
    "2": (1280, 720),  #720p (HD)
    "3": (1920, 1080), #1080p (FHD)
    "4": (3840, 2160), #4K (UHD)
}

print("Choose a webcam resolution:")
print("1: 480p  (640 x 480)")
print("2: 720p  (1280 x 720)")
print("3: 1080p (1920 x 1080)")
print("4: 4K (3840 x 2160)")

choice = input("Enter 1, 2, 3 or 4: ").strip()
target_width, target_height = resolutions.get(choice, (640, 480))

webcam = cv2.VideoCapture(0)
webcam.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)

if not webcam.isOpened():
    print("Error: Could not open webcam.")
    exit()

actual_w = int(webcam.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(webcam.get(cv2.CAP_PROP_FRAME_HEIGHT))
if (actual_w, actual_h) != (target_width, target_height):
    print(f"Warning: Requested {target_width}x{target_height}, got {actual_w}x{actual_h}")

frame_times = deque(maxlen=10)
fps = 0
verified_actual = False

# CHANGE THE VALUES OF HSV ACCORDINGLY, H is max 179, S and V are max 255
lower_hsv = np.array([0, 139, 141])
upper_hsv = np.array([179, 255, 255])

detection_history = deque(maxlen=3)
trajectory_data = []

w_c = 0.5        #Weight for circularity score
w_d = 0.5        #Weight for distance score
lambda_d = 200.0 #Distance scale in pixels
max_detection_gap = 0.5
min_candidate_score = 0.5

prev_centroid = None
prev_centroid_time = None
prev_valid = False
last_valid_pos = None
vx = 0.0
vy = 0.0
ax = 0.0
ay = 0.0
prediction_errors = []
linear_errors = []
quadratic_errors = []
kalman_prediction_errors = []
previous_frame_time = None

actual_diameter = 0.0684
pixels_per_metre = 650.6

while webcam.isOpened():
    ret, frame = webcam.read()
    if not ret:
        break

    current_frame_time = time.perf_counter()

    if previous_frame_time is None:
        dt = 1 / 30
    else:
        dt = current_frame_time - previous_frame_time

    previous_frame_time = current_frame_time
    kalman.transitionMatrix = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], np.float32)
    acceleration_std = 950
    q = acceleration_std ** 2

    dt2 = dt ** 2
    dt3 = dt ** 3
    dt4 = dt ** 4

    kalman.processNoiseCov = q * np.array([
        [dt4/4, 0,      dt3/2, 0     ],
        [0,     dt4/4,  0,     dt3/2 ],
        [dt3/2, 0,      dt2,   0     ],
        [0,     dt3/2,  0,     dt2   ]
], np.float32)
    kalman_prediction = None

    if kalman_initialized:
        prediction = kalman.predict()

        kalman_prediction = (
            float(prediction[0, 0]),
            float(prediction[1, 0])
        )       
    frame_times.append(current_frame_time)
    if len(frame_times) > 1:
        fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])

    height, width, channels = frame.shape
    if not verified_actual:
        print(f"Verified actual frame shape: {width}x{height} ({channels} channels)")
        verified_actual = True

    info_text = f"W: {width} | H: {height} | Channels: {channels} | FPS: {int(fps)}"
    cv2.putText(
        frame, info_text, (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 0), 2
    )

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    valid_contours = [c for c in contours if cv2.contourArea(c) >= 500]
    detected = False
    contour_data = []

    for contour in valid_contours:
        c_area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = (4 * math.pi * c_area) / (perimeter ** 2) if perimeter > 0 else 0

        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]


            contour_data.append({
                "contour": contour,
                "area": c_area,
                "circularity": circularity,
                "centroid": (cx, cy),
                "perimeter": perimeter,
            })

            cv2.drawContours(frame, [contour], -1, (255, 0, 255), 1)
            x, y, w, h = cv2.boundingRect(contour)
            cv2.putText(
                frame,
                f"A: {int(c_area)} | C: {circularity:.2f}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                2,
            )

    predicted_pos = None
    linear_predicted_pos = None
    time_since_detection = (
        current_frame_time - detection_history[-1][2]
        if detection_history else 0
    )

    if detection_history and time_since_detection >= max_detection_gap:
        detection_history.clear()
        vx = 0.0
        vy = 0.0
        ax = 0.0
        ay = 0.0

    if len(detection_history) == 3:
        t0 = detection_history[0][2]
        t_vals = np.array([d[2] - t0 for d in detection_history])
        x_vals = np.array([d[0] for d in detection_history])
        y_vals = np.array([d[1] for d in detection_history])

        if t_vals[2] > t_vals[1] > t_vals[0]:
            #LINEAR MODEL
            linear_x = np.polyfit(t_vals, x_vals, 1)
            linear_y = np.polyfit(t_vals, y_vals, 1)

            t_next = current_frame_time - t0

            linear_pred_x = np.polyval(linear_x, t_next)
            linear_pred_y = np.polyval(linear_y, t_next)
            linear_predicted_pos = (linear_pred_x, linear_pred_y)

            a, b, c = np.polyfit(t_vals, x_vals, 2)
            d_coef, e, f = np.polyfit(t_vals, y_vals, 2)

            t_next = current_frame_time - t0
            pred_x = a * (t_next ** 2) + b * t_next + c
            pred_y = d_coef * (t_next ** 2) + e * t_next + f
            predicted_pos = (pred_x, pred_y)

            #Velocity and acceleration
            vx = 2 * a * t_next + b
            vy = 2 * d_coef * t_next + e
            ax = 2 * a
            ay = 2 * d_coef

            cv2.circle(frame, (int(pred_x), int(pred_y)), 6, (255, 255, 0), 2)

            cv2.putText(
                frame,
                "Quadratic",
                (int(pred_x) + 8, int(pred_y) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                2,
            )


    #Selecting the most plausible contoru
    if contour_data:
        for item in contour_data:
            sc = min(item["circularity"], 1.0)

            if predicted_pos is not None:
                dist = math.hypot(
                    item["centroid"][0] - predicted_pos[0],
                    item["centroid"][1] - predicted_pos[1],
                )
                sd = math.exp(-dist / lambda_d)
                item["score"] = (w_c * sc) + (w_d * sd)
            else:
                item["score"] = sc

        selected_candidate = max(
            contour_data,
            key=lambda item: item["score"]
        )

        if selected_candidate["score"] >= min_candidate_score:
            largest_contour = selected_candidate["contour"]
            cx, cy = selected_candidate["centroid"]
            area = selected_candidate["area"]
            detected = True

            x_metres = cx / pixels_per_metre
            y_metres = cy / pixels_per_metre

            (center_x, center_y), radius = cv2.minEnclosingCircle(largest_contour)

            ball_diameter_pixels = radius * 2
            measurement = np.array([
                [np.float32(cx)],
                [np.float32(cy)]
            ])

            if not kalman_initialized:
                kalman.statePost = np.array([
                    [np.float32(cx)],
                    [np.float32(cy)],
                    [0],
                    [0]
                ], np.float32)

                kalman_initialized = True

            else:
                kalman.correct(measurement)

            corrected = kalman.statePost

            kalman_position = (
                float(corrected[0, 0]),
                float(corrected[1, 0])
            )
            cv2.circle(
                frame,
                (int(kalman_position[0]), int(kalman_position[1])),
                10,
                (0, 255, 255),
                -1
            )

            cv2.putText(
                frame,
                "Kalman Corrected",
                (int(kalman_position[0]) + 12,
                 int(kalman_position[1]) + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2
            )

            correction_error = math.hypot(
                cx - kalman_position[0],
                cy - kalman_position[1]
            )

            #Compare all three models
            if (
                kalman_prediction is not None
                and linear_predicted_pos is not None
                and predicted_pos is not None
            ):
                prediction_error = math.hypot(
                    cx - kalman_prediction[0],
                    cy - kalman_prediction[1]
                )
                kalman_prediction_errors.append(prediction_error)

                linear_error = math.hypot(
                    cx - linear_predicted_pos[0],
                    cy - linear_predicted_pos[1]
                )
                linear_errors.append(linear_error)

                quadratic_error = math.hypot(
                    cx - predicted_pos[0],
                    cy - predicted_pos[1]
                )
                quadratic_errors.append(quadratic_error)

            detection_history.append((cx, cy, current_frame_time))
            trajectory_data.append((current_frame_time, cx, cy))

            current_sample = (current_frame_time, cx, cy)

            if not motion_finished:

                if previous_motion_sample is not None:

                    previous_time, previous_x, previous_y = previous_motion_sample

                    sample_dt = current_frame_time - previous_time

                    if sample_dt > 0:
                        speed = math.hypot(
                            cx - previous_x,
                            cy - previous_y
                        ) / sample_dt

                        print(f"Speed: {speed:.1f} px/s | Gravity samples: {len(gravity_data)}")

                        vertical_speed = (cy - previous_y) / sample_dt

                        if not motion_started and vertical_speed >= motion_start_threshold:

                            motion_started = True

                            gravity_data.append(previous_motion_sample)
                            gravity_data.append(current_sample)

                            print("Gravity measurement started.")

                        elif motion_started:

                            if speed <= motion_stop_threshold:

                                if low_speed_start is None:
                                    low_speed_start = current_frame_time
                                    low_speed_data_index = len(gravity_data)

                                gravity_data.append(current_sample)

                                if current_frame_time - low_speed_start >= stop_duration:

                                    del gravity_data[low_speed_data_index:]

                                    motion_started = False
                                    motion_finished = True

                                    print("Gravity measurement finished: ball stopped.")

                            else:
                                gravity_data.append(current_sample)
                                low_speed_start = None
                                low_speed_data_index = None

                previous_motion_sample = current_sample

            last_motion_detection_time = current_frame_time
            cv2.drawContours(frame, [largest_contour], -1, (0, 255, 0), 2)
            cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)

            cv2.putText(
                frame,
                f"({int(cx)}, {int(cy)}) | S: {selected_candidate['score']:.2f}",
                (int(cx) + 10, int(cy)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

            if len(detection_history) < 3 and prev_valid and prev_centroid is not None:
                dt = current_frame_time - prev_centroid_time
                if dt > 0:
                    vx = (cx - prev_centroid[0]) / dt
                    vy = (cy - prev_centroid[1]) / dt

            cv2.putText(
                frame,
                f"Vx: {vx:.1f} | Vy: {vy:.1f} px/s | Ax: {ax:.1f} | Ay: {ay:.1f}",
                (10, 65),
                cv2.FONT_HERSHEY_DUPLEX,
                0.65,
                (255, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"Ball diameter: {ball_diameter_pixels:.1f} px",
                (10, 195),
                cv2.FONT_HERSHEY_DUPLEX,
                0.65,
                (0, 255, 255),
                2
            )
            
            if linear_errors:
                mean_linear = np.mean(linear_errors)
                mean_quadratic = np.mean(quadratic_errors)
                mean_kalman = np.mean(kalman_prediction_errors)

                cv2.putText(
                    frame, f"Linear: {mean_linear:.2f}px",
                    (10, 100), cv2.FONT_HERSHEY_DUPLEX,
                    0.6, (255, 255, 0), 2
                )

                cv2.putText(
                    frame, f"Quadratic: {mean_quadratic:.2f}px",
                    (10, 130), cv2.FONT_HERSHEY_DUPLEX,
                    0.6, (255, 255, 0), 2
                )

                cv2.putText(
                    frame, f"Kalman: {mean_kalman:.2f}px",
                    (10, 160), cv2.FONT_HERSHEY_DUPLEX,
                    0.6, (255, 255, 0), 2
                )
            prev_centroid = (cx, cy)
            prev_centroid_time = current_frame_time
            last_valid_pos = (cx, cy)
            prev_valid = True
    if kalman_prediction is not None:
        kx, ky = kalman_prediction

        cv2.circle(
            frame,
            (int(kx), int(ky)),
            8,
            (255, 0, 255),
            2
        )

        cv2.putText(
            frame,
            "Kalman Pred",
            (int(kx) + 8, int(ky) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 255),
            2
        )
    if not detected:
        prev_valid = False
        if (
            motion_started
            and last_motion_detection_time is not None
            and current_frame_time - last_motion_detection_time >= detection_timeout
        ):
            motion_started = False
            motion_finished = True
            print("Gravity measurement finished: ball lost.")
        cv2.putText(
            frame,
            "BALL NOT DETECTED",
            (10, 65),
            cv2.FONT_HERSHEY_DUPLEX,
            0.7,
            (0, 0, 255),
            2,
        )
        if last_valid_pos is not None:
            cv2.circle(
                frame,
                (int(last_valid_pos[0]), int(last_valid_pos[1])),
                5,
                (0, 165, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Last Pos: ({int(last_valid_pos[0])}, {int(last_valid_pos[1])})",
                (10, 95),
                cv2.FONT_HERSHEY_DUPLEX,
                0.6,
                (0, 165, 255),
                2,
            )

    cv2.imshow("Mask", mask)
    cv2.imshow("Webcam", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        if trajectory_data:
            data = np.array(trajectory_data, dtype=float)

            elapsed_time = data[:, 0] - data[0, 0]

            output_data = np.column_stack((
                elapsed_time,
                data[:, 1],
                data[:, 2]
            ))

            np.savetxt(
                "trajectory.csv",
                output_data,
                delimiter=",",
                header="Time (s),X (pixels),Y (pixels)",
                comments="",
                fmt="%.6f"
            )

            time_data = elapsed_time
            x_data = data[:, 1]
            y_data = data[:, 2]

            x_metres = (x_data - x_data[0]) / pixels_per_metre
            y_metres = (y_data[0] - y_data) / pixels_per_metre

            dt = np.diff(time_data)

            vx_data = np.diff(x_metres) / dt
            vy_data = np.diff(y_metres) / dt

            velocity_time = (time_data[:-1] + time_data[1:]) / 2

            ax_data = np.diff(vx_data) / np.diff(velocity_time)
            ay_data = np.diff(vy_data) / np.diff(velocity_time)

            acceleration_time = (
                velocity_time[:-1] + velocity_time[1:]
            ) / 2

            acceleration_time = (
                velocity_time[:-1] + velocity_time[1:]
            ) / 2

            # Graph 1: Horizontal position vs time
            plt.figure(figsize=(10, 5))
            plt.plot(time_data, x_metres)
            plt.xlabel("Time (s)")
            plt.ylabel("Horizontal position (pixels)")
            plt.title("Horizontal Position vs Time")
            plt.grid(True)

            # Graph 2: Vertical position vs time
            plt.figure(figsize=(10, 5))
            plt.plot(time_data, y_metres)
            plt.xlabel("Time (s)")
            plt.ylabel("Vertical position (pixels)")
            plt.title("Vertical Position vs Time")
            plt.grid(True)

            # Graph 3: 2D ball trajectory
            plt.figure(figsize=(8, 6))
            plt.plot(x_metres, y_metres)
            plt.xlabel("Horizontal position (pixels)")
            plt.ylabel("Vertical position (pixels)")
            plt.title("Ball Trajectory")
            plt.axis("equal")
            plt.grid(True)

            # Graph 4: Horizontal and vertical velocity
            plt.figure(figsize=(10, 5))
            plt.plot(velocity_time, vx_data, label="Horizontal velocity")
            plt.plot(velocity_time, vy_data, label="Vertical velocity")
            plt.xlabel("Time (s)")
            plt.ylabel("Velocity (pixels/s)")
            plt.title("Velocity vs Time")
            plt.legend()
            plt.grid(True)

            # Graph 5: Horizontal and vertical acceleration
            plt.figure(figsize=(10, 5))
            plt.plot(acceleration_time, ax_data, label="Horizontal acceleration")
            plt.plot(acceleration_time, ay_data, label="Vertical acceleration")
            plt.xlabel("Time (s)")
            plt.ylabel("Acceleration (pixels/s²)")
            plt.title("Acceleration vs Time")
            plt.legend()
            plt.grid(True)

            #Calculating gravitational acceleration
            if len(gravity_data) >= 3:

                gravity_array = np.array(gravity_data, dtype=float)

                gravity_time = gravity_array[:, 0] - gravity_array[0, 0]

                gravity_y = (
                    gravity_array[0, 2] - gravity_array[:, 2]
                ) / pixels_per_metre
                print("Gravity sample count:", len(gravity_data))
                print("Gravity duration:", gravity_time[-1], "seconds")
                print("Vertical displacement:", gravity_y[-1], "metres")

                print("Gravity sample count:", len(gravity_data))
                print("Gravity duration:", gravity_time[-1], "seconds")
                print("Vertical displacement:", gravity_y[-1], "metres")
                quadratic_coefficients = np.polyfit(
                    gravity_time, gravity_y, 2
                )
                print("Gravity samples:", len(gravity_time))
                print("Duration:", gravity_time[-1])
                print("Vertical displacement:", gravity_y[-1])
                print("Vertical positions:", gravity_y)

                a, b, c = quadratic_coefficients

                experimental_g = 2 * a

                fitted_y = np.polyval(
                    quadratic_coefficients, gravity_time
                )

                print("Vertical motion model:")
                print(f"y(t) = {a:.4f}t² + {b:.4f}t + {c:.4f}")

                print(
                    f"Experimental gravitational acceleration: "
                    f"{experimental_g:.4f} m/s²"
                )

            else:
                print("Not enough automatically recorded motion data.")
            
            
            print("Vertical motion model:")
            print(f"y(t) = {a:.4f}t² + {b:.4f}t + {c:.4f}")

            print(f"Experimental gravitational acceleration: {experimental_g:.4f} m/s²")

            # Graph 6: Experimental data vs quadratic model
            plt.figure(figsize=(10, 5))
            plt.scatter(gravity_time, gravity_y, label="Measured positions")
            plt.plot(gravity_time, fitted_y, label="Quadratic model")
            plt.xlabel("Time (s)")
            plt.ylabel("Vertical position (m)")
            plt.title("Vertical Motion: Experimental vs Theoretical Model")
            plt.legend()
            plt.grid(True)

            #Graph 7: Automatically selected motion segment
            plt.figure(figsize=(10, 5))
            plt.plot(gravity_time, gravity_y, marker="o")
            plt.xlabel("Time (s)")
            plt.ylabel("Vertical displacement (m)")
            plt.title("Automatically Detected Motion Segment")
            plt.grid(True)

            plt.show()

            print("Trajectory saved to trajectory.csv")
        else:
            print("No trajectory data to save.")

    if key == ord("r"):
        linear_errors.clear()
        quadratic_errors.clear()
        kalman_prediction_errors.clear()
        previous_frame_time = None
        frame_times.clear()
        fps = 0

        detection_history.clear()
        kalman_initialized = False
        kalman.statePost = np.zeros((4, 1), np.float32)
        kalman.statePre = np.zeros((4, 1), np.float32)
        kalman.errorCovPost = np.eye(4, dtype=np.float32)
        trajectory_data.clear()

        vx = 0.0
        vy = 0.0
        ax = 0.0
        ay = 0.0

        prev_centroid = None
        prev_centroid_time = None
        prev_valid = False
        last_valid_pos = None

        gravity_data.clear()

        motion_started = False
        motion_finished = False

        previous_motion_sample = None
        low_speed_start = None
        low_speed_data_index = None
        last_motion_detection_time = None

        print("Experiment has been reset.")

    if key == ord("q"):
        break

webcam.release()
cv2.destroyAllWindows()
