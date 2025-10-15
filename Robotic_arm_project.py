import socket
import threading
import time
import cv2
import mediapipe as mp
import numpy as np
import json
import sys
from collections import deque
import queue

# --- Robot Configuration ---
ROBOT_CONTROL_ADDRESS = ("127.0.0.1", 3920)
CRI_ALIVEJOG = "CRISTART 1000 ALIVEJOG 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 CRIEND"
COMPLETE_MARKER = "EXECEND"

# --- Hand Gesture Configuration ---
INCREMENT_STEP = -40.0  # Degrees per gesture
MAX_JOINT_ANGLES = [180, 180, 180, 180, 180, 180]
MIN_JOINT_ANGLES = [-180, -180, -180, -180, -180, -180]

# --- Global State Variables ---
target_joint_angles = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
current_joint_angles = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
gesture_active = True
robot_connected = False
last_finger_states = [0, 0, 0, 0, 0]
movement_lock = threading.Lock()
frame_queue = queue.Queue(maxsize=2)
command_sent = False  # Track if command was sent


# Command ID Management
class CommandID:
    def __init__(self, start_id=1000):
        self.__id = start_id
        self.lock = threading.Lock()

    def get_id(self):
        with self.lock:
            if self.__id >= 9999:
                self.__id = 1
            else:
                self.__id += 1
            return self.__id


command_id = CommandID()

# --- Socket Setup ---
sock = None


# --- Hand Gesture Detection ---
class HandGestureController:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils

    def get_finger_states(self, landmarks):
        """Detect if fingers are up (1) or down (0)"""
        finger_tips = [4, 8, 12, 16, 20]
        finger_states = []

        # Thumb
        if landmarks[finger_tips[0]].x > landmarks[finger_tips[0] - 1].x:
            finger_states.append(1)
        else:
            finger_states.append(0)

        # Other fingers
        for i in range(1, 5):
            if landmarks[finger_tips[i]].y < landmarks[finger_tips[i] - 2].y:
                finger_states.append(1)
            else:
                finger_states.append(0)

        return finger_states

    def process_frame(self, frame):
        """Process camera frame and return finger states"""
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            finger_states = [0, 0, 0, 0, 0]

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    finger_states = self.get_finger_states(hand_landmarks.landmark)

            return frame, finger_states
        except Exception as e:
            print(f"ERROR in process_frame: {e}")
            return frame, [0, 0, 0, 0, 0]


# --- Camera Thread ---
def camera_capture_thread():
    """Separate thread for camera capture"""
    global gesture_active

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    while gesture_active:
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            try:
                if frame_queue.full():
                    frame_queue.get_nowait()  # Remove old frame
                frame_queue.put(frame, timeout=0.1)
            except queue.Full:
                pass
        time.sleep(0.01)

    cap.release()


# --- Improved Gesture Processing ---
def process_gestures_correctly(current_finger_states):
    """Correct gesture processing with proper increment/decrement logic"""
    global target_joint_angles, last_finger_states, command_sent

    movement_occurred = False

    with movement_lock:
        # Check for finger state changes (edge detection)
        for i in range(5):
            # Finger just went UP (0 -> 1)
            if current_finger_states[i] == 1 and last_finger_states[i] == 0:
                if i < 5:  # Fingers 0-4 control joints 1-5
                    # INCREMENT this joint
                    new_angle = current_joint_angles[i] + INCREMENT_STEP
                    if MIN_JOINT_ANGLES[i] <= new_angle <= MAX_JOINT_ANGLES[i]:
                        target_joint_angles[i] = new_angle
                        movement_occurred = True
                        print(f"Joint {i + 1} INCREMENTED to {new_angle:.1f}°")

            # Finger just went DOWN (1 -> 0)
            elif current_finger_states[i] == 0 and last_finger_states[i] == 1:
                if i < 5:  # Fingers 0-4 control joints 1-5
                    # DECREMENT this joint
                    new_angle = current_joint_angles[i] - INCREMENT_STEP
                    if MIN_JOINT_ANGLES[i] <= new_angle <= MAX_JOINT_ANGLES[i]:
                        target_joint_angles[i] = new_angle
                        movement_occurred = True
                        print(f"Joint {i + 1} DECREMENTED to {new_angle:.1f}°")

        # Special handling for joint 6 (Index + Pinky)
        index_pinky_current = current_finger_states[1] == 1 and current_finger_states[4] == 1
        index_pinky_previous = last_finger_states[1] == 1 and last_finger_states[4] == 1

        # Combination just activated
        if index_pinky_current and not index_pinky_previous:
            new_angle = current_joint_angles[5] + INCREMENT_STEP
            if MIN_JOINT_ANGLES[5] <= new_angle <= MAX_JOINT_ANGLES[5]:
                target_joint_angles[5] = new_angle
                movement_occurred = True
                print(f"Joint 6 INCREMENTED to {new_angle:.1f}°")

        # Combination just deactivated
        elif not index_pinky_current and index_pinky_previous:
            new_angle = current_joint_angles[5] - INCREMENT_STEP
            if MIN_JOINT_ANGLES[5] <= new_angle <= MAX_JOINT_ANGLES[5]:
                target_joint_angles[5] = new_angle
                movement_occurred = True
                print(f"Joint 6 DECREMENTED to {new_angle:.1f}°")

        # For fingers that stay in same state, maintain current robot position
        for i in range(6):
            if not movement_occurred:
                target_joint_angles[i] = current_joint_angles[i]

        last_finger_states = current_finger_states.copy()

    return movement_occurred


# --- Gesture Processing Thread ---
def gesture_processing_thread():
    """Process gestures with proper timing"""
    global gesture_active, command_sent

    hand_controller = HandGestureController()
    last_processing_time = 0
    processing_interval = 0.1  # 10Hz processing - slower for better control

    while gesture_active:
        current_time = time.time()

        if current_time - last_processing_time >= processing_interval:
            try:
                frame = frame_queue.get(timeout=0.1)
                _, finger_states = hand_controller.process_frame(frame)

                # Process gestures
                movement_occurred = process_gestures_correctly(finger_states)

                if movement_occurred:
                    command_sent = False  # Reset flag to allow new command

                # Put frame back for display
                if frame_queue.full():
                    frame_queue.get_nowait()
                frame_queue.put(frame, timeout=0.1)

            except queue.Empty:
                pass

            last_processing_time = current_time

        time.sleep(0.01)


# --- Robot Command Thread ---
def robot_command_thread():
    """Send commands only when needed"""
    global robot_connected, target_joint_angles, current_joint_angles, command_sent

    last_command_time = 0
    min_command_interval = 0.2  # Send commands max 5Hz to avoid flooding

    while gesture_active and robot_connected:
        current_time = time.time()

        # Only send if enough time has passed and we have a new command
        if (current_time - last_command_time >= min_command_interval and
                not command_sent):

            with movement_lock:
                # Check if target angles are different from current
                angles_different = False
                for i in range(6):
                    if abs(target_joint_angles[i] - current_joint_angles[i]) > 0.1:
                        angles_different = True
                        break

                if angles_different:
                    # Send command to robot
                    if send_joint_command_safe(target_joint_angles):
                        current_joint_angles = target_joint_angles.copy()
                        command_sent = True  # Mark command as sent
                        last_command_time = current_time
                        print(f"Sent command: Joints {[f'{a:.1f}°' for a in target_joint_angles]}")

        time.sleep(0.05)  # Check 20 times per second


def send_joint_command_safe(angles):
    """Send joint command with safety checks"""
    global robot_connected

    if not robot_connected:
        return False

    # Validate angles are within limits before sending
    for i, angle in enumerate(angles):
        if angle < MIN_JOINT_ANGLES[i] or angle > MAX_JOINT_ANGLES[i]:
            print(f"WARNING: Joint {i + 1} angle {angle} out of range!")
            return False

    try:
        cmd = f"CRISTART {command_id.get_id()} CMD Move Joint {angles[0]:.1f} {angles[1]:.1f} {angles[2]:.1f} {angles[3]:.1f} {angles[4]:.1f} {angles[5]:.1f} 0.0 0.0 0.0 100.0 CRIEND"
        sock.sendall(cmd.encode() + b"\n")
        return True
    except Exception as e:
        print(f"ERROR sending command: {e}")
        robot_connected = False
        return False


# --- Display Thread ---
def display_thread():
    """Display thread with status information"""
    global gesture_active, target_joint_angles, current_joint_angles

    hand_controller = HandGestureController()

    while gesture_active:
        try:
            frame = frame_queue.get(timeout=0.2)

            # Process for display only
            frame, finger_states = hand_controller.process_frame(frame)

            # Add status information
            status_color = (0, 255, 0) if robot_connected else (0, 0, 255)
            status_text = "ROBOT CONNECTED" if robot_connected else "ROBOT DISCONNECTED"
            cv2.putText(frame, status_text, (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

            # Display finger states
            y_offset = 30
            finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
            for i, state in enumerate(finger_states):
                color = (0, 255, 0) if state else (0, 0, 255)
                cv2.putText(frame, f"{finger_names[i]}: {'UP' if state else 'DOWN'}",
                            (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y_offset += 25

            # Display joint information
            y_offset = 180
            cv2.putText(frame, "TARGET Joint Angles:", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            y_offset += 25

            with movement_lock:
                for i, angle in enumerate(target_joint_angles):
                    color = (0, 255, 0) if abs(angle - current_joint_angles[i]) < 0.1 else (0, 165, 255)
                    cv2.putText(frame, f"Joint {i + 1}: {angle:.1f}°", (10, y_offset),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    y_offset += 20

            y_offset += 10
            cv2.putText(frame, "ACTUAL Robot Angles:", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            y_offset += 25

            for i, angle in enumerate(current_joint_angles):
                cv2.putText(frame, f"Joint {i + 1}: {angle:.1f}°", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                y_offset += 20

            # Display control instructions
            cv2.putText(frame, "Controls: Finger UP=Increment, DOWN=Decrement",
                        (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            cv2.imshow('Hand Gesture Robot Control - CORRECTED', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                gesture_active = False
                break
            elif key == ord('r') or key == ord('h'):
                with movement_lock:
                    target_joint_angles = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
                    command_sent = False
                print("Reset to home position")
            elif key == ord(' '):
                print("Emergency stop")
                stop_cmd = f"CRISTART {command_id.get_id()} CMD Move Stop CRIEND"
                send_msg(stop_cmd)

        except queue.Empty:
            pass

    cv2.destroyAllWindows()


# --- Networking Functions ---
def create_socket_connection():
    global sock, robot_connected
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.settimeout(0.1)
        sock.connect(ROBOT_CONTROL_ADDRESS)
        robot_connected = True
        print("Connected to robot!")
        return True
    except Exception as e:
        print(f"Connection error: {e}")
        robot_connected = False
        return False


def read_msg():
    global robot_connected, current_joint_angles
    while robot_connected and sock:
        try:
            sock.settimeout(0.01)
            data = sock.recv(1024)
            if data:
                msg = data.decode()
                if "POSJOINTCURRENT" in msg:
                    parts = msg.split()
                    idx = parts.index("POSJOINTCURRENT")
                    for i in range(6):
                        if idx + i + 1 < len(parts):
                            try:
                                current_joint_angles[i] = float(parts[idx + i + 1])
                            except (ValueError, IndexError):
                                pass
        except socket.timeout:
            continue
        except Exception as e:
            if robot_connected:
                print(f"ERROR read_msg: {e}")
            break


def keep_alive():
    global robot_connected
    while robot_connected and sock:
        try:
            send_msg(CRI_ALIVEJOG, console=False)
            time.sleep(1)
        except Exception as e:
            if robot_connected:
                print(f"Keep alive error: {e}")
            break


def send_msg(msg, interval=0.0, console=True):
    global robot_connected
    if not robot_connected or not sock:
        return False
    try:
        if console:
            print(f"SENDING: {msg}")
        sock.sendall(msg.encode() + b"\n")
        if interval > 0:
            time.sleep(interval)
        return True
    except Exception as e:
        print(f"ERROR send_msg: {e}")
        robot_connected = False
        return False


# --- Robot Initialization ---
def initialize_robot():
    global robot_connected
    if not robot_connected:
        return False

    print("Initializing robot...")
    try:
        enable_cmd = f"CRISTART {command_id.get_id()} CMD Enable CRIEND"
        if not send_msg(enable_cmd):
            return False
        time.sleep(1)

        active_cmd = f"CRISTART {command_id.get_id()} CMD SetActive true CRIEND"
        if not send_msg(active_cmd):
            return False
        time.sleep(1)

        print("Moving to home position...")
        send_joint_command_safe([0.0, 0.0, 90.0, 0.0, 90.0, 0.0])
        time.sleep(2)

        print("Robot initialized successfully!")
        return True
    except Exception as e:
        print(f"Robot initialization error: {e}")
        return False


def cleanup_robot():
    global robot_connected, gesture_active
    print("Shutting down robot connection...")
    gesture_active = False
    time.sleep(0.2)

    if robot_connected and sock:
        try:
            stop_cmd = f"CRISTART {command_id.get_id()} CMD Move Stop CRIEND"
            send_msg(stop_cmd, console=False)
            time.sleep(0.1)
            sock.close()
        except Exception as e:
            print(f"Cleanup error: {e}")
    robot_connected = False


# --- Main ---
def main():
    global robot_connected, gesture_active

    print("=== CORRECTED Hand Gesture Robot Control ===")
    print("Starting system initialization...")

    try:
        if not create_socket_connection():
            print("Failed to connect to robot. Exiting.")
            return

        # Start communication threads
        read_thread = threading.Thread(target=read_msg, daemon=True)
        read_thread.start()

        keep_alive_thread = threading.Thread(target=keep_alive, daemon=True)
        keep_alive_thread.start()

        time.sleep(2)

        if not initialize_robot():
            print("Robot initialization failed. Continuing with gesture control...")


        camera_thread = threading.Thread(target=camera_capture_thread, daemon=True)
        gesture_thread = threading.Thread(target=gesture_processing_thread, daemon=True)
        robot_thread = threading.Thread(target=robot_command_thread, daemon=True)
        display_thread_instance = threading.Thread(target=display_thread, daemon=True)

        camera_thread.start()
        time.sleep(0.5)  # Let camera start first
        gesture_thread.start()
        robot_thread.start()
        display_thread_instance.start()

        print("\n=== CORRECTED CONTROL ACTIVE ===")
        print("Controls:")
        print("- Thumb UP/DOWN: Joint 1 Increment/Decrement")
        print("- Index UP/DOWN: Joint 2 Increment/Decrement")
        print("- Middle UP/DOWN: Joint 3 Increment/Decrement")
        print("- Ring UP/DOWN: Joint 4 Increment/Decrement")
        print("- Pinky UP/DOWN: Joint 5 Increment/Decrement")
        print("- Index + Pinky UP/DOWN: Joint 6 Increment/Decrement")
        print("- Press 'q' to quit, 'r' to reset, 'space' to stop")
        print("=================================\n")

        while gesture_active:
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nKeyboard interrupt received...")
    except Exception as e:
        print(f"Main error: {e}")
    finally:
        cleanup_robot()
        print("System shutdown complete!")


if __name__ == "__main__":
    main()