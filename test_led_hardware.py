"""
Standalone Physical ESP32 Hardware & LED Test Script
Directly commands the ESP32 via USB Serial on COM3 to test:
  1. Red LED (GPIO 25)
  2. Yellow LED (GPIO 26)
  3. Green LED (GPIO 27)
  4. Ultrasonic Sensor (GPIO 33/32)
  5. IR Obstacle Sensor (GPIO 35)
"""

import time
import serial
import serial.tools.list_ports

def main():
    print("=" * 65)
    print("      ESP32 PHYSICAL HARDWARE & LED ACTUATION TEST      ")
    print("=" * 65)

    ports = [p.device for p in serial.tools.list_ports.comports()]
    print(f"[*] Detected serial ports: {ports}")

    port = "COM3" if "COM3" in ports else (ports[0] if ports else None)
    if not port:
        print("[!] No USB Serial port detected! Please plug in the ESP32 USB cable.")
        return

    print(f"[*] Connecting to ESP32 on {port} @ 115200 baud...")
    try:
        ser = serial.Serial(port, 115200, timeout=1.0)
        time.sleep(2.0)  # Allow ESP32 reboot / stabilization
    except Exception as e:
        print(f"[!] Error opening serial port {port}: {e}")
        return

    # Flush old buffer
    ser.reset_input_buffer()
    ser.reset_output_buffer()

    print("\n--- STEP 1: TESTING RED LED (GPIO 25) ---")
    ser.write(b"TEST,RED\n")
    print("  -> Sent 'TEST,RED' command. Red LED should be ON.")
    time.sleep(2.5)

    print("\n--- STEP 2: TESTING YELLOW LED (GPIO 26) ---")
    ser.write(b"TEST,YELLOW\n")
    print("  -> Sent 'TEST,YELLOW' command. Yellow LED should be ON.")
    time.sleep(2.5)

    print("\n--- STEP 3: TESTING GREEN LED (GPIO 27) ---")
    ser.write(b"TEST,GREEN\n")
    print("  -> Sent 'TEST,GREEN' command. Green LED should be ON.")
    time.sleep(2.5)

    print("\n--- STEP 4: TESTING CENTRAL CONTROL PHASE 0 (GREEN) ---")
    ser.write(b"CMD,0,0.95\n")
    print("  -> Sent 'CMD,0,0.95' (Trust=0.95). Green LED should remain ON.")
    time.sleep(2.5)

    print("\n--- STEP 5: SENSOR TELEMETRY CHECK ---")
    print("  Listening for 3 seconds of live sensor readings...")
    start = time.time()
    while time.time() - start < 3.0:
        if ser.in_waiting:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line:
                print(f"  [ESP32 Telemetry] {line}")
        time.sleep(0.05)

    ser.close()
    print("\n" + "=" * 65)
    print("Hardware test sequence complete.")
    print("=" * 65)

if __name__ == "__main__":
    main()

