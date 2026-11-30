import socket
import time
import os

def _load_env_file():
    for p in [".env", os.path.join(os.path.dirname(__file__), ".env")]:
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k, v = k.strip(), v.strip().strip("'\"")
                        if k and k not in os.environ:
                            os.environ[k] = v
            break

_load_env_file()
LOCAL_PORT = int(os.getenv("LAPTOP_UDP_PORT", 4211))
ESP32_PORT = int(os.getenv("ESP32_UDP_PORT", 4210))

print("=" * 60)
print("      ESP32 HARDWARE & WI-FI CONNECTION DIAGNOSTIC      ")
print("=" * 60)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
sock.bind(("", LOCAL_PORT))
sock.settimeout(1.0)

print(f"[*] Bound UDP socket to port {LOCAL_PORT}")
print(f"[*] Broadcasting test Phase 0 (GREEN) command to 255.255.255.255:{ESP32_PORT}...")

# Send 5 broadcast pulses
for i in range(5):
    msg = f"CMD,0,0.95".encode("utf-8")
    sock.sendto(msg, ("255.255.255.255", ESP32_PORT))
    print(f"  -> Sent pulse {i+1}/5: CMD,0,0.95 (Phase 0 = Green)")
    time.sleep(0.5)

print("\n[*] Listening for 5 seconds to see if ESP32 sends telemetry back...")
start = time.time()
received = False

while time.time() - start < 5.0:
    try:
        data, addr = sock.recvfrom(256)
        print(f"\n[+] SUCCESS! Received telemetry from ESP32 at IP {addr[0]}:{addr[1]}!")
        print(f"    Payload: {data.decode('utf-8').strip()}")
        received = True
        break
    except socket.timeout:
        pass

if not received:
    print("\n[-] No telemetry received from ESP32 on port 4211.")
    print("    Possible causes:")
    print("    1. ESP32 is still connecting to Wi-Fi, or wrong SSID/Password.")
    print("    2. Windows Defender Firewall blocked Python UDP.")
    print("    3. Router has AP Client Isolation enabled (preventing device-to-device traffic).")

sock.close()
print("=" * 60)

