import socket
import threading
import time
import os

try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False


def _load_env_file():
    """Lightweight .env loader without external dependencies."""
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", ".env"),
        os.path.join(os.path.dirname(__file__), ".env"),
        os.path.join(os.getcwd(), ".env")
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k, v = k.strip(), v.strip().strip("'\"")
                            if k and k not in os.environ:
                                os.environ[k] = v
                break
            except Exception:
                pass


class ESP32Bridge:
    """
    Ultra-Low Latency Dual-Channel Communication Bridge between Laptop and ESP32.
    Uses 1-byte direct UART triggers ('G', 'Y', 'R') for microsecond LED actuation.
    """

    def __init__(self, port="COM3", baudrate=115200, esp32_ip="255.255.255.255", esp32_port=4210, local_port=4211, timeout=0.05):
        _load_env_file()
        self.port = os.getenv("ESP32_PORT", port)
        self.baudrate = int(os.getenv("ESP32_BAUDRATE", baudrate))
        self.esp32_ip = os.getenv("ESP32_IP", esp32_ip)
        self.esp32_port = int(os.getenv("ESP32_UDP_PORT", esp32_port))
        self.local_port = int(os.getenv("LAPTOP_UDP_PORT", local_port))
        self.timeout = timeout

        self.ser = None
        self.socket = None
        self.is_connected = False
        self.serial_connected = False
        self.udp_connected = False

        self.last_phase_sent = None
        self.last_telemetry = {
            "distance_cm": 999.0,
            "ir_active": False,
            "local_pressure": 0,
            "mode": 0,
            "phase": 0,
            "last_seen": 0.0
        }

        self._running = False
        self._threads = []

    def start(self):
        """Initializes USB Serial and UDP communication channels."""
        self._running = True

        # 1. Connect USB Serial with zero write latency
        if HAS_SERIAL:
            target_port = self.port
            available_ports = [p.device for p in serial.tools.list_ports.comports()]
            if target_port not in available_ports and len(available_ports) > 0:
                target_port = available_ports[0]

            try:
                self.ser = serial.Serial(target_port, self.baudrate, timeout=self.timeout, write_timeout=0.05)
                self.serial_connected = True
                self.is_connected = True
                print(f"[ESP32Bridge] Connected to physical ESP32 on {target_port} @ {self.baudrate} baud (Ultra-Low Latency Mode).")
                t_ser = threading.Thread(target=self._serial_listen_loop, daemon=True)
                t_ser.start()
                self._threads.append(t_ser)
            except Exception as e:
                print(f"[ESP32Bridge] Serial connection note: {e}")
                self.ser = None

        # 2. Connect Wi-Fi UDP Socket
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            self.socket.bind(("", self.local_port))
            self.socket.settimeout(self.timeout)
            t_udp = threading.Thread(target=self._udp_listen_loop, daemon=True)
            t_udp.start()
            self._threads.append(t_udp)
        except Exception as e:
            self.socket = None

    def send_command(self, phase, trust_score=0.95):
        """
        Sends 1-byte command ('G', 'Y', 'R') instantly across USB Serial (<0.1ms).
        """
        char_map = {0: b'G\n', 1: b'Y\n', 2: b'R\n'}
        cmd_bytes = char_map.get(phase, b'R\n')

        # Fast 1-byte Serial transmission
        if self.ser and self.ser.is_open:
            try:
                self.ser.write(cmd_bytes)
                self.ser.flush()
            except Exception:
                pass

        # UDP transmission (broadcast)
        if self.socket:
            try:
                payload = f"CMD,{phase},{trust_score:.2f}".encode("utf-8")
                self.socket.sendto(payload, ("255.255.255.255", self.esp32_port))
            except Exception:
                pass

        self.last_phase_sent = phase
        return True

    def _serial_listen_loop(self):
        """Reads incoming sensor telemetry from ESP32."""
        while self._running and self.ser:
            try:
                if self.ser.in_waiting:
                    line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                    if line.startswith("TELEM"):
                        self._parse_telemetry(line)
                else:
                    time.sleep(0.01)
            except Exception:
                time.sleep(0.02)

    def _udp_listen_loop(self):
        """Reads UDP packets."""
        while self._running and self.socket:
            try:
                data, addr = self.socket.recvfrom(256)
                msg = data.decode("utf-8", errors="ignore").strip()
                if msg.startswith("TELEM"):
                    self.esp32_ip = addr[0]
                    self._parse_telemetry(msg)
                    self.udp_connected = True
            except socket.timeout:
                pass
            except Exception:
                pass

    def _parse_telemetry(self, raw_str):
        parts = raw_str.split(",")
        if len(parts) >= 5:
            try:
                self.last_telemetry["distance_cm"] = float(parts[1])
                self.last_telemetry["ir_active"] = (int(parts[2]) == 1)
                self.last_telemetry["local_pressure"] = int(parts[3])
                self.last_telemetry["mode"] = int(parts[4])
                if len(parts) >= 6:
                    self.last_telemetry["phase"] = int(parts[5])
                self.last_telemetry["last_seen"] = time.time()
                self.is_connected = True
            except (ValueError, IndexError):
                pass

    def stop(self):
        self._running = False
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
        if self.socket:
            try:
                self.socket.close()
            except Exception:
                pass
