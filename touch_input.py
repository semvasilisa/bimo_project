
import threading
import time

try:
    from evdev import InputDevice, ecodes, list_devices
except ImportError:
    InputDevice = None

NAME_HINTS = ("ads7846", "xpt2046", "touch")

# Touch settings
MIN_TAP_GAP = 0.2
SHUTDOWN_TAPS_REQUIRED = 3
SHUTDOWN_TAP_TIMEOUT = 2.5


class TouchInput:
    def __init__(self):
        if InputDevice is None:
            raise RuntimeError(
                "Python package 'evdev' is missing (pip install evdev)."
            )

        self.device = self._find_device()
        print(f"[TOUCH] Using {self.device.path} ({self.device.name})")

        self._tapped = threading.Event()
        self._stop_event = threading.Event()
        self._shutdown_triggered = threading.Event()

        self._thread = None
        self._last_tap = 0.0

        # Triple-tap detection
        self._tap_count = 0
        self._last_sequence_tap = 0.0
        self._shutdown_callback = None

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def set_shutdown_callback(self, callback):
        self._shutdown_callback = callback

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def was_tapped(self):
        if self._tapped.is_set():
            self._tapped.clear()
            return True
        return False

    def clear(self):
        self._tapped.clear()

    def stop(self):
        self._stop_event.set()
        try:
            self.device.close()
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _find_device(self):
        names = []

        for path in list_devices():
            try:
                device = InputDevice(path)
            except PermissionError:
                raise RuntimeError(
                    f"No permission to read {path}. "
                    "Run: sudo usermod -aG input $USER "
                    "and log in again."
                )

            names.append(device.name)

            if any(hint in device.name.lower() for hint in NAME_HINTS):
                return device

        raise RuntimeError(
            f"No touch device found. Input devices seen: {names}"
        )

    def _run(self):
        try:
            for event in self.device.read_loop():

                if self._stop_event.is_set():
                    return

                if (
                    event.type == ecodes.EV_KEY
                    and event.code == ecodes.BTN_TOUCH
                    and event.value == 1
                ):
                    now = time.monotonic()

                    # Ignore duplicate/very close events
                    if now - self._last_tap < MIN_TAP_GAP:
                        continue

                    self._last_tap = now

                    # Preserve normal BIMO touch activation
                    self._tapped.set()

                    # Reset sequence if timeout expired
                    if (
                        now - self._last_sequence_tap
                        > SHUTDOWN_TAP_TIMEOUT
                    ):
                        self._tap_count = 0

                    self._tap_count += 1
                    self._last_sequence_tap = now

                    print(
                        f"[TOUCH] Tap "
                        f"{self._tap_count}/{SHUTDOWN_TAPS_REQUIRED}"
                    )

                    # Three consecutive taps
                    if self._tap_count >= SHUTDOWN_TAPS_REQUIRED:

                        if not self._shutdown_triggered.is_set():
                            self._shutdown_triggered.set()

                            print(
                                "[TOUCH] Triple tap detected! "
                                "Requesting shutdown..."
                            )

                            if self._shutdown_callback is not None:
                                self._shutdown_callback()

        except OSError as e:
            if not self._stop_event.is_set():
                print(f"[TOUCH] Stopped reading: {e}")


if __name__ == "__main__":
    touch = TouchInput()
    touch.start()

    print("[TOUCH] Tap the screen (Ctrl+C to quit)...")

    try:
        while True:
            if touch.was_tapped():
                print("[TOUCH] Tap!")

            time.sleep(0.05)

    except KeyboardInterrupt:
        pass

    finally:
        touch.stop()
