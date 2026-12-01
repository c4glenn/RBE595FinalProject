"""Keep the Gen3 lite gripper squeezing a held jar.

Measured on the arm (spice griptest, arm still): closed on a jar the fingers stop at ~0.75, then
ease open by themselves at ~0.013 /s and rest at ~0.666 -- a light grip the jar tips in. Closing
again with the SAME command does nothing (the gripper sees no change: stays 0.666); a DIFFERENT
command (0.80 after 0.84) squeezes again (0.79), then eases off the same way. So while the jar is in
the hand, a close goal goes out every `gripper.resqueeze_period` s, alternating gripper.closed and
gripper.resqueeze_alt, each one a changed command: the squeeze never has time to ease off.

The task stops it before every gripper command of its own (open, close, re-grip: those goals
would otherwise be pre-empted) and starts it again after a close.
"""
import threading
import time


class GripKeeper:
    def __init__(self, io, cfg):
        g = cfg['gripper']
        self.io = io
        self.period = float(g.get('resqueeze_period', 0.0) or 0.0)
        self.targets = (float(g['closed']), float(g.get('resqueeze_alt', 0.80)))
        self.lock = threading.Lock()
        self.on = False
        self.sent = 0
        self.thread = None

    @property
    def available(self):
        return self.period > 0 and hasattr(self.io, 'send_gripper_async')

    def start(self):
        if not self.available:
            return
        with self.lock:
            self.on = True
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self._run, name='grip-keeper', daemon=True)
            self.thread.start()

    def stop(self):
        """After this returns no more goals go out (one sent just before may still be running on
        the controller: the caller's own goal pre-empts it)."""
        with self.lock:
            self.on = False

    def _run(self):
        while True:
            time.sleep(self.period)
            with self.lock:
                if not self.on:
                    continue
                self.sent += 1
                self.io.send_gripper_async(self.targets[self.sent % 2])
