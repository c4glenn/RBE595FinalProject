"""Change the arm's speed while a run goes on (the recipe window's speed slider, `--speed`).

The config has two MoveIt velocity / acceleration scalings: `speed` for moves through free space
and `speed_contact` for the slow moves onto, into and out of things (steps.line(slow=True), the
pour test). A speed request here is a new free-space speed `s`; every move then goes at its own
scaling times s / speed, so contact moves keep their ratio (0.1 / 0.3 = a third), capped at
`contact_max` so a fast free speed never rams a jar into a pocket.

The new speed applies from the NEXT move: MoveIt times a trajectory when it plans it, so a move
already running keeps its speed (pause + carry on re-plans it at the new one).

The window writes {"speed": s} to a small JSON file (`--speed-file`); ArmMover reads it (only when
the file changed) right before planning each move. No file, or a bad one: the config speeds.
"""
import json
import os

SPEED_MIN = 0.05
SPEED_MAX = 0.8          # free-space moves: never above this, whatever is asked
CONTACT_MAX = 0.25       # contact moves (grasp, lift out, put in): never above this


def clamp(v, lo, hi):
    return max(lo, min(hi, float(v)))


class LiveSpeed:
    def __init__(self, base_speed, base_contact, path=None, initial=None, contact_max=CONTACT_MAX, log=print):
        """base_speed / base_contact: config `speed` / `speed_contact`. path: the JSON file the
        window writes (None: no live changes). initial: a starting free-space speed (--speed)."""
        self.base = float(base_speed)
        self.base_contact = min(float(base_contact), self.base)
        self.path, self.contact_max, self.log = path, float(contact_max), log
        self.speed = self.base if initial is None else clamp(initial, SPEED_MIN, SPEED_MAX)
        self._mtime = None
        if initial is not None and abs(self.speed - self.base) > 1e-9:
            self.log(f'speed {self.speed:.2f} (contact moves {self.contact():.2f})')

    def contact(self):
        return min(self.contact_max, self.base_contact * self.speed / self.base)

    def refresh(self):
        """Read the file if it changed; True if the speed changed."""
        if not self.path:
            return False
        try:
            mtime = os.stat(self.path).st_mtime_ns
        except OSError:
            return False
        if mtime == self._mtime:
            return False
        self._mtime = mtime
        try:
            with open(self.path) as f:
                new = clamp(json.load(f)['speed'], SPEED_MIN, SPEED_MAX)
        except (OSError, ValueError, KeyError, TypeError):
            return False
        if abs(new - self.speed) < 1e-6:
            return False
        self.speed = new
        self.log(f'speed changed: {self.speed:.2f} (contact moves {self.contact():.2f}), from the next move')
        return True

    def scaling(self, requested):
        """The scaling to plan a move with, for a move the task asked at `requested` (the config's
        speed or speed_contact, as ArmMover.speed holds it)."""
        self.refresh()
        requested = float(requested)
        if requested <= self.base_contact + 1e-9:            # a contact move
            return clamp(requested * self.speed / self.base, 0.01, self.contact_max)
        return clamp(requested * self.speed / self.base, 0.01, SPEED_MAX)


def write_speed(path, speed):
    """For the window: atomically replace the file with {"speed": speed}."""
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump({'speed': float(speed)}, f)
    os.replace(tmp, path)
