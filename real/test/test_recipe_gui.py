"""The recipe window (tools/recipe_gui.py) driven end to end, no robot: a stand-in for run_task.py
(8 steps with the real KeyPause + LiveSpeed, in the window's pseudo-terminal) runs two spices.
Checks: spices run in order, each with its own number of shakes (--shakes), the speed slider
reaches the running run, Pause / Continue, the compact log (detail lines only in the full log and
the log file), EMERGENCY STOP (the run gets Esc, ends leaving the arm, the recipe halts, Start
locked until Reset), Open gripper (refused during a run, asks first, runs --open-gripper).
Needs a display (skipped without one).

  python3 real/test/test_recipe_gui.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.dirname(HERE)
sys.path.insert(0, REAL)
sys.path.insert(0, os.path.join(REAL, 'tools'))

STUB = '''import argparse, os, sys, time
sys.path.insert(0, sys.argv.pop(1))
if '--open-gripper' in sys.argv:
    print('Gripper open.', flush=True); sys.exit(0)
from helpers.key_pause import KeyPause
from helpers.live_speed import LiveSpeed
p = argparse.ArgumentParser(); p.add_argument('--spice'); p.add_argument('--speed-file'); p.add_argument('--speed', type=float)
p.add_argument('--shakes', type=int)
a, _ = p.parse_known_args()
print(f'shakes: {a.shakes} (instead of pour.cycles)', flush=True)
ls = LiveSpeed(0.3, 0.1, path=a.speed_file, initial=a.speed, log=lambda m: print(m, flush=True))
kp = KeyPause(log=lambda m: print(m, flush=True)); kp.start()
try:
    for n, name in enumerate(['find_jar', 'grasp_top', 'place_on_stand', 'regrasp_side', 'shake_over_bowl',
                              'return_to_stand', 'regrasp_top', 'return_to_rack'], 1):
        print(f'===== step {n}/8 {name} =====', flush=True)
        print(f'detail: scaling free {ls.scaling(0.3):.2f} contact {ls.scaling(0.1):.2f}', flush=True)
        for _ in range(3):
            time.sleep(0.1); kp.hold()
        print(f'----- step {n}/8 {name}: ok', flush=True)
    print('All steps done.', flush=True)
except KeyboardInterrupt as e:
    print(f'STUB_STOP leave={kp.leave} reason={e}', flush=True); kp.close(); sys.exit(1)
kp.close()
'''


def no_duplicate_methods():
    """A method defined twice in the window silently replaces the first (a log helper called
    add() once replaced the Add button's add())."""
    import ast
    with open(os.path.join(REAL, 'tools', 'recipe_gui.py')) as f:
        tree = ast.parse(f.read())
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        names = [n.name for n in cls.body if isinstance(n, ast.FunctionDef)]
        dup = sorted({n for n in names if names.count(n) > 1})
        assert not dup, f'{cls.name} defines {dup} twice'
    print('ok   no method defined twice')


def main():
    no_duplicate_methods()
    if not os.environ.get('DISPLAY'):
        print('skipped: no display')
        return True
    import tkinter as tk
    import yaml
    import recipe_gui as g
    stub = os.path.join(tempfile.mkdtemp(prefix='recipe_stub_'), 'stub_run.py')
    with open(stub, 'w') as f:
        f.write(STUB)
    with open(os.path.join(REAL, 'config', 'real.yaml')) as f:
        cfg = yaml.safe_load(f)
    root = tk.Tk()
    app = g.RecipeApp(root, cfg, scan=False)
    launch = app.launch
    app.launch = lambda args, job: launch([args[0], stub, REAL] + args[2:], job)
    # the recipe built with the buttons, like a user: Add (twice), Up, Remove, Add again
    names = list(app.avail.get(0, tk.END))
    for name in ('pepper', 'salt', 'cumin'):
        if name == 'cumin':
            app.shake_var.set('7')                                  # Shakes box: for the next Add
        app.avail.selection_clear(0, tk.END)
        app.avail.selection_set(names.index(name))
        app.add()
    assert app.shakes == [3, 3, 7], app.shakes
    app.recipe.selection_set(1)
    app.move(-1)                                                    # salt up
    app.recipe.selection_clear(0, tk.END)
    app.recipe.selection_set(2)
    app.remove()                                                    # cumin out
    assert app.items == ['salt', 'pepper'] and app.status == ['', ''], app.items
    assert app.shakes == [3, 3], app.shakes
    app.recipe.selection_clear(0, tk.END)
    app.recipe.selection_set(1)
    app.recipe_picked()
    assert app.shake_var.get() == '3', app.shake_var.get()
    app.shake_var.set('5')                                          # pepper: 5 shakes
    app.shakes_changed()
    assert app.shakes == [3, 5] and '×5' in app.recipe.get(1), (app.shakes, app.recipe.get(1))
    app.recipe.selection_clear(0, tk.END)
    asked = []
    app.confirm = lambda *a: asked.append(a) or answer[0]          # noqa: E731
    answer = [False]
    shown = lambda: app.log.get('1.0', tk.END)                      # noqa: E731
    full = lambda: ''.join(e[0] for e in app.lines)                  # noqa: E731
    checks = []

    def check(name, ok):
        checks.append(bool(ok))
        print(('ok   ' if ok else 'FAIL ') + name, flush=True)

    def wait_for(cond, then, t=0):
        if cond():
            then()
        elif t > 150:
            check('timed out', False)
            app.job = None
            app.proc = None
            app.quit()
        else:
            root.after(100, lambda: wait_for(cond, then, t + 1))

    def s1():
        app.start()
        wait_for(lambda: app.status[0] == 'done' and app.current == 1 and 'step 2/8' in full().split('pepper (2/2)')[-1], s2)

    def s2():
        check('salt done, pepper running', app.status == ['done', 'running'])
        check('each spice its own shakes', '--shakes 3' in full().split('pepper (2/2)')[0]
              and '--shakes 5' in full().split('pepper (2/2)')[1] and 'shakes: 5' in shown())
        app.open_gripper()
        check('Open gripper refused during a run', not asked and app.job == 'spice'
              and str(app.open_btn['state']) == 'disabled')
        check('step bar follows', app.step_bar['value'] >= 1)
        check('compact log: step lines in, detail lines out', '✓ find the jar' in shown() and 'detail:' not in shown())
        app.set_speed(0.6)
        wait_for(lambda: 'scaling free 0.60 contact 0.20' in full(), s3)

    def s3():
        check('live speed reached the run', True)
        app.full_log.set(True)
        app.rerender()
        check('full log shows the detail lines', 'detail: scaling free 0.60' in shown())
        app.full_log.set(False)
        app.rerender()
        app.pause()
        wait_for(lambda: 'PAUSED' in full(), s4)

    def s4():
        check('paused', 'Paused' in app.pill['text'] and 'paused' in shown())
        app.carry_on()
        wait_for(lambda: 'carrying on' in full(), s5)

    def s5():
        check('carried on', 'Running' in app.pill['text'])
        app.emergency_stop()
        wait_for(lambda: app.proc is None and not app.running, s6)

    def s6():
        check('run got Esc and left the arm', 'STUB_STOP leave=True reason=emergency stop' in full())
        check('pepper stopped, salt kept', app.status == ['done', 'STOPPED'])
        check('Start locked while e-stopped', str(app.start_btn['state']) == 'disabled')
        check('no next spice, no going home', app.job is None)
        app.reset_estop()
        check('Reset unlocks Start', str(app.start_btn['state']) == 'normal' and not app.estopped)
        app.open_gripper()                                          # asked, answered No
        check('Open gripper asks first; No does nothing', len(asked) == 1 and app.job is None)
        answer[0] = True
        app.open_gripper()
        wait_for(lambda: app.job is None and app.proc is None, s7)

    def s7():
        check('Open gripper runs --open-gripper', len(asked) == 2 and 'gripper open' in shown()
              and 'The gripper is open' in app.state_lbl['text'] and str(app.open_btn['state']) == 'normal')
        path = app.log_path
        app.quit()
        with open(path) as f:
            saved = f.read()
        check('full log saved to a file', 'detail: scaling free' in saved and 'STUB_STOP' in saved)
        os.remove(path)

    root.after(500, s1)
    root.mainloop()
    return all(checks) and len(checks) >= 16


if __name__ == '__main__':
    ok = main()
    print('\nALL OK' if ok else '\nFAILED')
    sys.exit(0 if ok else 1)
