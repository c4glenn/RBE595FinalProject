#!/usr/bin/env python3
"""Recipe window: first the arm looks at the rack (run_task.py --scan: survey pose, every lid's
label read) and lists the spices that are there; pick them, in order; Start runs the whole task
(steps 1-8, run_task.py --spice NAME) once per spice, one after the other. Rescan after changing
the jars.

  real/spice.sh recipe            (starts robot + camera, then this window)
  python3 real/tools/recipe_gui.py   (robot + camera already running: NO_BRINGUP=1 spice bringup)

Speed: the slider sets the free-space speed (MoveIt scaling); contact moves (grasp, lift out, put
in) keep their third of it, capped (helpers/live_speed.py). A change applies from the next move,
also during a run: the run reads it from a small file before planning each move.

EMERGENCY STOP (the red button, or Esc anywhere in the window): every motion goal on the arm is
cancelled straight through ROS (helpers/estop.py: the trajectory controller then holds the arm),
and the run gets Esc, so it ends at once and leaves the arm where it stopped (no going home, the
jar stays in the hand). The recipe halts until Reset. It is a software stop: keep a hand on the
arm's hardware e-stop.

Runs are fully automatic: a run that goes well asks nothing (the jar is let go in the pockets
without asking). The only questions come after a failure ("the jar is in the hand: let go of it
here before going home?", "bring the arm home?" when not --home); they are answered No
automatically (carry the jar home, never drop it where the arm stopped), unless "debug mode"
is ticked: then they show up with Yes / No buttons.
Every run goes in a pseudo-terminal, so Pause / Continue / End run send the keys the run listens
to (any key = pause, Enter = carry on, q = stop, Esc = emergency stop). A failed run stops the
recipe (with "go home" ticked the arm goes home); Start again carries on from the first spice not
done. How much: Shakes (in "Each spice") is how many times that spice is shaken over the bowl
(run_task.py --shakes, default pour.cycles); it goes with the next Add, or changes the selected
recipe lines. Open gripper (when nothing runs) opens the fingers where the arm is, after asking:
a jar in the hand falls, so hold it (run_task.py --open-gripper; nothing else moves).
"""
import argparse
import json
import os
import pty
import queue
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, ROOT)

from helpers.live_speed import CONTACT_MAX, SPEED_MAX, SPEED_MIN, write_speed   # noqa: E402

ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
STEP_LINE = re.compile(r'===== step (\d)/8 (\w+)')
STEP_TITLES = {'find_jar': 'find the jar', 'grasp_top': 'top grasp', 'place_on_stand': 'place on stand',
               'regrasp_side': 'side regrasp', 'shake_over_bowl': 'shake over bowl',
               'return_to_stand': 'back to stand', 'regrasp_top': 'top regrasp', 'return_to_rack': 'into the rack'}
MODES = {'shake (steps 1-8)': [],
         'pour test (find the pour angle)': ['--pour-test'],
         'no pouring (steps 1-4, 6-8)': ['--steps', '1-4,6-8']}
PRESETS = (('Slow', 0.15), ('Normal', 0.30), ('Fast', 0.50))
STEP_OK = re.compile(r'----- step (?:\d/8 )?(\w+): ok')
FAILED_AT = re.compile(r'FAILED at step (\d)/8 (\w+): (.*)')
TARGET = re.compile(r'target lid at \([^)]*\): (.*)')
PY_ERROR = re.compile(r'^\w*(Error|Exception)\b.*')


def compact(line):
    """One line of a run's output -> (short text, colour tag) for the compact log, or (None, None)
    for a detail line (only in the full log: tag measurements, camera moves, ROS [INFO], ...)."""
    s = line.strip()
    if not s:
        return None, None
    m = STEP_LINE.match(s)
    if m:
        return f'▶ step {m.group(1)}/8  {STEP_TITLES.get(m.group(2), m.group(2))}', 'head'
    m = STEP_OK.match(s)
    if m:
        return f'  ✓ {STEP_TITLES.get(m.group(1), m.group(1))}', 'ok'
    m = FAILED_AT.match(s)
    if m:
        return f'✗ step {m.group(1)}/8  {STEP_TITLES.get(m.group(2), m.group(2))} failed: {m.group(3)}', 'fail'
    if s.startswith('FAILED') or s.startswith('Traceback') or PY_ERROR.match(s):
        return s, 'fail'
    if 'EMERGENCY' in s or s.startswith(('Stopped (x', 'Emergency stop')):
        return s, 'stop'
    if 'WARNING' in s or s.startswith('NO BOWL'):
        return '  ! ' + s.replace('WARNING: ', ''), 'warn'
    if s.startswith('All steps done'):
        return '✓ all steps done', 'ok'
    if s.startswith('PAUSED'):
        return '❚❚ paused: the arm is stopped', 'warn'
    if s == 'carrying on':
        return '  carrying on', None
    if s.startswith('speed'):
        return '  ' + s, None
    m = TARGET.match(s)
    if m:
        return f'  target: {m.group(1)}', None
    if s.startswith('scan:'):
        return '  ' + s[5:].strip(), None
    if s.startswith('side grasp: kept off the rack'):
        return '  side grasp: kept off the rack', None
    if s.startswith('holes: wrist turned') or s.startswith('holes: no wrist turn'):
        return '  ' + s.split(',')[0].split(' (')[0], None              # holes: wrist turned +70 deg before placing
    if s.startswith('holes: not seen in the rack'):
        return '  holes not seen: jar placed as it is', None
    if s.startswith('shakes:'):
        return '  ' + s.split(' (')[0], None
    if s.startswith('Gripper open'):
        return '  ✋ gripper open', 'ok'
    if s.startswith('The gripper did not open'):
        return s, 'fail'
    if s.startswith('(the last run held the jar'):
        return '  ' + s.strip('()'), None
    if s.startswith('going home safely'):
        return '  going home safely', None
    if s.startswith('Home.'):
        return '  ⌂ the arm is home', None
    return None, None

# colours
BG, CARD, LINE, TEXT, MUTED = '#eef1f5', '#ffffff', '#d5dbe3', '#1f2937', '#6b7280'
ACCENT, GREEN, AMBER, RED, RED_DARK = '#2563eb', '#15803d', '#b45309', '#dc2626', '#991b1b'
HEADER, LOG_BG, LOG_FG = '#111827', '#0f172a', '#e2e8f0'
STATUS = {'running': ('▶', ACCENT), 'done': ('✓', GREEN), 'FAILED': ('✗', RED), 'STOPPED': ('■', RED)}


class RecipeApp:
    def __init__(self, root, cfg, scan=True):
        self.root, self.cfg = root, cfg
        self.spices = list((cfg.get('labels') or {}).get('spices') or ['salt'])
        self.job = None              # what the running process is: 'scan', 'spice' or 'home'
        self.scan_text = ''          # the scan's output so far (its SCAN_RESULT line)
        self.proc = None
        self.master = None
        self.out = queue.Queue()
        self.running = False
        self.current = None          # index in the recipe of the spice being run
        self.items, self.status = [], []   # recipe: spice names, per line '', 'running', 'done', ...
        self.shakes = []             # per recipe line: how many shakes over the bowl
        self.default_shakes = int((cfg.get('pour') or {}).get('cycles', 3))
        self.confirm = messagebox.askyesno           # the tests answer it themselves
        self.prompt = False
        self.estopped = False
        self.lines = []              # (full text, tag, compact text or None, tag): the log, both views
        self.partial = ''            # a run's output after its last newline (a [y/N] question)
        os.makedirs(os.path.join(ROOT, 'captures', 'logs'), exist_ok=True)
        self.log_path = os.path.normpath(os.path.join(ROOT, 'captures', 'logs',
                                                      time.strftime('recipe_%Y%m%d_%H%M%S.log')))
        try:
            self.log_file = open(self.log_path, 'a', buffering=1)
        except OSError:
            self.log_file = None
        self._stopping = False
        self.soft_stop = None        # helpers.estop.SoftStop, made in the background
        self.stop_lock = threading.Lock()
        self.speed_dir = tempfile.mkdtemp(prefix='spice_speed_')
        self.speed_file = os.path.join(self.speed_dir, 'speed.json')
        self.base_speed = float(cfg.get('speed', 0.3))
        self.base_contact = min(float(cfg.get('speed_contact', self.base_speed)), self.base_speed)

        self.style()
        root.title('Spice recipe')
        k = float(root.tk.call('tk', 'scaling')) / (96 / 72)       # HiDPI: fonts grow, so must the window
        w = min(int(1280 * k), root.winfo_screenwidth() - 40)
        h = min(int(880 * k), root.winfo_screenheight() - 80)
        root.geometry(f'{w}x{h}')
        root.minsize(min(w, int(1100 * k)), min(h, int(720 * k)))
        root.configure(bg=BG)
        self.build_header()
        body = tk.Frame(root, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=14, pady=(10, 14))
        left = tk.Frame(body, bg=BG)
        left.pack(side=tk.LEFT, fill=tk.Y)
        right = tk.Frame(body, bg=BG)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(14, 0))
        self.build_lists(left)
        self.build_options(left)
        self.build_speed(left)
        self.build_run(right)
        self.build_right(right)

        root.bind_all('<Escape>', lambda e: self.emergency_stop())
        root.protocol('WM_DELETE_WINDOW', self.quit)
        root.after(100, self.poll)
        threading.Thread(target=self.make_soft_stop, daemon=True).start()
        self.set_speed(self.base_speed)
        if scan:
            root.after(300, self.rescan)
        else:
            self.fill_avail(self.spices, 'Spices (all known: no scan)')

    # ------------------------------------------------------------------ look
    def style(self):
        s = ttk.Style(self.root)
        if 'clam' in s.theme_names():
            s.theme_use('clam')
        s.configure('.', background=BG, foreground=TEXT)
        s.configure('Card.TFrame', background=CARD)
        s.configure('Card.TLabel', background=CARD, foreground=TEXT)
        s.configure('Muted.TLabel', background=CARD, foreground=MUTED)
        s.configure('Title.TLabel', background=CARD, foreground=TEXT, font=('TkDefaultFont', 11, 'bold'))
        s.configure('Card.TCheckbutton', background=CARD, indicatorsize=14)
        s.map('Card.TCheckbutton', background=[('active', CARD)])
        s.configure('TButton', padding=(10, 5))
        s.configure('Accent.TButton', background=ACCENT, foreground='white', padding=(14, 7),
                    font=('TkDefaultFont', 10, 'bold'))
        s.map('Accent.TButton', background=[('disabled', '#9db6ef'), ('active', '#1d4ed8')])
        s.configure('Go.TButton', background=GREEN, foreground='white', padding=(18, 8),
                    font=('TkDefaultFont', 11, 'bold'))
        s.map('Go.TButton', background=[('disabled', '#9ccaa9'), ('active', '#166534')])
        s.configure('Card.Horizontal.TScale', background=CARD)
        s.configure('Spice.Horizontal.TProgressbar', troughcolor='#e5e7eb', background=ACCENT, thickness=10)
        s.configure('Step.Horizontal.TProgressbar', troughcolor='#e5e7eb', background=GREEN, thickness=10)

    def card(self, parent, title=None, **pack):
        outer = tk.Frame(parent, bg=LINE)                      # 1 px border
        outer.pack(fill=pack.pop('fill', tk.X), expand=pack.pop('expand', False), pady=pack.pop('pady', (0, 10)))
        inner = ttk.Frame(outer, style='Card.TFrame', padding=10)
        inner.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        if title:
            ttk.Label(inner, text=title, style='Title.TLabel').pack(anchor='w', pady=(0, 6))
        return inner

    def listbox(self, parent, **kw):
        return tk.Listbox(parent, exportselection=False, activestyle='none', bg='white', fg=TEXT,
                          selectbackground=ACCENT, selectforeground='white', highlightthickness=1,
                          highlightcolor=ACCENT, highlightbackground=LINE, borderwidth=0,
                          font=('TkDefaultFont', 11), **kw)

    # ------------------------------------------------------------------ layout
    def build_header(self):
        bar = tk.Frame(self.root, bg=HEADER)
        bar.pack(fill=tk.X)
        titles = tk.Frame(bar, bg=HEADER)
        titles.pack(side=tk.LEFT, padx=16, pady=10)
        tk.Label(titles, text='Spice recipe', bg=HEADER, fg='white',
                 font=('TkDefaultFont', 16, 'bold')).pack(anchor='w')
        tk.Label(titles, text='Kinova Gen3 lite · wrist D405 · pick, pour, put back', bg=HEADER,
                 fg='#9ca3af').pack(anchor='w')
        self.estop_btn = tk.Button(bar, text='EMERGENCY STOP\n(Esc)', command=self.emergency_stop,
                                   bg=RED, fg='white', activebackground=RED_DARK, activeforeground='white',
                                   font=('TkDefaultFont', 13, 'bold'), relief=tk.RAISED, bd=3,
                                   padx=22, pady=6, cursor='hand2')
        self.estop_btn.pack(side=tk.RIGHT, padx=14, pady=8)
        self.pill = tk.Label(bar, text='  Idle  ', bg='#374151', fg='white', font=('TkDefaultFont', 11, 'bold'),
                             padx=12, pady=4)
        self.pill.pack(side=tk.RIGHT, padx=8)

    def build_lists(self, parent):
        c = self.card(parent)
        row = ttk.Frame(c, style='Card.TFrame')
        row.pack(fill=tk.X)
        col1 = ttk.Frame(row, style='Card.TFrame')
        col1.pack(side=tk.LEFT, fill=tk.Y)
        self.avail_title = ttk.Label(col1, text='On the rack', style='Title.TLabel')
        self.avail_title.pack(anchor='w', pady=(0, 6))
        self.avail = self.listbox(col1, height=7, width=18)
        self.avail.pack(fill=tk.Y)
        self.avail.bind('<Double-Button-1>', lambda e: self.add())
        self.scan_btn = ttk.Button(col1, text='⟳ Rescan rack', command=self.rescan)
        self.scan_btn.pack(fill=tk.X, pady=(6, 0))

        mid = ttk.Frame(row, style='Card.TFrame', padding=(8, 28, 8, 0))
        mid.pack(side=tk.LEFT, fill=tk.Y)
        for text, cmd in (('Add →', self.add), ('← Remove', self.remove), ('▲ Up', lambda: self.move(-1)),
                          ('▼ Down', lambda: self.move(1)), ('Clear', self.clear)):
            ttk.Button(mid, text=text, command=cmd, width=10).pack(fill=tk.X, pady=2)

        col2 = ttk.Frame(row, style='Card.TFrame')
        col2.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(col2, text='Recipe (in order, × shakes)', style='Title.TLabel').pack(anchor='w', pady=(0, 6))
        self.recipe = self.listbox(col2, height=9, width=24)
        self.recipe.pack(fill=tk.Y)
        self.recipe.bind('<Double-Button-1>', lambda e: self.remove())
        self.recipe.bind('<<ListboxSelect>>', lambda e: self.recipe_picked())

    def build_options(self, parent):
        c = self.card(parent, 'Each spice')
        self.mode = tk.StringVar(value=next(iter(MODES)))
        ttk.Combobox(c, textvariable=self.mode, values=list(MODES), state='readonly', width=36).pack(anchor='w')
        row = ttk.Frame(c, style='Card.TFrame')
        row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(row, text='Shakes', style='Card.TLabel').pack(side=tk.LEFT)
        self.shake_var = tk.StringVar(value=str(self.default_shakes))
        self.shake_box = ttk.Spinbox(row, from_=1, to=20, increment=1, width=4, textvariable=self.shake_var,
                                     command=self.shakes_changed)
        self.shake_box.pack(side=tk.LEFT, padx=(6, 6))
        for ev in ('<KeyRelease>', '<FocusOut>', '<Return>'):
            self.shake_box.bind(ev, lambda e: self.shakes_changed())
        ttk.Label(row, text='for the next Add, or the selected\nrecipe lines (shake mode only)',
                  style='Muted.TLabel').pack(side=tk.LEFT)
        self.go_home = tk.BooleanVar(value=True)
        self.dry = tk.BooleanVar(value=False)
        self.debug = tk.BooleanVar(value=False)
        for text, var, cmd in (('go home after each spice / after a failure', self.go_home, None),
                               ('dry run (no motion: to check the recipe)', self.dry, None),
                               ('debug mode', self.debug, self.show_ask)):
            ttk.Checkbutton(c, text=text, variable=var, command=cmd, style='Card.TCheckbutton').pack(anchor='w',
                                                                                                    pady=(4, 0))

    def build_speed(self, parent):
        c = self.card(parent, 'Speed')
        self.speed_var = tk.DoubleVar(value=self.base_speed)
        top = ttk.Frame(c, style='Card.TFrame')
        top.pack(fill=tk.X)
        self.speed_lbl = ttk.Label(top, text='', style='Card.TLabel', font=('TkDefaultFont', 12, 'bold'))
        self.speed_lbl.pack(side=tk.LEFT)
        self.contact_lbl = ttk.Label(top, text='', style='Muted.TLabel')
        self.contact_lbl.pack(side=tk.LEFT, padx=(10, 0))
        ttk.Scale(c, from_=SPEED_MIN, to=SPEED_MAX, variable=self.speed_var, style='Card.Horizontal.TScale',
                  command=lambda v: self.set_speed(float(v), live=True)).pack(fill=tk.X, pady=(6, 4))
        presets = ttk.Frame(c, style='Card.TFrame')
        presets.pack(fill=tk.X)
        for name, v in PRESETS:
            ttk.Button(presets, text=f'{name} {v:.2f}', command=lambda v=v: self.set_speed(v)).pack(
                side=tk.LEFT, padx=(0, 4))
        ttk.Label(presets, text=f'{SPEED_MIN:.2f}-{SPEED_MAX:.2f}, contact ≤ {CONTACT_MAX:.2f}\n'
                                'applies from the next move', style='Muted.TLabel').pack(side=tk.LEFT, padx=(8, 0))

    def build_run(self, parent):
        c = self.card(parent)
        row = ttk.Frame(c, style='Card.TFrame')
        row.pack(fill=tk.X)
        self.start_btn = ttk.Button(row, text='▶  Start', style='Go.TButton', command=self.start)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.pause_btn = ttk.Button(row, text='❚❚ Pause', command=self.pause, state=tk.DISABLED)
        self.pause_btn.pack(side=tk.LEFT, padx=2)
        self.cont_btn = ttk.Button(row, text='Continue', command=self.carry_on, state=tk.DISABLED)
        self.cont_btn.pack(side=tk.LEFT, padx=2)
        self.stop_btn = ttk.Button(row, text='■ End run', command=self.stop, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=2)
        self.open_btn = ttk.Button(row, text='✋ Open gripper', command=self.open_gripper)
        self.open_btn.pack(side=tk.RIGHT, padx=2)
        ttk.Label(c, text='End run: stops, then goes home if ticked.\nEmergency stop: the arm stops now '
                          'and stays where it is.\nOpen gripper: the fingers open where the arm is '
                          '(hold the jar: it falls).', style='Muted.TLabel').pack(anchor='w', pady=(6, 0))
        self.run_card = c

    def build_right(self, parent):
        prog = self.run_card
        ttk.Separator(prog).pack(fill=tk.X, pady=(10, 8))
        top = ttk.Frame(prog, style='Card.TFrame')
        top.pack(fill=tk.X)
        self.state_lbl = ttk.Label(top, text='Pick spices, then Start. Keep a hand on the hardware e-stop.',
                                   style='Card.TLabel', font=('TkDefaultFont', 11, 'bold'), wraplength=700)
        self.state_lbl.pack(anchor='w')
        grid = ttk.Frame(prog, style='Card.TFrame')
        grid.pack(fill=tk.X, pady=(8, 0))
        grid.columnconfigure(1, weight=1)
        ttk.Label(grid, text='Recipe', style='Muted.TLabel', width=8).grid(row=0, column=0, sticky='w')
        self.spice_bar = ttk.Progressbar(grid, style='Spice.Horizontal.TProgressbar', maximum=1)
        self.spice_bar.grid(row=0, column=1, sticky='we', pady=2)
        self.spice_txt = ttk.Label(grid, text='', style='Muted.TLabel', width=22)
        self.spice_txt.grid(row=0, column=2, sticky='w', padx=(8, 0))
        ttk.Label(grid, text='Step', style='Muted.TLabel', width=8).grid(row=1, column=0, sticky='w')
        self.step_bar = ttk.Progressbar(grid, style='Step.Horizontal.TProgressbar', maximum=8)
        self.step_bar.grid(row=1, column=1, sticky='we', pady=2)
        self.step_txt = ttk.Label(grid, text='', style='Muted.TLabel', width=22)
        self.step_txt.grid(row=1, column=2, sticky='w', padx=(8, 0))

        self.banner = tk.Frame(parent, bg=RED)
        self.banner_lbl = tk.Label(self.banner, text='', bg=RED, fg='white', justify=tk.LEFT, anchor='w',
                                   font=('TkDefaultFont', 11, 'bold'), wraplength=900)
        self.banner_lbl.pack(fill=tk.X, padx=12, pady=(10, 6))
        self.banner.bind('<Configure>', lambda e: self.banner_lbl.config(wraplength=max(200, e.width - 40)))
        btns = tk.Frame(self.banner, bg=RED)
        btns.pack(fill=tk.X, padx=12, pady=(0, 10))
        self.home_btn = tk.Button(btns, text='Bring arm home safely', command=self.go_home_now,
                                  bg='white', fg=RED_DARK, font=('TkDefaultFont', 10, 'bold'), padx=10)
        self.home_btn.pack(side=tk.LEFT)
        self.reset_btn = tk.Button(btns, text='Reset', command=self.reset_estop, bg='white', fg=RED_DARK,
                                   font=('TkDefaultFont', 10, 'bold'), padx=10)
        self.reset_btn.pack(side=tk.LEFT, padx=8)

        self.ask = self.card(parent, 'The robot asks (debug)')
        self.ask.master.pack_forget()
        self.question = ttk.Label(self.ask, text='(nothing)', style='Card.TLabel', wraplength=520)
        self.question.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.no_btn = ttk.Button(self.ask, text='No', command=lambda: self.answer('n'), state=tk.DISABLED)
        self.no_btn.pack(side=tk.RIGHT, padx=2)
        self.yes_btn = ttk.Button(self.ask, text='Yes', command=lambda: self.answer('y'), state=tk.DISABLED)
        self.yes_btn.pack(side=tk.RIGHT, padx=2)

        logc = self.card(parent, fill=tk.BOTH, expand=True, pady=(0, 0))
        self.log_card = logc.master
        head = ttk.Frame(logc, style='Card.TFrame')
        head.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(head, text='Log', style='Title.TLabel').pack(side=tk.LEFT)
        self.full_log = tk.BooleanVar(value=False)
        ttk.Checkbutton(head, text='full log (debug)', variable=self.full_log, command=self.rerender,
                        style='Card.TCheckbutton').pack(side=tk.RIGHT)
        ttk.Label(head, text='full log saved in captures/logs/', style='Muted.TLabel').pack(side=tk.RIGHT, padx=10)
        frame = tk.Frame(logc, bg=LOG_BG)
        frame.pack(fill=tk.BOTH, expand=True)
        self.log = tk.Text(frame, wrap='word', bg=LOG_BG, fg=LOG_FG, insertbackground=LOG_FG, borderwidth=0,
                           padx=10, pady=8, font=('DejaVu Sans Mono', 9))
        sb = ttk.Scrollbar(frame, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.log.tag_config('fail', foreground='#f87171')
        self.log.tag_config('ok', foreground='#4ade80')
        self.log.tag_config('warn', foreground='#fbbf24')
        self.log.tag_config('head', foreground='#93c5fd', font=('DejaVu Sans Mono', 9, 'bold'))
        self.log.tag_config('stop', foreground='white', background=RED, font=('DejaVu Sans Mono', 10, 'bold'))
        self.redraw()

    def set_pill(self, text, colour):
        self.pill.config(text=f'  {text}  ', bg=colour)

    def show_ask(self):
        if self.debug.get():
            self.ask.master.pack(fill=tk.X, pady=(0, 10), before=self.log_card)
        else:
            self.ask.master.pack_forget()

    # ------------------------------------------------------------------ speed
    def set_speed(self, v, live=False):
        v = round(max(SPEED_MIN, min(SPEED_MAX, float(v))), 2)
        if not live:
            self.speed_var.set(v)
        contact = min(CONTACT_MAX, self.base_contact * v / self.base_speed)
        self.speed_lbl.config(text=f'{v:.2f}')
        self.contact_lbl.config(text=f'contact moves {contact:.2f}' + ('  (fast!)' if v > 0.5 else ''))
        if getattr(self, '_speed_job', None):
            self.root.after_cancel(self._speed_job)
        self._speed_job = self.root.after(150, lambda: self.write_speed(v))   # once the slider rests

    def write_speed(self, v):
        self._speed_job = None
        if abs(v - getattr(self, '_written', -1)) < 1e-6:
            return
        try:
            write_speed(self.speed_file, v)
        except OSError as e:
            self.write(f'could not write the speed file: {e}\n', 'fail')
            return
        self._written = v
        if self.running and self.job == 'spice':
            self.write(f'speed set to {v:.2f}: from the next move\n', 'head')

    # ------------------------------------------------------------------ emergency stop
    def make_soft_stop(self):
        try:
            from helpers.estop import SoftStop
            self.soft_stop = SoftStop(node_name='spice_recipe_estop')
        except Exception as e:                       # no ROS here: only the run's own stop works
            self.out.put(('text', f'\n(software e-stop over ROS not available: {e}; the stop button '
                                  'still stops the run, which cancels its own move)\n'))

    def emergency_stop(self):
        self.estopped = True
        self.send('\x1b')                            # the run: cancel its move, end, arm stays
        threading.Thread(target=self._cancel_all, daemon=True).start()
        self.write('\n*** EMERGENCY STOP: cancelling every arm motion ***\n', 'stop')
        self.set_pill('E-STOP', RED)
        self.banner_lbl.config(text='EMERGENCY STOP: arm motion cancelled, the arm holds where it is. '
                                    'The run ends and leaves the arm (and any jar it holds) there. '
                                    'Check the cell, then Reset or bring the arm home.')
        self.banner.pack(fill=tk.X, pady=(0, 10), before=self.log_card)
        self.state_lbl.config(text='Emergency stop.')
        self.start_btn.config(state=tk.DISABLED)
        self.scan_btn.config(state=tk.DISABLED)
        self.root.bell()

    def _cancel_all(self):
        if self.soft_stop is None:
            return
        from helpers.estop import describe
        with self.stop_lock:
            try:
                res = self.soft_stop.stop()
            except Exception as e:
                self.out.put(('text', f'software e-stop failed: {e}\n'))
                return
        self.out.put(('text', 'e-stop: ' + describe(res) + '\n'))

    def reset_estop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.state_lbl.config(text='The run is still ending ...')
            return
        self.estopped = False
        self.banner.pack_forget()
        self.set_pill('Idle', '#374151')
        self.start_btn.config(state=tk.NORMAL)
        self.scan_btn.config(state=tk.NORMAL)
        self.state_lbl.config(text='Reset. Start carries on from the first spice not done.')

    def go_home_now(self):
        if self.proc is not None and self.proc.poll() is None:
            self.state_lbl.config(text='The run is still ending ...')
            return
        self.estopped = False
        self.banner.pack_forget()
        args = [sys.executable, os.path.join(ROOT, 'run_task.py'), '--go-home', '--resume',
                '--speed-file', self.speed_file, '--speed', f'{self.speed_var.get():.2f}']
        self.write('\n===== home: back out, up, home =====\n', 'head')
        self.state_lbl.config(text='Bringing the arm home safely ...')
        self.set_pill('Going home', AMBER)
        self.busy(True)
        self.launch(args, 'home')

    def open_gripper(self):
        """Open the fingers where the arm is (after a failure left the jar in the hand)."""
        if self.running or (self.proc is not None and self.proc.poll() is None):
            self.state_lbl.config(text='A run is going: end it first, then open the gripper.')
            return
        if not self.confirm('Open gripper', 'Open the gripper where the arm is now?\n\n'
                            'If the jar is in the hand it FALLS: hold it first.'):
            return
        args = [sys.executable, os.path.join(ROOT, 'run_task.py'), '--open-gripper']
        self.write('\n===== open the gripper =====\n', 'head')
        self.state_lbl.config(text='Opening the gripper ...')
        self.set_pill('Opening gripper', AMBER)
        self.busy(True)
        self.launch(args, 'open')

    # ------------------------------------------------------------------ recipe list
    def shake_count(self):
        """The Shakes box, 1-20 (the default when it does not hold a number)."""
        try:
            return max(1, min(20, int(self.shake_var.get())))
        except (ValueError, tk.TclError):
            return self.default_shakes

    def shakes_changed(self):
        """The Shakes box changed: the selected recipe lines take it (not during a run)."""
        if self.running:
            return
        sel = self.recipe.curselection()
        if not sel:
            return
        n = self.shake_count()
        if all(self.shakes[i] == n for i in sel):
            return
        for i in sel:
            self.shakes[i] = n
        self.redraw()
        for i in sel:
            self.recipe.selection_set(i)

    def recipe_picked(self):
        sel = self.recipe.curselection()
        if sel:
            self.shake_var.set(str(self.shakes[sel[0]]))

    def add(self):
        if self.running:
            return
        for i in self.avail.curselection():
            name = self.avail.get(i)
            if name not in self.spices:            # "? (label not read)", "(scanning ...)"
                continue
            self.items.append(name)
            self.status.append('')
            self.shakes.append(self.shake_count())
        self.redraw()

    def fill_avail(self, names, title, unread=0):
        self.avail.delete(0, tk.END)
        for n in names:
            self.avail.insert(tk.END, n)
        for _ in range(unread):
            self.avail.insert(tk.END, '? (label not read)')
            self.avail.itemconfig(tk.END, foreground='grey')
        self.avail_title.config(text=title)

    def remove(self):
        if self.running:
            return
        for i in reversed(self.recipe.curselection()):
            del self.items[i], self.status[i], self.shakes[i]
        self.redraw()

    def move(self, d):
        if self.running:
            return
        sel = self.recipe.curselection()
        if not sel:
            return
        i, j = sel[0], sel[0] + d
        if not 0 <= j < len(self.items):
            return
        self.items[i], self.items[j] = self.items[j], self.items[i]
        self.status[i], self.status[j] = self.status[j], self.status[i]
        self.shakes[i], self.shakes[j] = self.shakes[j], self.shakes[i]
        self.redraw()
        self.recipe.selection_set(j)

    def clear(self):
        if not self.running:
            self.items, self.status, self.shakes = [], [], []
            self.redraw()

    def redraw(self):
        self.recipe.delete(0, tk.END)
        for k, (n, st) in enumerate(zip(self.items, self.status)):
            icon, colour = STATUS.get(st, ('', TEXT))
            self.recipe.insert(tk.END, f' {k + 1}. {n} ×{self.shakes[k]}' + (f'   {icon} {st.lower()}' if st else ''))
            self.recipe.itemconfig(tk.END, foreground=colour)
        done = sum(1 for s in self.status if s == 'done')
        self.spice_bar.config(maximum=max(1, len(self.items)), value=done)
        self.spice_txt.config(text=f'{done} of {len(self.items)} done' if self.items else 'empty')

    # ------------------------------------------------------------------ scan
    def rescan(self):
        if self.running or self.estopped:
            return
        self.fill_avail([], 'On the rack: looking ...')
        self.avail.insert(tk.END, '(scanning ...)')
        self.scan_text = ''
        args = [sys.executable, os.path.join(ROOT, 'run_task.py'), '--scan', '--speed-file', self.speed_file,
                '--speed', f'{self.speed_var.get():.2f}']
        if self.dry.get():
            args.append('--dry-run')
        self.write('\n===== scan: which spices are on the rack =====\n', 'head')
        self.state_lbl.config(text='Looking at the rack (the arm goes to the survey pose) ...')
        self.set_pill('Scanning', ACCENT)
        self.busy(True)
        self.launch(args, 'scan')

    def scan_ended(self, code):
        found = None
        for line in self.scan_text.splitlines():
            if line.startswith('SCAN_RESULT '):
                try:
                    found = json.loads(line[len('SCAN_RESULT '):])['lids']
                except (ValueError, KeyError):
                    pass
        if code != 0 or found is None:
            self.fill_avail(self.spices, 'Spices (scan failed: all known)')
            self.finish('The scan failed (see the log): all known spices listed. Fix it and Rescan, '
                        'or pick anyway.', 'fail')
            return
        names = [f['label'] for f in found if f['label']]
        unread = sum(1 for f in found if not f['label'])
        self.fill_avail(names, f'On the rack ({len(found)} jar{"s" if len(found) != 1 else ""})', unread)
        msg = (f'Found: {", ".join(names) or "no readable labels"}' +
               (f'; {unread} label(s) not read (turn them to face up, Rescan)' if unread else '') +
               '. Pick spices, then Start.')
        self.finish(msg, 'ok' if names else 'fail')

    # ------------------------------------------------------------------ running
    def start(self):
        if self.running or self.estopped:
            return
        if not self.items:
            self.state_lbl.config(text='The recipe is empty: add spices first.')
            return
        self.status = [s if s == 'done' else '' for s in self.status]
        if all(s == 'done' for s in self.status):        # all done: a new round
            self.status = [''] * len(self.status)
        self.busy(True)
        self.next_spice()

    def next_spice(self):
        todo = [i for i, s in enumerate(self.status) if s != 'done']
        if not todo:
            self.redraw()
            self.finish('Recipe done: every spice poured and back in the rack.', 'ok')
            return
        self.current = i = todo[0]
        spice = self.items[i]
        self.status[i] = 'running'
        self.redraw()
        self.step_bar.config(value=0)
        self.step_txt.config(text='starting ...')
        args = [sys.executable, os.path.join(ROOT, 'run_task.py'), '--spice', spice] + MODES[self.mode.get()]
        if not MODES[self.mode.get()]:                   # shake mode: this spice's number of shakes
            args += ['--shakes', str(self.shakes[i])]
        args += ['--speed-file', self.speed_file, '--speed', f'{self.speed_var.get():.2f}']
        if self.go_home.get():
            args.append('--home')
        if self.dry.get():
            args.append('--dry-run')
        self.write(f'\n===== {spice} ({i + 1}/{len(self.items)}): {" ".join(args[2:])} =====\n', 'head')
        self.state_lbl.config(text=f'Running {spice} ({i + 1} of {len(self.items)})')
        self.set_pill(f'Running {spice}', ACCENT)
        self.launch(args, 'spice')

    def launch(self, args, job):
        self.job = job
        self.master, slave = pty.openpty()
        self.proc = subprocess.Popen(args, stdin=slave, stdout=slave, stderr=slave, cwd=ROOT,
                                     start_new_session=True, env=dict(os.environ, PYTHONUNBUFFERED='1'))
        os.close(slave)
        threading.Thread(target=self.reader, args=(self.master, self.proc), daemon=True).start()

    def busy(self, on):
        self.running = on
        for b in (self.pause_btn, self.cont_btn, self.stop_btn):
            b.config(state=tk.NORMAL if on else tk.DISABLED)
        for b in (self.start_btn, self.scan_btn):
            b.config(state=tk.DISABLED if on or self.estopped else tk.NORMAL)
        self.open_btn.config(state=tk.DISABLED if on else tk.NORMAL)
        self.shake_box.config(state=tk.DISABLED if on else tk.NORMAL)

    def pause(self):
        self.send(' ')
        self.set_pill('Paused', AMBER)

    def carry_on(self):
        self.send('\n')

    def reader(self, fd, proc):
        while True:
            try:
                ready, _, _ = select.select([fd], [], [], 0.2)
                if ready:
                    data = os.read(fd, 4096)
                    if not data:
                        break
                    self.out.put(('text', data.decode(errors='replace')))
                elif proc.poll() is not None:
                    break
            except OSError:
                break
        proc.wait()
        self.out.put(('exit', proc.returncode))

    def poll(self):
        try:
            while True:
                kind, val = self.out.get_nowait()
                if kind == 'text':
                    self.handle_text(val)
                else:
                    self.run_ended(val)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def handle_text(self, text):
        text = ANSI.sub('', text).replace('\r\n', '\n').replace('\r', '')
        if self.job == 'scan':
            self.scan_text += text
        for m in STEP_LINE.finditer(text):
            n, name = int(m.group(1)), m.group(2)
            self.step_bar.config(value=n - 1)
            self.step_txt.config(text=f'{n}/8 {STEP_TITLES.get(name, name)}')
        if '----- step 8/8' in text or 'All steps done' in text:
            self.step_bar.config(value=8)
        if not self.estopped and self.running:
            if 'PAUSED' in text:
                self.set_pill('Paused', AMBER)
            elif 'carrying on' in text and self.job == 'spice':
                self.set_pill(f'Running {self.items[self.current]}', ACCENT)
        *lines, self.partial = (self.partial + text).split('\n')
        for line in lines:
            self.run_line(line)
        tail = self.partial.strip()
        asking = tail.endswith('[y/N]')
        if asking and not self.prompt:
            self.prompt = True
            if self.estopped or not self.debug.get():    # automatic: the safe answer
                self.write(f'  ? {tail[:-5].strip()} -> No (answered automatically, the safe choice)\n', 'head')
                self.answer('n')
                return
            self.question.config(text=tail)
            self.yes_btn.config(state=tk.NORMAL)
            self.no_btn.config(state=tk.NORMAL)
            self.root.bell()
            self.root.deiconify()

    def answer(self, key):
        if not self.prompt:
            return
        self.prompt = False
        self.question.config(text='(nothing)')
        self.yes_btn.config(state=tk.DISABLED)
        self.no_btn.config(state=tk.DISABLED)
        self.send(key + '\n')

    def send(self, keys):
        if self.master is not None and self.proc is not None and self.proc.poll() is None:
            try:
                os.write(self.master, keys.encode())
            except OSError:
                pass

    def stop(self):
        """End run: like q in the terminal (the run stops, goes home with "go home"); twice: Ctrl-C."""
        if self.proc is None or self.proc.poll() is not None:
            return
        if self._stopping:
            os.killpg(self.proc.pid, signal.SIGINT)
        else:
            self._stopping = True
            self.send(' ')                      # pause first (cancels the move in progress) ...
            self.root.after(300, lambda: self.send('q'))   # ... then stop the run
        self.state_lbl.config(text='Ending the run ... (End run again = Ctrl-C)')

    def run_ended(self, code):
        self._stopping = False
        if self.partial.strip():
            self.run_line(self.partial)
        self.partial = ''
        if self.master is not None:
            try:
                os.close(self.master)
            except OSError:
                pass
            self.master = None
        self.answer_clear()
        job, self.job = self.job, None
        if job == 'scan':
            self.scan_ended(code)
            return
        if job == 'open':
            self.finish('The gripper is open.' if code == 0 else 'The gripper did not open (see the log).',
                        'ok' if code == 0 else 'fail')
            return
        if job == 'home':
            self.finish('The arm is home.' if code == 0 else 'Could not get home (see the log): use spice jog '
                        'or the Kinova app.', 'ok' if code == 0 else 'fail')
            return
        i = self.current
        if self.estopped:
            self.status[i] = 'STOPPED'
            self.redraw()
            self.busy(False)
            self.proc = None
            self.write(f'----- {self.items[i]}: stopped (emergency stop); the arm stays where it is\n', 'stop')
            return
        if code == 0:
            self.status[i] = 'done'
            self.redraw()
            self.write(f'----- {self.items[i]}: done\n', 'ok')
            self.next_spice()
        else:
            self.status[i] = 'FAILED'
            self.redraw()
            self.finish(f'{self.items[i]} FAILED (see the log). Fix it, then Start carries on from it '
                        '(or remove it from the recipe).', 'fail')

    def answer_clear(self):
        self.prompt = False
        self.question.config(text='(nothing)')
        self.yes_btn.config(state=tk.DISABLED)
        self.no_btn.config(state=tk.DISABLED)

    def finish(self, msg, tag):
        self.busy(False)
        self.proc = None
        self.state_lbl.config(text=msg)
        if not self.estopped:
            self.set_pill({'ok': 'Done', 'fail': 'Stopped'}.get(tag, 'Idle'), GREEN if tag == 'ok' else
                          (RED if tag == 'fail' else '#374151'))
        self.write(msg + '\n', tag)

    def run_line(self, line):
        """One complete line of a run's output: kept for both views, shown in the current one."""
        tag = ('fail' if 'FAILED' in line else 'warn' if 'WARNING' in line else
               'stop' if 'EMERGENCY' in line else None)
        short, stag = compact(line)
        self.add_entry((line + '\n', tag, None if short is None else short + '\n', stag))

    def write(self, text, tag=None):
        """The window's own messages: in both views."""
        self.add_entry((text, tag, text, tag))

    def add_entry(self, entry):
        self.lines.append(entry)
        if len(self.lines) > 50000:
            del self.lines[:10000]
        if self.log_file is not None:
            try:
                self.log_file.write(entry[0])
            except OSError:
                pass
        self.show(entry)
        self.log.see(tk.END)

    def show(self, entry):
        full, tag, short, stag = entry
        if self.full_log.get():
            self.log.insert(tk.END, full, tag)
        elif short is not None:
            self.log.insert(tk.END, short, stag)

    def rerender(self):
        self.log.delete('1.0', tk.END)
        for entry in self.lines:
            self.show(entry)
        self.log.see(tk.END)

    def quit(self):
        if self.proc is not None and self.proc.poll() is None:
            self.state_lbl.config(text='A run is still going: End run (or emergency stop) first.')
            return
        if self.soft_stop is not None:
            try:
                self.soft_stop.close()
            except Exception:
                pass
        shutil.rmtree(self.speed_dir, ignore_errors=True)
        if self.log_file is not None:
            self.log_file.close()
        self.root.destroy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=os.path.join(ROOT, 'config', 'real.yaml'))
    p.add_argument('--no-scan', action='store_true', help='do not look at the rack first: list every known spice')
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    root = tk.Tk()
    RecipeApp(root, cfg, scan=not args.no_scan)
    root.mainloop()


if __name__ == '__main__':
    main()
