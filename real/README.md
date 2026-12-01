# Spice task on the real Kinova Gen3 Lite

The tran branch's sim task (`rbe595_manipulation/steps/`: grasp, regrasp, return) on the real
arm and wrist RealSense D405. What changed from the sim:

| | Sim (tran) | Real (here) |
|---|---|---|
| Salt jar | cap AprilTag 0-5 | no tag: picked by its paper label (OCR, see *Which jar*; `--index N` for the old ID way), its round lid found with **Hough circles** on the colour image seen top-down at the lid height (like main's `circle_detector.py`; works on a shiny lid with no depth), the depth as a fallback |
| Rack | tags 6, 7 | tags 6, 7 (same) |
| Regrasp stand | tag 8 | tag 8 only (no Hough): the jar's place = tag + the stand's shape |
| Motion | `ArmMoveClient` (MoveGroup) | HW7 `helpers/robot_motion.py` `ArmMover`: straight lines with `compute_cartesian_path`, free moves with RRTConnect |
| Bringup | Gazebo launch | HW7 `bringup_robot.launch.py` / `bringup_camera.launch.py` (copied from `rbe_vbm_test`) |
| Hand-eye | sim mount | HW7 calibration (`config/real.yaml` `hand_eye`), published by `helpers/hand_eye_tf.py`; camera **outside** or **inside** the gripper found by itself (see below) |

`helpers/` and `launch/` are copies of your HW7 code (`rbe_vbm_test` / `grasp_perception/helpers`),
pointed at `config/real.yaml` instead of `views.yaml`. The task itself is in `spice_task/`:

| File | What it does |
|---|---|
| `steps.py` | the 8 steps, every motion asked first |
| `lid_detector.py` | colour image warped top-down onto the lid-height plane -> `cv2.HoughCircles` (depth only to drop circles at the wrong height, e.g. empty pockets); fallback: depth height map -> lid mask -> Hough |
| `reference.py` | "is the jar in the pocket?": the pocket now vs reference pictures (empty / with jar), compared top-down |
| `tags.py` | tag36h11 detection; flat tags get their yaw from the corners on the measured plane |
| `task_poses.py` | every end-effector pose (port of tran's `poses.py`) |
| `io_node.py` | ROS: colour, aligned depth, TF, gripper action, finger joint |

## Steps

| Step | What happens | Reference |
|---|---|---|
| 1 find_jar | survey pose: tags 6, 7, 8 and the lid; camera over the stand: tag 8 close up, look-move-look until it stops moving, + "stand empty" picture; the bowl (Hough + depth, then from right above it); camera over the lid, measure, move, until within 1.5 mm; "slot with jar" picture | tags, lid |
| 2 grasp_top | down, close, check the fingers, up; camera over the slot: it must be empty now ("slot empty" picture) | lid, pictures |
| 3 place_on_stand | carry over the stand pocket, lower, let go, back up; jar there? ("stand with jar" picture) | tag 8, pictures |
| 4 regrasp_side | slide back top-down, turn side-on, come in level, close, lift; from straight out of the base if the arm can reach that, else 30/60/90 deg round and/or a 6 cm stand-off (MoveIt IK picks) | tag 8 |
| 5 shake_over_bowl | up, carry the side-held jar upright over the bowl (its grasp point `pour.above_rim` above the rim centre), tip it over by turning joint_6 only (`pour.tilt_deg`, whichever way MoveIt finds collision-free and joint_6's +-149 deg allows), shake `pour.cycles` times (`--shakes N` for one run; the recipe window sets it per spice) +- `pour.shake_deg`, upright again. Tipped past 90 deg the wrist camera swings below the hand, so the hand goes higher than `above_rim` when needed to keep the camera box `pour.camera_clear` (2 cm) above the rim (the log says by how much). MoveIt's bowl: a cylinder from the measured rim down by `bowl.height` (37 mm, measured by hand). A run with step 5 stops in step 1 (hand empty) if no bowl was found | bowl (step 1) |
| 6 return_to_stand | (after step 5: carry it back above the stand first) lower into the pocket, let go, back out, turn top-down; jar there? | tag 8, pictures |
| 7 regrasp_top | top grasp in the stand | tag 8 |
| 8 return_to_rack | back over its slot, lower, let go, back up; jar there? | slot from step 1, pictures |

Any failed check (lid not seen, not seated, fingers closed on nothing) stops the run with the
reason. The state (where the jar, rack and stand are) is saved after every step in
`captures/<time>/state.json` with a picture of every look, so you can fix something and go on
with `--resume`.

## Camera mount: outside or inside (automatic)

The D405 can sit on either side of the gripper ("outside" = HW7: at home, on the side away from
the robot; "inside" = turned 180 deg about the gripper axis). You do not have to set this:

1. The rack's tags (6, 7) and the stand's tag 8 always face the arm. If, with the current
   `hand_eye`, the rack comes out facing away from the robot (or the stand pocket lands on the
   robot's side of tag 8), the camera must be mounted the other way round.
2. Step 1 and `spice vision` then switch the hand-eye TF live (`helpers/hand_eye_tf.py`, topic
   `/spice/hand_eye_mount`), print `camera mount: ... (switched automatically)`, and rewrite the
   `hand_eye: *outside` / `*inside` line in `config/real.yaml` so the next run starts right.
3. Every top-down pose (survey, over the lid, over the slot / stand) is picked so the camera is
   **outside** (away from the robot) when joint 6 can turn that far; the side grasp keeps the
   camera on top. If the tags still come out backwards after the switch, step 1 stops.

Check it in RViz: the white camera box must sit on the real camera, and in `spice vision` the
rack's +x should be about [1, 0] (pointing away from the robot).

## Before the first run

1. **Stick the tags** (tag36h11; `tags.sizes` is the **black square's** edge, not the sticker's: a 36 mm
   sticker with its white margin, as in the rack's pockets, is 28.8 mm black): 6 and 7 on the rack's front ledge (6 on the
   rack's left as seen from the arm, i.e. base +y), 8 on the stand's plate. On our stand the tag's
   +x (its right, red axis) points away from the column (`pocket_angle_deg: 180`; `spice vision`
   checks it). Put the stand so the **column does not hide its
   tag** from the survey pose (tag on the arm's side of the column).
2. **Measure** the lines marked `MEASURE` in `config/real.yaml`: jar height and lid diameter,
   tag sizes, `gripper.holding_max` (close on the jar, read `right_finger_bottom_joint` in
   `ros2 topic echo /joint_states`; set it ~0.1 above that).
3. The camera runs at 1280x720, 15 fps (`spice.sh` / `bringup_camera.launch.py`; the D405's own
   default, 848x480, makes the tags ~25 px wide from the survey pose and their size check flaky).
   Another: `CAMERA_PROFILE=848x480x30 spice ...`.

## Run

New computer? Once: `real/install.sh` (apt packages + builds the Kinova driver from the repo's
`underlay_ws` submodule). Nothing from HW7 is needed: `helpers/` and `launch/` are copies.

Check everything is installed and plugged in (robot reachable, D405 on USB):

```bash
real/spice.sh check
```

Shortcut for the current terminal only (nothing is written to `~/.bashrc`; close the terminal
or run `spice_off` and it is gone). It also sources ROS and the Kinova driver, so `ros2 ...` works:

```bash
source real/activate.sh
```

Each command below sources ROS and the Kinova driver, starts the robot (the arm goes **home**)
and the camera in the background, waits for them, runs, and stops them at the end or on Ctrl-C.
Logs: `real/captures/logs/`. Go one level at a time.

| Command | What it does |
|---|---|
| `spice vision` | level 0, no motion: tags 6, 7, 8, cyan predicted stand pocket, yellow lids, their labels and the target lid (`q` quit, `s` save) |
| `spice dry` | no motion: what it sees + every pose it would go to |
| `spice level1` | level 1: pick the jar out of the rack, put it back (steps 1, 2, 8) |
| `spice full` | the whole task, steps 1-8 with the shake over the bowl (`spice full --steps 1-4,6-8`: without it) |
| `spice recipe` | looks at the rack, lists the spices there; pick them in order, Start runs the whole task for each, with a speed slider and an EMERGENCY STOP button (see *Recipe window*) |
| `spice estop` | software emergency stop from any terminal: cancels every motion goal on the arm (MoveIt and the trajectory controller), so it holds where it is. Works even if the run hangs. Not a safety-rated stop: keep the hardware e-stop in reach |
| `spice pourtest` | the whole task, but step 5 tips slowly until you press a key when it pours; the angle goes to `real/data/pour_tests.csv` (see *Pour test*) |
| `spice resume 4,6,7,8` | carry on from the last run's saved state after fixing a failure |
| `spice home` | get the arm home safely from where a run stopped: open (if empty), back out along the approach (holding the jar: straight up), up to z 0.25, then a planned move home. A failed step, `q` after a pause or Ctrl-C asks the same (`[y/N]`), and the robot bringup does it too before its own home move |
| (automatic, step 1) find the bowl | no tag, so found anywhere on the table by its rim (`spice_task/bowl.py`): the survey picture is warped onto a horizontal plane (rim = true circle), `cv2.HoughCircles` finds circles of `bowl.diameter_range`, and the depth decides which is a bowl (rim raised `min_height` above the table, inside `min_depth` lower than the rim; a printed ring, plate or lid is not). The rim height is measured and the warp redone at it. Then the camera goes right above it and measures again with the whole rim in view. Kept in the state (`bowl`: rim centre + radius) for pouring, drawn in RViz and put in MoveIt's scene. Not seen: step 1 goes on with a warning (set `bowl_look`, or put it in the survey view) |
| (automatic) look again before every contact | a grasp can nudge the stand or the rack, so the task measures again right before it touches anything: step 3 and 4 and 7: tag 8 from above the stand (look-move-look; from above the tag if the cup hides a corner); step 4 and 7: the jar's lid (Hough), and it stops if the lid is more than `checks.seat_tolerance` (10 mm) off the pocket or low (jar tilted / on the rim); step 2 when resumed (not straight after step 1): rack tags 6 and 7, then the jar's lid in the slot, with the same tilt stop; step 8: rack tags 6 and 7 again (wrist turned so the held jar does not hide one), and the slot moves with the rack, but only if it moved more than `checks.rack_moved_min` (10 mm): from that pose the tags read 2-5 mm off every run with the rack untouched, and following that noise put the jar on the rim of a pocket with 1 mm of play, so a smaller reading keeps the slot where step 1 saw the jar in it. The log says how far each moved |
| `spice open` | open the gripper where the arm is, nothing else moves (no camera needed). For a jar left in the hand after a failure: **hold it, it falls**. The last run's saved state then says the hand is empty (`run_task.py --open-gripper`; the recipe window's **Open gripper** button does the same) |
| `spice jog` | move the arm by hand from the terminal (no camera needed): `3 +10` = joint 3 by +10°, `z +2` = hand up 2 cm, `open`/`close`, `home`, `save survey` = write the current pose into `config/real.yaml` |
| `spice bringup` | only robot + camera, e.g. to keep them up between runs; then `NO_BRINGUP=1 spice level1` in another terminal |

(Without `activate.sh`: `real/spice.sh vision` etc. from the repo root.) Extra arguments go to the task:
`spice full --index 1 --home`.

**Before a run: is everything in view?** Step 1 starts from the `survey` pose (`config/real.yaml`:
home 5 cm higher; home if that is out of reach). From there it needs the target jar's lid and
label (else it stops), should see rack tags 6 and 7, stand tag 8 and the bowl. Check with
`spice vision --pose survey`: everything found is drawn. Partly in view is fine. If a rack tag
is missed (the front row of jars, seen at an angle, can hide them), the camera looks again from
above the rack's front ledge. If the bowl's rim is cut off at the picture's edge, the camera moves
over it and looks again. Stand tag not seen: `stand_look` if set, else step 1 stops.
Move the survey with `spice jog`, then `save survey`.

**Speed:** `speed: 0.3` for moves through free space, `speed_contact: 0.1` for the moves onto,
into and out of something (grasps, lifting out, putting in, backing off). `--speed 0.5` runs at
another free-space speed; contact moves keep their ratio (a third), capped at 0.25, and free moves
at 0.8 (`helpers/live_speed.py`). `--speed-file PATH` reads `{"speed": s}` from that file before
each move, so it can change during a run (the recipe window's slider does this); a move already
running keeps the speed it was planned with. Every move with the jar in the hand (carries, straight-line moves, the tip and shake) goes at `speed_carry` (0.2) at most, even with the slider up: a joint move at the free speed swung a side-held jar out of the fingers on the way back from the bowl, and a look move over the empty rack slot let a top-held jar slide. **Keeping it squeezed:** closed on a jar the Gen3 lite fingers stop at ~0.75 and then ease open by themselves to ~0.666 within ~10 s (arm still; `spice griptest` shows it), a grip the jar tips in; the same close command again does nothing, a changed one squeezes again. So while the jar is held a close goal goes out every `gripper.resqueeze_period` (1 s), alternating `gripper.closed` and `gripper.resqueeze_alt` (`spice_task/grip_keeper.py`), paused for the task's own gripper commands. **Holding the jar:** the gripper stops when the fingers stall on the jar and then only holds that position, so a jar that slips out leaves the finger reading unchanged. Before and after every carry the task therefore closes the gripper again: that squeezes it fresh, and if the fingers now close all the way, the jar is gone and the run stops right there (`the jar is no longer in the hand ...`). (A straight line the controller side stops part way, MoveIt -7, is planned again once from where the arm stopped.) Right after each lift out of a pocket (steps 2, 4, 7) the fingers are read again: pushed open more than `gripper.lift_open` since they closed = the jar tipped in them on the way up, so it is put back in the pocket, let go and the step stops (`the jar tipped in the fingers as it was lifted ...`). If a re-close stops more than `gripper.turned_open` wider than at the grasp, the jar has tipped in the fingers: a WARNING, not a stop (placing looks at the lid and re-seats a crooked jar). **Putting the jar into a
pocket (steps 3, 8):** lowered all the way in (slowly), let go 4 mm above the floor
(`motion.place_drop`; dropping it from the mouth, `release_above_mouth`, tilted it). Then the lid seen in the pocket decides whether it is in (within 5 mm of the axis: in; up to
10 mm: in, logged as a bit off; more: the step stops). Step 7, the grasp the jar is inserted into
the rack with, holds it on the glass body (`jar.insert_grasp_below_top`, 25 mm below the top) so it
cannot pivot in the fingers; step 2 still picks it at the lid (15 mm).

**Runs are automatic: no `[y/N]` before each move. Press any key to PAUSE**: the move in progress
is cancelled, so the arm stops where it is, and nothing new starts. Then **Enter** (or space, `c`)
carries on: the stopped move is planned again from where the arm is. **`q`** stops the run, like
Ctrl-C (which also cancels the move in progress now). **`x`** (after a pause) stops the run and
leaves the arm where it is: no going home, even with `--home`. **Esc** at any time is an emergency
stop: the move is cancelled and the run ends at once, arm left where it stopped (also during the
pour test). After a stop or a failed step it asks
whether to go home safely (`--home`: goes without asking). Letting go of the jar is always asked,
never automatic. `--ask` brings back a `[y/N]` before every move (`spice full --ask`); keep a hand
on the e-stop either way (`helpers/key_pause.py`, test: `python3 real/test/test_key_pause.py`).

The stand pocket (cyan circle in `spice vision`) is **tag 8 + a fixed offset** from the config:
`stand.tag_to_pocket` (58 mm, from the CAD) along the tag's red axis turned by
`stand.pocket_angle_deg` (180: on our stand the red axis points away from the column). `spice vision`
also finds the cup itself (magenta circle) and prints `stand cup measured: tag_to_pocket ...,
pocket_angle_deg ...`. If the cyan circle is off the cup, copy those two numbers into
`config/real.yaml`. The jar checks compare pictures (`captures/<run>/*compare_*.png` shows
empty / with jar / now side by side).

The Kinova driver is looked for in `$KORTEX_WS`, then `underlay_ws/install`, then
`~/kortex_ws/install`.

**Next levels (not done yet):**

- Level 4: step 5, shake over the bowl (in: the bowl from step 1, `pour:` in `config/real.yaml`).
- Per-spice amounts: tilt -> grams for each spice from `spice pourtest` data plus a scale.

## Which jar: labels (default) or ID

Each jar has a paper label with its name ("salt", "pepper", ...). In step 1 the survey picture's
labels are read with OCR (`helpers/spice_ocr.py`: CRNN text recognizer, every known name scored in
all 4 rotations; model `real/models/crnn_en.onnx`, 33 MB, downloaded on first use and not in git).
`spice_task/labels.py` gives each label to the lid it sits on (within `labels.max_dist`, 5 cm, on the
lid plane) and picks the target:

| Mode | How | Picks |
|---|---|---|
| label (default) | `spice level1`, `spice full --spice pepper` | the lid whose label reads the spice (`labels.spice` in `config/real.yaml`, salt). None or two match: step 1 stops and says what it read. One lid in view and its label not read: that lid, with a warning |
| ID | `spice level1 --index 1` | lid N in reading order (rows top to bottom, left to right in the image; the numbers are in the log's `lids at height` line and in `spice vision`'s `lids:` line); labels only shown |

`spice vision` shows the labels (green: read and on a lid, orange: read but on no lid; text it cannot
read is not drawn) and the target lid (green circle); the top text says `lids: 0 oregano, 1 cumin, ...`.
`--captions` writes `lid N <spice> / z` under each lid too (`labels.captions: true` in the config: also
in the task's pictures). `--spice NAME`, `--index N` and `--no-labels` work there too. The names a label can read are `labels.spices`; add a new spice there (a-z, 0-9 only).
Tests: `python3 -m pytest real/test/test_labels.py real/test/test_spice_ocr.py`.

## Recipe window

```bash
spice recipe
```

Starts the robot and camera, then opens a window. First the arm looks at the rack (survey pose,
`run_task.py --scan`: every lid's label read) and the left list shows only the spices that are
there (a label it could not read shows as a grey `?`: turn it to face up and **Rescan rack**). Pick
spices from that list (double-click or **Add**) into the recipe, order them with **Up / Down**, choose what each run does (shake, pour
test, or no pouring), and **Start**. Each spice is one whole run of the task (steps 1-8 with
`--spice NAME`), one after the other; the list shows ▶ running, ✓ done, ✗ failed, ■ stopped, with
a recipe and a step (1-8) progress bar above the log.

Runs are fully automatic: a run that goes well asks nothing. The only questions come after a
failure ("the jar is in the hand: let go of it here before going home?", and "bring the arm home?"
when "go home" is off); the window answers them **No** (carry the jar home, never drop it where the
arm stopped). Tick "debug mode" to get **Yes / No** buttons for
them instead. **Pause** stops the arm where it is, **Continue** carries on, **End run** ends the
run (then home if "go home" is ticked; twice: like Ctrl-C). A failed spice stops the recipe;
**Start** again carries on from it. "go home after each spice" (on by default) passes `--home`;
"dry run" checks a recipe with no motion.

**Shakes (how much of each spice):** the **Shakes** box (1-20, default `pour.cycles` = 3) goes with
the next **Add**; select recipe lines and change it to change theirs. The recipe shows it as
`salt ×3`, and each run gets `--shakes N` (shake mode only; the pour test and "no pouring" ignore it).

**Open gripper** (next to End run, only when nothing runs): asks first, then opens the fingers where
the arm is, nothing else moves (`run_task.py --open-gripper`). For when a failure left the jar in
the hand at home: **hold the jar, it falls.**

**Speed:** the slider (0.05-0.8, presets Slow 0.15 / Normal 0.30 / Fast 0.50) sets the free-space
speed; the label shows what contact moves get (a third, at most 0.25). Every run gets it with
`--speed` and `--speed-file`, so moving the slider during a run changes it from the next move.

**EMERGENCY STOP** (the red button, or **Esc** anywhere in the window): the window cancels every
motion goal on the arm straight over ROS (`helpers/estop.py`, the same as `spice estop`) and sends
the run Esc, so it ends at once and leaves the arm, and any jar in the hand, where it stopped: no
going home, no letting go. The spice is marked ■ stopped, the recipe halts and Start stays locked.
A red banner offers **Bring arm home safely** (`spice home`) or **Reset**. It is a software stop:
keep a hand on the arm's hardware e-stop. Test: `python3 real/test/test_estop.py`.

**Log:** short by default: each step started (▶) and done (✓), the target jar, warnings (!),
failures (✗) with their fix, pauses, speed changes, going home. Tick **full log (debug)** for
every line (tag measurements, camera moves, ROS messages); it can be switched both ways at any
time. The full log of every window session is also saved in `real/captures/logs/recipe_<time>.log`.
Test (needs a display): `python3 real/test/test_recipe_gui.py`.

## Pour test: at what tilt does a spice start pouring?

First step towards a per-spice "tilt -> grams" table (e.g. salt 5 deg -> 1 g, parsley 15 deg -> 1 g):
find where each spice starts coming out.

```bash
spice pourtest                    # the whole task; step 5 is the test (salt by default; --spice NAME)
spice resume 5,6,7,8 --pour-test  # again, from a run that stopped with the jar held side-on
```

Step 5 then carries the side-held jar upright over the bowl, turns the wrist (joint_6 only) to
`pour.test_start_deg` (60) at once, then `pour.test_step_deg` (2) at a time, keeping still
`pour.test_dwell` (1.5 s) after each step. **Press any key the moment it pours**: it stops, measures the
tilt on joint_6, appends a line to `real/data/pour_tests.csv` (time, spice, `pour_angle_deg`, the
step settings, the run folder, an empty `notes` column for you), turns the jar upright and goes on
with steps 6-8. No key up to `pour.test_max_deg` (145): recorded with an empty angle (did not pour).
The angle is good to one step (it started between the last two commanded angles; the log says
which). Ctrl-C stops everything as usual. Keys only mean "it pours" during the tilting; before and
after it they pause the arm as usual.

## Shaker holes: where they are, so tipping pours

**Off for now** (`labels.holes: 'off'`): the jars are assumed to sit in the rack with their holes
the right way already. No hole looks, no wrist turn before the stand; step 5 tips whichever way
the wrist has room for. Set `labels.holes: dots` to turn on what is described below.

Tipping (step 5) rolls the jar about the gripper's approach axis, so the lid's lowest edge is
towards a finger, on the side the wrist turns to. Over the bowl joint_6 usually has room to turn
only one way (+-149 deg), and the jar is never turned or flipped in the hand. So:

1. **Step 1 / 2, jar in the rack:** with the camera right above the lid, the holes are found
   (`holes in the rack (dots): ...`) and, once it is gripped, kept in the hand's frame.
2. **Step 3, before the stand:** the jar is held top-down by the lid, so turning the wrist about
   vertical turns it in the air with nothing moving in the hand. Step 3 works out the usual step-4
   side grasp and the tip way joint_6 has room for over the bowl (MoveIt IK), and turns the wrist
   so the holes lie along that grasp's fingers on the side that goes down (`holes: wrist turned
   +70 deg before placing, ... tipping + puts them down`). Out of reach, or the holes not seen:
   the jar goes in the stand as it is (`... goes in the stand as it is`).
3. **Step 4:** the usual side grasp (the one step 3 turned the holes for first). The holes are
   looked at again only to set the tip way (`holes (seen): N deg off the finger axis; tipped +
   ...`; not seen: from step 3). Step 7 picks the jar up with the turned wrist, so it goes back in
   the rack facing as it was (label still out).

Two ways to find the holes, logged on one line (`text: ...; dots: ...; text and dots differ by N
deg`), pictures `*rack_holes.png` / `*stand_holes.png` (magenta = text, green = dots) and
`*_holes_dots.png` (the lid top-down: dots found green, other dark spots red):

* **text**: on our jars the holes are on the side of the lid "below" the label's text
  (`labels.holes_direction`); needs the label read.
* **dots**: the holes themselves (`spice_task/holes.py`): the picture warped onto the lid plane,
  small dark round spots (not the label, rim, hub or scratches), the darkest wedge of them. Found
  on 10 of 12 saved real pictures, every one pointing the right way (within ~20 deg); faint holes
  are sometimes missed (then the text is used).

`labels.holes` in `config/real.yaml`: `dots` (default: the dots, the text when none found),
`below_text` (the text only), `compare` (the text used, the dots only logged), `off` (no hole
looks, no wrist turn, either tip way). Tests: `python3 -m pytest real/test/test_holes.py`;
`test_holes_down` and `test_pour_wrist_room` in `real/test/test_offline.py`.

**Kept off the rack:** a side-grasp direction whose hand (wrist to fingertips, down at jar height) comes within
`motion.side_keepout` (60 mm) of the rack, or of any jar the survey saw on it (used even when
the rack tags were not seen), is skipped. The log then says `side grasp: kept off the rack:
skipped ...`. Test:
`test_side_keeps_off_rack` in `real/test/test_offline.py`.

## Seeing what the robot sees (RViz)

RViz opens by itself with the robot (`config/spice.rviz`; `RVIZ=false spice ...` to skip it):

| In RViz | What it is |
|---|---|
| the arm | live joint states; MoveIt's planned path is shown before each move |
| **Camera 3D (depth cloud)** | the D405's coloured point cloud in 3D, in place on the table |
| **Camera (live)** panel | the wrist camera picture |
| **What the code detected** panel | the last annotated picture: tags, cyan stand pocket, yellow lid circles |
| **MotionPlanning** | drag the orange goal arm (or set angles in its **Joints** tab), then **Plan & Execute**: moves the real arm |
| **camera (hand-eye)** | white D405-sized box + red arrow (its view): where the code thinks the camera is. It must sit on the real camera; if not, `hand_eye` in `config/real.yaml` is not your mount |
| **Scene geometry** (MotionPlanning) | the table (big flat box), the D405 box on the wrist, and once step 1 has measured them the rack (box), the regrasp stand (plate + column) and the bowl (cylinder): what MoveIt plans around (`scene:` in `config/real.yaml`, `helpers/scene.py`; like the sim's `scene_setup.py`) |
| **Spice task** markers | rack (blue box), tags (green), stand pocket (cyan), the salt jar (orange, "salt"), every lid seen (yellow), and the **next move** (green arrow to where the finger pads go, with what it is) |

The green arrow is drawn before the `[y/N]` prompt, so look at it in RViz before answering `y`.
The point cloud is heavy at 1280x720; untick it if RViz gets slow.

## Offline test

Planning without the robot: `FAKE_ROBOT=1 spice bringup` starts MoveIt (with Pilz), the planning
scene and RViz on a simulated arm that follows every command; drag the goal in RViz, or run
`spice jog`-style moves, and see where the arm goes. (Step 4 replayed this way from a real run's
stand position: side grasp from +30 deg, every free move by PTP, nothing below 3 cm.)

No ROS or robot needed: a ray-cast stand-in for the cell (`test/sim_world.py`) runs perception and
the whole step sequence for three rack slots. It moves the hand straight to each pose (no arm, no
MoveIt), so it cannot show collisions of the arm's links: those are MoveIt's job (`scene:`).

```bash
python3 real/test/test_offline.py
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Not ready: no TF base_link -> camera_color_optical_frame` | bringup_robot (hand-eye TF) or the camera is not running |
| `no lid-sized circle at height ...` | see the saved picture; with `--top-z` in `check_vision.py` try the real lid height; check `jar.lid_diameter` |
| `N lids seen; pick one with --index N` | more than one jar in view: pass `--index` |
| `the jar is not in the ... pocket` | the jar caught on the pocket lead-in, or a different light/shadow: look at `*compare_*.png`; check the stand offset with `spice vision` |
| `the rack comes out backwards` / the arm drives off to a wrong spot | normally switched by itself (see *Camera mount*). If it still says backwards after the switch: a tag is stuck the wrong way round, or the rack / stand really faces away from the arm; turn it to face the arm. To force a mount: `hand_eye: *inside` (or `*outside`) in `config/real.yaml` |
| `The robot driver is already running` | another `spice ...` terminal still has the robot up: run with `NO_BRINGUP=1 spice ...`, or Ctrl-C that one first. Never two bringups at once: the second driver takes the arm out of low-level servoing |
| `MoveIt says done, but the hand is N mm ... from the goal` | the arm ignored the move. Almost always: two bringups were running (`WRONG_SERVOING_MODE` in `captures/logs/robot.log`). Stop every spice terminal, then start one. Still there: power-cycle the arm |
| `tag 7: depth on it was off ...; used the height of the other tag(s)` | fine: the rack's two tags lie on one surface, so a tag with bad depth is measured at the other one's height |
| `Joint 'joint_3' ... outside bounds` / MoveIt error -26 / the arm does not go home | the arm is in Kinova's Retract pose (joint 3 at ~161 deg; MoveIt allows 149.5). Home at startup, the task and `spice jog` (`unwind`) now turn it back inside first; more than ~34 deg out: move it by hand (Kinova Web App, joint control) |
| a free move swings the arm somewhere odd | free moves are Pilz PTP (all joints in a straight line to the IK goal nearest the current joints) and only then RRTConnect; both keep the base towards the target and the elbow bent the normal way (`planning.guard`, as the sim's arm client). The log says which one moved (`moved with PTP`) |
| an elbow / wrist touches the table | MoveIt did not know the table: look for `MoveIt scene: table top at z ...` at the start; check `scene.table_top_z` (rack top z - 0.024) |
| `no side grasp around the jar in the stand that the arm can reach` | the stand is too close to the arm base for a side-on hand: move it a few cm further out |
| `tag N seen, but its edge measures X mm` | the printed tag is not the size in `tags.sizes`: measure the black square, set it |
| `fingers closed on nothing` | grasp missed, or `gripper.holding_max` too low for your jar |
| `Straight line only N% feasible` | the pose is near a joint limit: move the rack/stand closer to the arm |
