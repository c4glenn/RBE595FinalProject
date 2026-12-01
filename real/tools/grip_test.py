#!/usr/bin/env python3
"""Does the gripper keep squeezing a jar, or let off by itself? (spice griptest)

The arm does not move. Hold a jar between the open fingers (at the height the task grips it), press
Enter: the gripper closes on it with the task's command (gripper.closed, max_effort) and the finger
reading (gripper.finger_joint) is printed every 0.5 s for 20 s, the arm still. Then it closes again
with the same command, and once with a command just inside the joint range (0.80), printing again.
Last, 15 s with the task's GripKeeper on (a changed close command every gripper.resqueeze_period s):
the reading should stay near where the fingers first stopped.

  falls ~0.1 with the arm still  -> the gripper lets off by itself: the 0.64 re-close readings in the
                                    task are the gripper, not the jar tipping
  stays where it stopped (~0.74) -> the fingers hold: the drop in the task comes from the jar moving
Press Enter again at the end to open the fingers.
"""
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))

import rclpy                                                     # noqa: E402
import yaml                                                      # noqa: E402
from control_msgs.action import GripperCommand                   # noqa: E402
from rclpy.action import ActionClient                            # noqa: E402
from rclpy.executors import MultiThreadedExecutor                # noqa: E402
from rclpy.node import Node                                      # noqa: E402
from sensor_msgs.msg import JointState                           # noqa: E402

from helpers.robot_motion import wait_for                        # noqa: E402
from spice_task.grip_keeper import GripKeeper                    # noqa: E402


class Grip(Node):
    def __init__(self, cfg):
        super().__init__('spice_grip_test')
        self.g = cfg['gripper']
        self.finger = None
        self.create_subscription(JointState, cfg['topics']['joint_states'], self.on_joints, 10)
        self.client = ActionClient(self, GripperCommand, self.g['action'])

    def on_joints(self, msg):
        if self.g['finger_joint'] in msg.name:
            self.finger = float(msg.position[msg.name.index(self.g['finger_joint'])])

    def close(self, position):
        if not self.client.wait_for_server(timeout_sec=5.0):
            print(f"gripper action {self.g['action']} not available (is the robot running? spice bringup)")
            sys.exit(1)
        goal = GripperCommand.Goal()
        goal.command.position, goal.command.max_effort = float(position), float(self.g['max_effort'])
        handle = wait_for(self.client.send_goal_async(goal), 5.0)
        res = None if handle is None else wait_for(handle.get_result_async(), 15.0)
        if res is None:
            print('  no answer from the gripper')
            return
        r = res.result
        print(f'  asked {position:.2f}: stopped at {r.position:.3f} (reached={r.reached_goal}, stalled={r.stalled})')

    def send_gripper_async(self, position):
        goal = GripperCommand.Goal()
        goal.command.position, goal.command.max_effort = float(position), float(self.g['max_effort'])
        self.client.send_goal_async(goal)
        return True

    def watch(self, seconds):
        start = self.finger
        for k in range(int(seconds / 0.5) + 1):
            if k:
                time.sleep(0.5)
            print(f'  t={0.5 * k:4.1f} s  finger {self.finger:.3f}' if self.finger is not None else '  no finger reading')
        if start is not None and self.finger is not None:
            print(f'  -> {self.finger - start:+.3f} over {seconds:.0f} s with the arm still')


def main():
    with open(os.path.join(HERE, '..', 'config', 'real.yaml')) as f:
        cfg = yaml.safe_load(f)
    rclpy.init()
    node = Grip(cfg)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    def spin():
        try:
            ex.spin()
        except Exception:                       # shut down under it at the end: nothing to report
            pass
    threading.Thread(target=spin, daemon=True).start()
    g = cfg['gripper']
    try:
        print(__doc__.split('\n\n')[1])
        node.close(g['open'])
        input('\nHold a jar between the open fingers, then press Enter to close on it... ')
        print(f"close ({g['closed']}, the task's command):")
        node.close(g['closed'])
        node.watch(20)
        print(f"close again, same command ({g['closed']}, what the task's re-grip does):")
        node.close(g['closed'])
        node.watch(5)
        print('close again with 0.80 (inside the joint range, a different command):')
        node.close(0.80)
        node.watch(5)
        keeper = GripKeeper(node, cfg)
        if keeper.available:
            print(f"the task's re-squeeze: a close goal every {keeper.period:g} s, "
                  f"{keeper.targets[0]:.2f} / {keeper.targets[1]:.2f} in turn:")
            node.close(g['closed'])
            keeper.start()
            node.watch(15)
            keeper.stop()
            time.sleep(0.5)
        else:
            print('gripper.resqueeze_period is 0: the re-squeeze is off')
        input('\nHold the jar, then press Enter to open the fingers... ')
        node.close(g['open'])
    finally:
        ex.shutdown()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
