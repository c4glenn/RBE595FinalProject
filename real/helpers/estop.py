#!/usr/bin/env python3
"""Software emergency stop: cancel every motion goal on the arm, from outside the running task.

Asks each action server below to cancel ALL its goals (a CancelGoal request with an empty goal ID
and a zero time stamp means "every goal", whoever sent it). The joint trajectory controller then
holds the arm where it is; MoveIt drops the move it was executing. This does not depend on the
task process answering, so it also works if that process hangs.

It is NOT a safety-rated stop: keep a hand on the arm's hardware e-stop. It does not touch the
gripper (opening it could drop the jar).

  python3 real/helpers/estop.py          (spice estop)       from any terminal
  SoftStop().stop()                                          from the recipe window
"""
import time

import rclpy
from action_msgs.srv import CancelGoal
from rclpy.node import Node

ACTIONS = (
    '/execute_trajectory',                                   # MoveIt executing a planned move
    '/move_action',                                          # MoveIt plan + execute (PTP, RRTConnect)
    '/joint_trajectory_controller/follow_joint_trajectory',  # the controller moving the joints
)


class SoftStop:
    """Keeps one node and its cancel clients, so a stop does not wait for discovery."""

    def __init__(self, actions=ACTIONS, node_name='spice_estop'):
        self._own_context = not rclpy.ok()
        if self._own_context:
            rclpy.init()
        self.node = Node(node_name)
        self.clients = {a: self.node.create_client(CancelGoal, a + '/_action/cancel_goal') for a in actions}

    def stop(self, timeout=1.5):
        """Cancel every goal on every action. -> {action: number of goals cancelled, or None if
        that action's server did not answer (not running)}."""
        futures = {}
        for name, client in self.clients.items():
            if client.service_is_ready() or client.wait_for_service(timeout_sec=0.2):
                futures[name] = client.call_async(CancelGoal.Request())   # empty = cancel all
        out = {name: None for name in self.clients}
        end = time.monotonic() + timeout
        while futures and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            for name, f in list(futures.items()):
                if f.done():
                    res = f.result()
                    out[name] = 0 if res is None else len(res.goals_canceling)
                    del futures[name]
        return out

    def close(self):
        self.node.destroy_node()
        if self._own_context and rclpy.ok():
            rclpy.shutdown()


def describe(result):
    parts = []
    for name, n in result.items():
        short = name.strip('/').split('/')[0]
        parts.append(f'{short}: ' + ('not running' if n is None else f'{n} goal(s) cancelled'))
    return '; '.join(parts)


def main():
    stop = SoftStop()
    try:
        print('EMERGENCY STOP (software): ' + describe(stop.stop()))
        print('The arm holds where it is. Keep the hardware e-stop in reach; spice home brings it back.')
    finally:
        stop.close()


if __name__ == '__main__':
    main()
