"""helpers/estop.py against a stand-in action server (no robot): a goal sent by one node is
cancelled by SoftStop from another, with nobody knowing the goal's ID. Also helpers/live_speed.py.
Needs ROS sourced (source real/activate.sh).

  python3 real/test/test_estop.py
"""
import json
import os
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from helpers.live_speed import CONTACT_MAX, SPEED_MAX, LiveSpeed, write_speed   # noqa: E402


def test_live_speed():
    logs = []
    d = tempfile.mkdtemp()
    path = os.path.join(d, 'speed.json')
    ls = LiveSpeed(0.3, 0.1, path=path, log=logs.append)
    assert abs(ls.scaling(0.3) - 0.3) < 1e-9 and abs(ls.scaling(0.1) - 0.1) < 1e-9     # no file: config
    write_speed(path, 0.6)
    assert abs(ls.scaling(0.3) - 0.6) < 1e-9                    # free moves at the new speed
    assert abs(ls.scaling(0.1) - 0.2) < 1e-9                    # contact keeps its third
    assert logs and 'speed changed' in logs[-1]
    time.sleep(0.01)
    write_speed(path, 5.0)                                      # asked too much: capped
    assert abs(ls.scaling(0.3) - SPEED_MAX) < 1e-9 and abs(ls.scaling(0.1) - CONTACT_MAX) < 1e-9
    time.sleep(0.01)
    with open(path, 'w') as f:
        f.write('{bad json')                                    # half-written / bad file: kept
    assert abs(ls.scaling(0.3) - SPEED_MAX) < 1e-9
    assert abs(LiveSpeed(0.3, 0.1, initial=0.15).scaling(0.1) - 0.05) < 1e-9   # --speed, no file
    print('live speed ok')


def test_soft_stop():
    try:
        import rclpy
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient, ActionServer, CancelResponse
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from helpers.estop import SoftStop
    except ImportError as e:
        print(f'soft stop part skipped (ROS not sourced: {e})')
        return
    name = f'/estop_test_{os.getpid()}/follow_joint_trajectory'
    rclpy.init()
    server_node, client_node = Node('estop_test_server'), Node('estop_test_client')
    seen = {}

    def execute(handle):
        end = time.monotonic() + 10.0
        while time.monotonic() < end:
            if handle.is_cancel_requested:
                handle.canceled()
                seen['cancelled_after'] = time.monotonic() - seen['sent']
                return FollowJointTrajectory.Result()
            time.sleep(0.01)
        handle.succeed()
        return FollowJointTrajectory.Result()

    ActionServer(server_node, FollowJointTrajectory, name, execute_callback=execute,
                 cancel_callback=lambda _: CancelResponse.ACCEPT)
    ex = MultiThreadedExecutor()
    ex.add_node(server_node)
    ex.add_node(client_node)
    threading.Thread(target=ex.spin, daemon=True).start()
    client = ActionClient(client_node, FollowJointTrajectory, name)
    assert client.wait_for_server(timeout_sec=5.0)
    seen['sent'] = time.monotonic()
    fut = client.send_goal_async(FollowJointTrajectory.Goal())
    while not fut.done():
        time.sleep(0.01)
    result = fut.result().get_result_async()
    time.sleep(0.2)                                           # moving
    stop = SoftStop(actions=(name, '/estop_test_nobody/follow_joint_trajectory'))
    out = stop.stop()
    end = time.monotonic() + 5.0
    while not result.done() and time.monotonic() < end:
        time.sleep(0.01)
    assert out[name] == 1, out
    assert out['/estop_test_nobody/follow_joint_trajectory'] is None, out
    assert result.done() and result.result().status == 5, 'goal not cancelled'     # 5 = CANCELED
    print(f'soft stop ok: goal cancelled {seen["cancelled_after"] - 0.2:.2f} s after the stop')
    stop.close()
    ex.shutdown()
    rclpy.shutdown()


if __name__ == '__main__':
    test_live_speed()
    test_soft_stop()
    print('\nALL OK')
