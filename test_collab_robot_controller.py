import sys
from unittest.mock import MagicMock
import unittest


# Mock all heavy/external dependencies before importing the module under test.
_MODULES_TO_MOCK = [
    "numpy",
    "torch",
    "curobo",
    "curobo.geom",
    "curobo.geom.sdf",
    "curobo.geom.sdf.world",
    "curobo.geom.types",
    "curobo.rollout",
    "curobo.rollout.rollout_base",
    "curobo.types",
    "curobo.types.base",
    "curobo.types.math",
    "curobo.types.robot",
    "curobo.types.state",
    "curobo.util_file",
    "curobo.wrap",
    "curobo.wrap.reacher",
    "curobo.wrap.reacher.ik_solver",
    "curobo.wrap.reacher.mpc",
    "isaacsim",
    "isaacsim.core",
    "isaacsim.core.utils",
    "isaacsim.core.utils.types",
    "collab_sim.collab_teleop_utils",
]

for _name in _MODULES_TO_MOCK:
    sys.modules[_name] = MagicMock()

# Minimal numpy-like behavior required by the module under test.
_np_mock = sys.modules["numpy"]
_np_mock.array = lambda obj, dtype=None: list(obj)
_np_mock.zeros = lambda n: [0.0] * n

# Provide a dummy FramesTransforms class for module-level instantiation.
_teleop_mock = sys.modules["collab_sim.collab_teleop_utils"]
_teleop_mock.FramesTransforms = MagicMock

# Configure CuRobo IK solver mock so compute_ik returns a 7-DOF joint position.
_ik_solver_mod = sys.modules["curobo.wrap.reacher.ik_solver"]
_ik_solver_mod.IKSolverConfig = MagicMock()
_ik_solver_mod.IKSolverConfig.load_from_robot_config.return_value = MagicMock()
_MOCK_IK_SOLVER = MagicMock()
_MOCK_IK_SOLVER.dof = 7
_MOCK_IK_RESULT = MagicMock()
# shape (1, 1, 7) so [0][0] yields a 7-vector
_MOCK_IK_RESULT.js_solution.position.cpu.return_value.numpy.return_value = [[[0.0] * 7]]
_MOCK_IK_SOLVER.solve_single.return_value = _MOCK_IK_RESULT
_ik_solver_mod.IKSolver = MagicMock(return_value=_MOCK_IK_SOLVER)

# Configure CuRobo MPC solver mock.
_mpc_mod = sys.modules["curobo.wrap.reacher.mpc"]
_mpc_mod.MpcSolverConfig = MagicMock()
_mpc_mod.MpcSolverConfig.load_from_robot_config.return_value = MagicMock()
_mpc_mod.MpcSolver = MagicMock()

from collab_sim import collab_robot_controller


class TestCuroboManager(unittest.TestCase):
    def test_compute_ik_initializes_seed_and_retract_configs(self):
        """compute_ik must work even before get_configs has been called."""
        robot_cfg = MagicMock()
        manager = collab_robot_controller.CuroboManager(robot_cfg)

        robot = MagicMock()
        robot.get_joint_positions.return_value = [0.0] * 9
        robot.dof_names = [f"joint_{i}" for i in range(9)]
        manager.set_robot(robot)

        pose = MagicMock()
        # Bug: compute_ik previously accessed self.retract_config and
        # self.seed_config before they were defined, raising AttributeError.
        result = manager.compute_ik(pose)

        self.assertEqual(len(result), 7)
        self.assertTrue(hasattr(manager, "retract_config"))
        self.assertTrue(hasattr(manager, "seed_config"))


if __name__ == "__main__":
