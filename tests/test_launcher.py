"""Process lifecycle checks for the three Makefile launch targets."""

import os
import shlex
import shutil
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agents.cem_agent import _enable_console_interrupts, _stop_process, launch_game, main


class TestLauncher(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows console interrupts")
    def test_windows_reenables_inherited_console_interrupts(self):
        with patch("ctypes.windll.kernel32.SetConsoleCtrlHandler") as console, \
                patch("agents.cem_agent.signal.signal", return_value=signal.SIG_IGN) as install:
            self.assertEqual(_enable_console_interrupts(), signal.SIG_IGN)
        console.assert_called_once_with(None, False)
        install.assert_called_once_with(signal.SIGINT, signal.default_int_handler)

    def test_launcher_restores_the_original_interrupt_handler(self):
        server, player = MagicMock(), MagicMock()
        server.poll.return_value = player.poll.return_value = None
        with patch("agents.cem_agent._enable_console_interrupts", return_value=signal.SIG_IGN), \
                patch("agents.cem_agent.signal.signal") as restore, \
                patch("agents.cem_agent._ensure_port_available"), patch("agents.cem_agent._wait_for_server"), \
                patch("agents.cem_agent.subprocess.Popen", side_effect=[server, player]), \
                patch("agents.cem_agent.time.sleep", side_effect=[None, KeyboardInterrupt]):
            launch_game("cem")
        restore.assert_called_once_with(signal.SIGINT, signal.SIG_IGN)

    def setUp(self):
        # Most tests exercise the portable fallback with fake child processes.
        runner = patch("agents.cem_agent.subprocess.run")
        self.native_stop = runner.start()
        self.native_stop.return_value.returncode = 1
        self.addCleanup(runner.stop)

    def test_launch_starts_server_then_agent_and_cleans_up_on_interrupt(self):
        server, player = MagicMock(), MagicMock()
        server.poll.return_value = None
        player.poll.return_value = None
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.json"
            checkpoint.write_text("{}", encoding="utf-8")
            with (
                patch("agents.cem_agent._ensure_port_available"),
                patch("agents.cem_agent._wait_for_server") as ready,
                patch("agents.cem_agent.subprocess.Popen", side_effect=[server, player]) as spawn,
                patch("agents.cem_agent.time.sleep", side_effect=[None, KeyboardInterrupt]),
            ):
                launch_game("evolutionary", params=checkpoint, port=9998)
            self.assertEqual(spawn.call_count, 2)
            server_command = spawn.call_args_list[0].args[0]
            agent_command = spawn.call_args_list[1].args[0]
            self.assertIn("server.server", server_command)
            self.assertIn("agents.evolutionary_agent", agent_command)
            self.assertIn("ws://127.0.0.1:9998/ws", agent_command)
            ready.assert_called_once_with(server, "http://127.0.0.1:9998/health", 10.0)
            for process in (player, server):
                process.terminate.assert_called_once_with()
                process.wait.assert_called_once_with(timeout=5)

    def test_startup_failure_stops_server_without_starting_agent(self):
        server = MagicMock()
        server.poll.return_value = None
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.json"
            checkpoint.write_text("{}", encoding="utf-8")
            with (
                patch("agents.cem_agent._ensure_port_available"),
                patch("agents.cem_agent.time.sleep"),
                patch("agents.cem_agent._wait_for_server", side_effect=RuntimeError("startup failed")),
                patch("agents.cem_agent.subprocess.Popen", return_value=server) as spawn,
                self.assertRaisesRegex(RuntimeError, "startup failed"),
            ):
                launch_game(params=checkpoint)
            spawn.assert_called_once()
            server.terminate.assert_called_once_with()

    def test_missing_checkpoint_does_not_spawn_anything(self):
        with tempfile.TemporaryDirectory() as directory, patch("agents.cem_agent.subprocess.Popen") as spawn:
            with self.assertRaises(FileNotFoundError):
                launch_game(params=Path(directory) / "missing.json")
            spawn.assert_not_called()

    def test_stubborn_process_is_killed_and_reaped(self):
        process = MagicMock()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("child", 5), None]
        _stop_process(process)
        process.terminate.assert_called_once_with()
        process.kill.assert_called_once_with()
        self.assertEqual(process.wait.call_count, 2)

    def test_posix_stops_child_without_windows_process_tree_command(self):
        process = MagicMock()
        process.poll.return_value = None
        with patch("agents.cem_agent.os.name", "posix"):
            _stop_process(process)
        self.native_stop.assert_not_called()
        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=5)

    @unittest.skipUnless(os.name == "nt", "Windows process-tree behavior")
    def test_windows_stops_the_owned_interpreter_tree(self):
        process = MagicMock(pid=123)
        process.poll.return_value = None
        self.native_stop.return_value.returncode = 0
        _stop_process(process)
        command = self.native_stop.call_args.args[0]
        self.assertEqual(command[1:], ["/PID", "123", "/T", "/F"])
        process.terminate.assert_not_called()
        process.wait.assert_called_once_with(timeout=5)

    def test_cli_dispatches_launcher_configuration(self):
        with patch("agents.cem_agent.launch_game") as launch:
            main(["launch", "--agent", "reinforcement", "--seed", "11", "--fps", "20",
                  "--port", "9999", "--delay", "1.5"])
        launch.assert_called_once_with(agent="reinforcement", seed=11, fps=20,
                                       host="127.0.0.1", port=9999, delay=1.5,
                                       startup_timeout=10.0, params=None)

    def test_cli_defaults_to_cem_and_accepts_previous_current_name(self):
        for arguments, expected in (([], "cem"), (["--agent", "current"], "current")):
            with self.subTest(arguments=arguments), patch("agents.cem_agent.launch_game") as launch:
                main(["launch", *arguments])
            self.assertEqual(launch.call_args.kwargs["agent"], expected)


class TestMakefile(unittest.TestCase):
    """Use GNU Make itself to check recipes without starting a game server."""

    make: str

    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        candidates = [shutil.which("make"),
                      cls.root / ".venv" / "Scripts" / "make.exe",
                      cls.root / ".venv" / "bin" / "make"]
        make = next((str(path) for path in candidates if path and Path(path).is_file()), None)
        if make is None:
            raise unittest.SkipTest("GNU Make is not installed")
        cls.make = make

    def recipes(self, *arguments):
        result = subprocess.run([self.make, "--no-print-directory", "--dry-run", *arguments],
                                cwd=self.root, capture_output=True, text=True, check=True)
        return [shlex.split(line) for line in result.stdout.splitlines() if line.strip()]

    def test_windows_and_linux_select_local_interpreter_for_all_three_agents(self):
        for platform, executable in (("Windows_NT", ".venv/Scripts/python.exe"),
                                     ("Linux", ".venv/bin/python")):
            with self.subTest(platform=platform):
                commands = self.recipes(f"OS={platform}", "cem", "evolutionary", "reinforcement")
                self.assertEqual(len(commands), 3)
                for command, agent in zip(commands, ("cem", "evolutionary", "reinforcement")):
                    self.assertEqual(command[:4], [executable, "-m", "agents.cem_agent", "launch"])
                    self.assertEqual(command[command.index("--agent") + 1], agent)
                    self.assertEqual(command[command.index("--delay") + 1], "1")

    def test_default_and_previous_target_launch_cem(self):
        for arguments in ((), ("current",)):
            with self.subTest(arguments=arguments):
                commands = self.recipes("OS=Linux", *arguments)
                self.assertEqual(len(commands), 1)
                self.assertEqual(commands[0][commands[0].index("--agent") + 1], "cem")

    def test_python_paths_with_spaces_and_game_options_remain_single_arguments(self):
        for platform, executable in (("Windows_NT", "C:/Program Files/Python311/python.exe"),
                                     ("Linux", "/opt/Python 3.11/bin/python")):
            with self.subTest(platform=platform):
                command, = self.recipes(f"OS={platform}", f"PYTHON={executable}", "cem",
                                        "SEED=17", "PORT=9998", "DELAY=1.5")
                self.assertEqual(command[0], executable)
                for name, value in (("--seed", "17"), ("--port", "9998"), ("--delay", "1.5")):
                    self.assertEqual(command[command.index(name) + 1], value)


if __name__ == "__main__":
    unittest.main()
