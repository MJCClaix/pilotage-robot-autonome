# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Language Rules

- **Always communicate in French** — all responses, explanations, and comments must be in French.
- **Write code in English, comments in French** — identifiers, variable names, function names, and string literals should be in English, but all inline comments and docstrings must be written in French.

## Project Overview

Python 3.13 autonomous robot control system for a robotics club. Drives real hardware over Wi-Fi, Bluetooth, serial or I2C. Uses UV as the package manager.

## Commands

```bash
# Run the project
uv run python -m robot_autonome.main

# Calibrate movement coefficients (moves the real robot)
uv run python -m robot_autonome.motor_calibration_scales

# Type-check
uv run mypy robot_autonome/

# Install dependencies
uv sync
```

There are no tests at this time.

## Custom Skills

### Manual Invocation Skills
Invoke with `/skill-name` in the chat:

**Code Quality & Audits**
```
/cc-audit-structure [--fix]    # Audit structure, naming, order, comments, dead code
/cc-audit-bugs [--fix]         # Detect bugs and generate categorized report
/cc-audit-full [--fix]         # Complete audit (structure + bugs + report)
```

**Documentation**
```
/doc-writer [--update]         # Write/update project documentation and docstrings
/readme-writer [--create]      # Write/update README.md with complete structure
```

**Skill Authoring**
```
/skill-creator                 # Interactive guide to create skills and agents
```

### Auto-Invocation Skills
Automatically invoked by Claude when needed:
- `git-ops` — Git operations (merge, rebase, branch management)
- `shell-exec` — Shell commands and scripts execution
- `diagnose` — System monitoring and performance diagnostics
- `devtools` — Package managers, build systems, CI/CD
- `linux-terminal` — Coordinator for complex terminal workflows

## Available Agents (14 agents)

14 specialized agents for analysis and optimization tasks:

### 🔍 Exploration
- `explorer-global` — Project architecture overview
- `explorer-precise` — Targeted code search

### 🐍 Python & Performance
- `python-optimizer` — Code optimization (algorithms, memory, I/O)
- `python-refactorer` — Refactoring and maintainability
- `python-type-expert` — Advanced typing (type hints, generics)
- `performance-profiler` — Profiling, benchmarking

### 🏗️ Architecture & API
- `architecture-reviewer` — Architectural review (SOLID, patterns)
- `api-designer` — REST/gRPC API design with OpenAPI

### 🔒 Quality & Security
- `security-auditor` — Security audit (OWASP Top 10)
- `bug-finder` — Bug detection (logic, concurrency, resources)
- `test-engineer` — Unit tests, coverage
- `structure-auditor` — Code coherence audit

### 📚 Documentation & Infrastructure
- `documentation-writer` — Docstrings, guides, API documentation
- `code-fixer` — Apply fixes from audit results

Agents are parallelizable or perform subtasks completely different from the main task.

## Rules for Claude Code

1. **Never commit without explicit authorization** — Always ask for permission before running `git commit`, `git push`, or any destructive git operations.
2. **Do not modify code without being asked** — Only write code when explicitly requested by the user.
3. **Follow project code style** — All code must follow the existing style and conventions of this project.

## Architecture

`robot_autonome/main.py` starts a `RobotManager`, which hosts the driver and the shared variables in its own process, then spawns and coordinates two processes, both subclasses of `RobotProcess`:

1. **Trajectory Calculator** (`TrajectoryCalculatorProcess`) — Reads the robot pose and the target from Redis, then computes timed command buffers (forward/translate/rotate axes) with the selected trajectory strategy.

2. **RC Control** (`RCControlProcess`) — Reads the command buffers, extracts the currently active command for each axis and sends it to the robot through the driver, pausing `others.rc_control_dt` seconds between iterations.

**Data flow**: Redis (pose + target) → Driver → Trajectory Calculator → `AllCommandBuffers` → RC Control → Driver → Robot

### Redis Keys

This project only **reads** the pose and the target; an external program must write them:
- `robot_x`, `robot_y`, `robot_direction` — current robot pose (direction in degrees: 0° faces -Y, clockwise on screen is positive)
- `target_x`, `target_y`, `target_direction` — target position

Without a complete target, RC Control sends zero commands. Without a complete pose, no trajectory is computed. `main.py` flushes the Redis database on shutdown.

### IPC & Shared State

`RobotManager` (`robot_autonome/robot_manager.py`) is a `SyncManager` subclass that also hosts the driver. `main.py` creates the structures grouped in the `SharedResources` dataclass:
- `command_buffers` — `RobotManager.dict()` holding the `AllCommandBuffers` content, protected by `command_buffers_lock`
- `stop_event` — `mp.Event` requesting a clean stop of both processes
- `process_exit_code` — `RobotManager.Value` reporting a crash to the main process
- `driver` — proxy to the single driver instance

### Drivers

The abstract class `Driver` handles Redis access and declares `send_command`, implemented by each driver. The `Drivers` enum lists the available ones:
- **SERIAL** — `SerialDriver`, UART/USB via pyserial
- **I2C** — `I2CDriver`, via smbus2 (not available on Windows)
- **BLUETOOTH** — `BluetoothDriver`, BLE via bleak
- **WIFI** — `WifiDriver`, TCP socket

A single driver instance is shared by both processes. `main.py` registers the selected class with `RobotManager.register("create_driver", driver_class)` before `manager.start()`, then `manager.create_driver(config)` instantiates it in the manager process and returns a proxy:
- The proxy only exposes the public methods (`send_command`, `read_redis_data`, `has_target`, `stop`), not the attributes. Arguments and return values are copied between processes, so they must be picklable.
- Each client process is served by its own thread, so driver methods can run concurrently.
- Only `main.py` calls `driver.stop()`, once both processes have ended.

`motor_calibration_scales.py` instantiates the driver directly, without the manager.

### Trajectory Strategies

Each strategy subclasses `TrajectoryStrategy` and implements `compute()`, with its core math JIT-compiled by Numba. The `TrajectoryStrategies` enum lists them:
- **TURN_THEN_MOVE** — `TurnThenMoveStrategy`, rotates towards the target, then moves forward
- **FORWARD_AND_TRANSLATE** — `ForwardAndTranslate`, moves forward and sideways at the same time, without rotating

In both, the Numba core (`compute_trajectory_core`) plans a move at maximum speed followed by a linear slowdown near the target, discretized into `SLOWDOWN_STEPS` buffer items. The slowdown settings are constants at the top of each strategy file.

The driver and the strategy are selected by the `driver_class` and `trajectory_strategy_class` constants at the top of `robot_autonome/main.py`.

### Key Files

| File | Role |
|------|------|
| `robot_autonome/main.py` | Entry point; configures logging, spawns and coordinates the processes |
| `robot_autonome/robot_manager.py` | `RobotManager`, hosting the driver and the shared variables |
| `robot_autonome/motor_calibration_scales.py` | Script measuring the movement coefficients on the real robot |
| `robot_autonome/processes/robot_process.py` | `RobotProcess` base class, `SharedResources` |
| `robot_autonome/processes/process_classes/` | `TrajectoryCalculatorProcess` and `RCControlProcess` |
| `robot_autonome/drivers/driver.py` | `Driver` base class and Redis access |
| `robot_autonome/drivers/driver_classes/` | One file per communication driver |
| `robot_autonome/trajectories/trajectory_strategy.py` | `TrajectoryStrategy` base class and `StrategyConfig` |
| `robot_autonome/trajectories/strategy_classes/` | One file per trajectory strategy |
| `robot_autonome/utils.py` | Core dataclasses, logging helpers |
| `robot_autonome/config_manager.py` | Pydantic-validated YAML config loader |
| `configs/config.yml` | Runtime config |

### Core Data Structures

Defined in `robot_autonome/utils.py`, all frozen dataclasses:

```python
Position(x, y, direction)
Command(forward, translate, rotate)
CommandBufferItem(finish_time, command)
AllCommandBuffers(forward, translate, rotate)
```

### Logging

Logging uses loguru, configured in `robot_autonome/main.py`: `INFO` and above in `logs/latest.log`, `DEBUG` and above on stdout.

### Configuration (`configs/config.yml`)

Key sections: `redis`, `protocols` (`serial`, `i2c`, `bluetooth`, `wifi`), `movement_coeff` (scale coefficients per axis), `others` (RC loop pause).
