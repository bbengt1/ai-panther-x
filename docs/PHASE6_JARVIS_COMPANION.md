# Phase 6: Jarvis + Companion Dog ("Jarvis with 4 legs")

Written December 25, 2026 by Panther X Architect. This is a plan on top of the verified Phase 0–5 MacBook + Apple Studio Display proof of concept in [POC_ARCHITECTURE.md](POC_ARCHITECTURE.md). Phase 6 adds an assistant ("Jarvis") layer and a companion-dog ("4 legs") layer. It does not replace or loosen anything built in Phases 0–5.

Baseline on `main`: `24796d3` (PR #15). [PR #16](https://github.com/bbengt1/ai-panther-x/pull/16) (pose sync between `SimRobotAdapter` and `SimulatedRobotController`, plus the visualizer fixes for live obstacles and the patrol target/path) is still open and should land before Phase 6B builds on it.

Names marked **(new)** below do not exist in the codebase yet. Every other name is an existing module, class, enum, or method, checked against `main` at `24796d3`.

## Vision and design principles

Panther should feel like a helpful home assistant that happens to have four legs: it holds a conversation, remembers context, runs timers and notes, reads the house, and also sits, greets, follows, and rests like a dog.

1. **Two layers, one brain.** The assistant tool layer (conversation, memory, tools, connectors) is separate from the quadruped body and companion layer (tricks, moods, companion behaviors). Both are reached through `BrainService`, and both end at the same `RobotAdapter` / `RobotController` boundary. Neither layer calls the other directly.
2. **Local-first, low latency.** Speech, planning, detection, memory, timers, and notes run on the MacBook. Robot commands and built-in assistant tools never need the network.
3. **The safety fast-path stays supreme.** `stop`, `freeze`, and `halt` are caught by `EmergencySafetyFastPath` (`src/pantherx_brain/voice/fast_path.py`, `STOP_KEYWORDS`) before any planner runs. No Phase 6 feature (tool, confirmation prompt, trick, companion behavior, proactive speech, or cloud escalation) may delay, swallow, or reorder a stop. `BrainService` already guards motion with a stop epoch (`_stop_epoch`, `_execute_if_not_stopped`); Phase 6 actions reuse that guard.
4. **Fail-closed optional connectors.** Smart-home and cloud features are off unless configured through environment variables. There are zero hardcoded secrets, tokens are never logged, and with no configuration (or no network) the system behaves exactly like today's offline PoC and says so politely.
5. **Testable on the MacBook on day one, portable later.** Everything in Phase 6 runs on the MacBook + Studio Display against `SimRobotAdapter` and `SimulatedRobotController`. Stage 2 swaps in `PantherXAdapter` (still a stub that raises `PantherXHardwareNotConfiguredError`), and Stage 3 moves compute to the Jetson Orin Nano Super. Tool names, safety checks, memory, and the spoken flow stay the same across stages, as [POC_ARCHITECTURE.md](POC_ARCHITECTURE.md) requires.

## Target architecture

```mermaid
flowchart LR
  Mic[Studio Display mic] --> STT[Local STT]
  STT --> FastPath[EmergencySafetyFastPath<br/>stop / freeze / halt]
  STT --> Brain[BrainService]
  FastPath -->|halt immediately| Adapter[RobotAdapter]

  subgraph assistant [Assistant layer - Jarvis]
    Conv[ConversationMemory]
    Planner[OllamaPlanner / MlxPlanner<br/>optional cloud escalation]
    Registry[ToolRegistry<br/>AssistantTool risk_level]
    Builtin[Offline tools<br/>time, timers, reminders, notes]
    Conn[Fail-closed connectors<br/>Home Assistant, WLED, ArgusAI]
    Confirm[Confirmation gate]
  end

  subgraph body [Body and companion layer - 4 legs]
    Companion[CompanionBehavior loop]
    Emotes[DogEmote tricks]
    Nav[LocalNavigator]
  end

  Events[ProactiveEvent queue] --> Speech[Speech arbiter] --> TTS[Kokoro / say TTS]

  Brain --> Conv --> Planner
  Planner --> Registry
  Registry --> Builtin
  Registry --> Conn
  Registry --> Confirm
  Registry -->|robot tools| Nav
  Registry -->|emote tools| Emotes
  Brain --> Companion --> Emotes
  Companion --> Nav
  Nav --> Controller[RobotController] --> Adapter
  Emotes --> Controller
  Brain --> Speech
  FastPath -.->|cancel speech, clear queue| Speech
```

## Core interfaces and contracts

These are proposed contracts. Implementers may adjust details in review, but the names, risk levels, and safety rules are fixed unless the Architect agrees to a change.

### `AssistantTool` / `ToolRegistry` (new)

```python
RiskLevel = Literal["read", "write", "confirm"]

class AssistantTool(Protocol):
    name: str
    description: str
    parameters: dict[str, Any]          # JSON schema, same shape as TOOL_SCHEMAS entries
    risk_level: RiskLevel

    def is_available(self) -> bool: ...  # False when an optional connector is not configured
    def run(self, arguments: dict[str, Any]) -> ToolResult: ...

@dataclass(frozen=True, slots=True)
class ToolResult:
    ok: bool
    spoken: str                          # short reply for TTS
    data: dict[str, Any] = field(default_factory=dict)

class ToolRegistry:
    def register(self, tool: AssistantTool) -> None: ...
    def get(self, name: str) -> AssistantTool | None: ...
    def schemas(self) -> list[dict[str, Any]]: ...   # only available tools, for the planner
    def invoke(self, name: str, arguments: dict[str, Any]) -> ToolResult: ...
```

Rules:

- The six existing planner tools (`ToolName`: `speak`, `look_for`, `navigate_to`, `patrol`, `stop`, `describe_scene`) keep their current strict validation in `validate_tool_call`. The registry adds assistant tools beside them; it does not relax validation of the existing ones. Unknown names, bad arguments, or extra keys are still rejected and fall back to the deterministic planner.
- `risk_level="read"`: runs immediately (time, recall a note, read a sensor, ArgusAI summary).
- `risk_level="write"`: changes local assistant state only (set a timer, save a note). Runs immediately.
- `risk_level="confirm"`: physical or sensitive actions (garage doors, locks, outgoing messages, anything that actuates a real device). The registry stores a `PendingConfirmation` **(new)** with the tool name, arguments, and a short spoken summary, and asks: *"Open the garage door? Say yes to confirm."* It executes only if the next user turn is an explicit affirmative (`yes`, `confirm`, `do it`) within a short timeout (default 15 s). Anything else, a timeout, or any stop cancels it. A confirmation never carries over to a later unrelated turn.
- `stop` / `freeze` / `halt` always clear any pending confirmation before anything else happens.
- A tool whose connector is not configured is not offered to the planner (`is_available()` is `False`). If it is called anyway, it returns `ok=False` with a spoken explanation and makes no network request.

### `ConversationMemory` (new)

```python
class ConversationMemory:
    def __init__(self, store: MemoryStore, *, window: int = 6) -> None: ...
    def add_turn(self, utterance: str, response: str, tool_name: str | None = None) -> None: ...
    def window(self) -> tuple[ConversationTurn, ...]: ...
    def clear(self) -> None: ...
```

- Wraps the existing SQLite `MemoryStore` (`src/pantherx_brain/memory.py`), which already has `record_turn`, `recent_turns(limit=6)`, and the `ConversationTurn` dataclass. `BrainService.handle_utterance` already passes `recent_turns` into `PlannerContext`, and `build_planner_messages` already replays them as chat messages. Phase 6A builds on that instead of adding a second store.
- Adds a configurable sliding window, follow-up resolution ("and tomorrow?", "what about the garage?"), and an optional short running summary when the window overflows, so a 3B model stays within its context.
- Persistence failures are logged and ignored, the same way `_safe_log_fast_path_stop` already treats memory errors: memory must never block a reply or a stop.

### `DogEmote` / `CompanionMood` / `CompanionBehavior` (new)

```python
class DogEmote(StrEnum):
    SIT = "sit"
    LIE_DOWN = "lie_down"
    SHAKE_PAW = "shake_paw"
    PLAY_BOW = "play_bow"
    HAPPY_WIGGLE = "happy_wiggle"
    LOOK_AT_PERSON = "look_at_person"
    GREET = "greet"
    IDLE_REST = "idle_rest"

class CompanionMood(StrEnum):
    CALM = "calm"
    CURIOUS = "curious"
    HAPPY = "happy"
    ALERT = "alert"
    RESTING = "resting"

class CompanionMode(StrEnum):
    OFF = "off"          # default; today's behavior
    HANG_OUT = "hang_out"  # "Panther, hang out"
    HEEL = "heel"          # "Panther, heel"
    CHILL = "chill"        # "Panther, chill"
```

- Emotes are exposed to the body layer through an optional `EmoteController` protocol **(new)** with `perform_emote(emote: DogEmote) -> CommandResult` and `cancel_emote() -> None`. Keeping it separate means the existing `RobotAdapter` and `RobotController` protocols (`move`, `turn`, `stop`, `stand`, `sit`, `get_pose`) do not change, so current implementations and tests stay valid.
- `SimulatedRobotController` implements `EmoteController` by animating posture and heading over time (for example `play_bow` lowers the front, `happy_wiggle` oscillates heading a few degrees) and recording the active emote for the visualizer. `SIT` maps onto the existing `sit()`.
- `SimRobotAdapter` records the emote in `RobotState.active_behavior` (for example `emote:play_bow`) without teleporting pose.
- Stage 2: `PantherXAdapter` / `PantherXRobotController` get action hooks that map each `DogEmote` to a MirrorMe SDK action once the SDK is verified. Until then they raise `PantherXHardwareNotConfiguredError`, like the other hardware calls. The brain never imports vendor SDK code.
- Every emote is a motion-class action: it goes through `SafetyPolicy.validate` (manual override, fault, low battery, heartbeat timeout) and the stop-epoch guard, and `stop` cancels an emote in progress.
- `CompanionBehavior` is the opt-in autonomous loop. It is **off by default**. In `hang_out` it greets a person who newly enters the camera view (with a cooldown), turns to look at the nearest person (`look_at_person`), and otherwise alternates idle curiosity and `idle_rest`. `heel` follows the person at a safe distance using the existing follow behavior. `chill` rests and only answers when spoken to. Any navigation command, manual override, fault, or stop exits or pauses companion mode.

### `ProactiveEvent` queue (new)

```python
@dataclass(frozen=True, slots=True)
class ProactiveEvent:
    kind: str                 # "timer_due" | "reminder_due" | "greeting" | "home_alert"
    text: str
    priority: int = 0
    dedupe_key: str | None = None
    cooldown_seconds: float = 0.0
    created_at: datetime = field(default_factory=utc_now)

class ProactiveEventQueue:
    def publish(self, event: ProactiveEvent) -> bool: ...   # False if dropped by cooldown/dedupe
    def drain(self) -> list[ProactiveEvent]: ...
    def clear(self) -> None: ...
```

- Producers (timers, companion greetings, optional ArgusAI/home alerts) only enqueue. A single speech arbiter speaks queued events when the voice loop is not handling a user turn and no TTS reply is playing.
- Cooldowns and `dedupe_key` stop repeated greetings or repeated alerts.
- Yield to stop: a stop cancels current proactive speech, clears the queue, and suppresses proactive speech until the next user command. Proactive speech never holds a lock that the fast-path needs.
- Proactive events never trigger motion by themselves, and never execute a `confirm`-level tool.

## Sub-phases, owners, and acceptance criteria

### Phase 6A — Jarvis persona, multi-turn memory, and extensible tool registry

Owner: **Panther X Voice & Brain Dev**. Suggested branch: `feat/phase6a-jarvis-tools`.

Deliverables:

- `ConversationMemory` sliding window on top of `MemoryStore`, wired into `PlannerContext.recent_turns`.
- A "Jarvis with 4 legs" persona prompt in `build_planner_messages`: polite, concise, lightly witty, loyal companion; still exactly one validated tool call per turn.
- Kokoro TTS polish (voice choice, sentence chunking for lower time-to-first-audio) with automatic fallback to macOS `say` when Kokoro or its audio output is unavailable. `create_tts` and `VoiceConfig.tts_backend` stay the selection point.
- `AssistantTool`, `ToolRegistry`, `risk_level`, and the spoken confirmation gate.
- Built-in offline assistant tools: current time/date (`read`), SQLite timers and reminders (`write`, persisted in the `MemoryStore` database), and persistent notes with recall (`write` / `read`).
- Fail-closed, env-configured smart-home adapters:
  - Home Assistant REST, enabled only when both `HA_URL` and `HA_TOKEN` are set. Reads are `read`; device actions are `confirm`.
  - WLED HTTP JSON API, enabled only when a WLED host is configured (proposed `PANTHERX_WLED_HOSTS`). State reads are `read`; changes are `write` for ordinary lights, and `confirm` if a configured device is marked sensitive.
  - ArgusAI read-only summary (recent camera events), enabled only when its URL and operator key env vars are set (proposed `PANTHERX_ARGUSAI_URL`, reusing the existing operator key env var name). Never `write`.
  - Standard library HTTP only, short timeouts, no retries that could stall a turn, tokens never logged.

Acceptance criteria:

- "Panther, what time is it?" then "and what day is it?" works as a multi-turn exchange, and "what did I ask you to remember?" recalls a saved note after a restart.
- "Set a timer for 2 minutes" persists in SQLite and survives a restart.
- A `confirm`-level tool does nothing until an explicit "yes"; "no", an unrelated reply, a timeout, or "stop" cancels it.
- With no connector env vars, or with the network down, every connector tool is unavailable or fails closed with a spoken explanation, and the rest of the PoC works unchanged.
- Existing Phase 0–5 tests and safety tests still pass; headless CI needs no network, mic, camera, or model.

### Phase 6B — Companion dog tricks, autonomous companion loop, and visualizer upgrades

Owner: **Panther X Vision & Nav Dev**. Suggested branch: `feat/phase6b-companion-dog`. Start after PR #16 merges.

Deliverables:

- `DogEmote` tricks on `SimulatedRobotController` and `SimRobotAdapter`: `sit`, `lie_down`, `shake_paw`, `play_bow`, `happy_wiggle`, plus `look_at_person`, `greet`, and `idle_rest`. Spoken triggers such as "Panther, sit", "Panther, lie down", "Panther, shake", "Panther, bow". The existing `CommandName.SIT` behavior is preserved.
- Stage 2 `PantherXAdapter` action hooks for each emote, still raising `PantherXHardwareNotConfiguredError`.
- Opt-in companion mode: "Panther, hang out", "Panther, heel", "Panther, chill", and "Panther, companion off". Person-entry greeting with cooldown, look-at-person heading tracking from `Bearing` of the nearest `person` detection, and idle curiosity/rest.
- `/visualizer` upgrades in `src/pantherx_brain/navigation/visualizer.py`: live blocking obstacles drawn as red dots, patrol waypoints and the yellow planned path, and an active emote/mood badge. PR #16 (`50412cf`) already projects live camera detections onto the grid as obstacles and keeps the patrol target and path while `BLOCKED`; Phase 6B verifies that on the live Studio Display view and finishes whatever is still missing, rather than redoing it.

Acceptance criteria:

- Each trick command plays its simulated emote, reports it in state, and shows the badge on `/visualizer`.
- "stop" during any trick or companion behavior cancels it promptly and leaves the robot stopped in place.
- Companion mode is off until asked for; greetings respect the cooldown; heel keeps a safe distance and stops for a near obstacle.
- During patrol, the blocking obstacle appears as a red dot and the patrol target/path stays visible while `BLOCKED`.
- `PantherXAdapter` emote hooks raise `PantherXHardwareNotConfiguredError`, and no vendor SDK is imported.

### Phase 6C — Hybrid brain escalation and proactive event bus

Owners: **Panther X Voice & Brain Dev** + **Panther X Vision & Nav Dev**. Suggested branch: `feat/phase6c-escalation-proactive`. Starts after 6A and 6B merge.

Deliverables:

- Fast local `OllamaPlanner` / `MlxPlanner` stays the default. Optional, opt-in cloud-LLM escalation for complex Jarvis questions only, enabled by explicit config plus an env-provided key. Escalation is never used for robot motion, tricks, or safety, and escalated tool calls go through the same validation and confirmation gate.
- Fail-closed offline: if escalation is disabled, unconfigured, times out, or the network is down, the local planner answers or falls back to the deterministic command set.
- Unified `ProactiveEvent` spoken queue for due timers and reminders, companion greetings, and optional ArgusAI/home alerts, with cooldowns, dedupe, and yield-to-stop.

Acceptance criteria:

- With escalation off (default), behavior is identical to 6A/6B and fully offline.
- With escalation on but offline, a complex question still gets a local answer or a polite fallback, with no hang beyond the configured timeout.
- A due timer is spoken when the loop is idle, not on top of a user turn.
- "stop" during proactive speech silences it immediately and clears queued events.

### Phase 6D — QA and safety invariant verification

Owner: **Panther X QA**. Runs alongside 6A–6C and signs off each PR.

Deliverables and acceptance criteria:

- Fast-path `stop` / `freeze` / `halt` preempts companion behaviors, tricks, confirmation prompts, escalated planning, and proactive speech.
- `risk_level="confirm"` gate enforcement: no execution without explicit confirmation; cancellation on "no", timeout, unrelated turn, or stop.
- Fail-closed offline connector tests with mocked HTTP and no real network.
- Proactive queue cooldown, dedupe, and yield-to-stop tests.
- 100% green headless CI on Python 3.11, 3.12, and 3.13, plus `Lint & Typecheck` (all 4 checks).
- A Phase 6 live demo script for Brent on the MacBook + Studio Display, added to [OPERATOR_RUNBOOK.md](OPERATOR_RUNBOOK.md).

## Proposed layout

New files only; existing modules are extended in place.

```text
src/pantherx_brain/
  assistant/            # Phase 6A / 6C (Voice & Brain Dev)
    tools.py            # AssistantTool, ToolRegistry, risk levels, confirmation gate
    builtin_tools.py    # time/date, timers, reminders, notes
    conversation.py     # ConversationMemory
    connectors/         # home_assistant.py, wled.py, argusai.py (fail-closed)
    escalation.py       # Phase 6C optional cloud escalation
  companion/            # Phase 6B (Vision & Nav Dev)
    emotes.py           # DogEmote, EmoteController
    behavior.py         # CompanionMood, CompanionMode, CompanionBehavior loop
  proactive.py          # Phase 6C ProactiveEvent queue and speech arbiter
tests/
  test_phase6a_assistant.py
  test_phase6b_companion.py
  test_phase6c_proactive.py
```

## Immediate execution order

1. Finish [PR #16](https://github.com/bbengt1/ai-panther-x/pull/16) first if it is still open (QA re-check of its latest head, then squash-merge).
2. Merge this plan.
3. Kick off **Phase 6A** (Voice & Brain Dev) and **Phase 6B** (Vision & Nav Dev) in parallel on separate branches.
4. **Phase 6C** after 6A and 6B are merged.
5. **Phase 6D** verifies each PR; each merges only after QA sign-off and all 4 CI checks are green.

## Out of scope for Phase 6

- Driving the real Black Panther X (emote hooks stay stubs until Stage 2 bring-up).
- Sending outgoing messages or unlocking doors without the confirmation gate.
- Any cloud dependency for the core voice, brain, companion, or safety loop.
