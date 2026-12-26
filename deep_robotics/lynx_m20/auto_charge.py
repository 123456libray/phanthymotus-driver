"""M20 Pro navigation and direct docking controller. Native writes are serialized."""
import json
import math
import threading
import time

from common.vendor_runtime import action_schema, tool
from deep_robotics.lynx_m20.battery import _decode_slot


class Rejected(RuntimeError):
    pass


def parameters(args):
    def integer(key, default, low, high):
        value = args.get(key, default)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(key)
        return value

    def coordinate(key, default=None):
        value = args.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(key)
        return value

    gait = args.get("gait", "agile_flat")
    if gait not in ("agile_flat", "agile_stairs"):
        raise ValueError("gait")
    goal = dict(Value=0, PointInfo=3, MapID=integer("map_id", 0, 0, 2147483647),
                PosX=coordinate("x"), PosY=coordinate("y"), PosZ=coordinate("z", 0),
                AngleYaw=coordinate("yaw"), Speed=integer("speed", 0, 0, 2),
                Gait=0x3002 if gait == "agile_flat" else 0x3003,
                Manner=0, ObsMode=0, NavMode=1)
    return goal, integer("timeout", 180, 5, 1800), integer("retries", 0, 0, 3)


class AutoCharge:
    def __init__(self, nodes, config, namespace, clock=time.monotonic):
        self.nodes, self.clock = nodes, clock
        self.sign = config.get("current_sign")
        self.enabled = config.get("enabled") is True
        self.topic = f"/{namespace}/lynx_m20/auto_charge/state"
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.estop = threading.Event()
        self.ready = self.busy = False
        self.phase = "idle"
        self.mode = None
        self.submitted_at = None
        self.error = None
        self.raw = {}
        self.sample = (None, [])
        self.attempt = 0
        self.worker = self.publisher = None

    def get_tool(self):
        fields = {k: {"type": "number"} for k in ("x", "y", "z", "yaw")}
        fields.update(gait={"type": "string", "enum": ["agile_flat", "agile_stairs"]})
        for k, low, high in (("speed", 0, 2), ("map_id", 0, 2147483647),
                             ("timeout", 5, 1800), ("retries", 0, 3)):
            fields[k] = {"type": "integer", "minimum": low, "maximum": high}
        return tool("auto_charge", "actuator", "M20 Pro autonomous docking",
                    action_schema({"start": (list(fields), "Navigate to dock (x,y,yaw required)"),
                                   "dock": (["confirm_at_dock", "timeout"], "Direct dock: operator confirms stationary at dock, clear area and exclusive control"),
                                   "cancel": ([], "Cancel the active route and exit dock if needed"),
                                   "reset": (["confirm"], "Force charging reset"),
                                   "status": ([], "Read phase and evidence ages")},
                                  {**fields, "confirm": {"type": "boolean"},
                                   "confirm_at_dock": {"type": "boolean"}}),
                    topic_out=[{"topic": self.topic, "format": "data/json"}])

    def prepare_publisher(self):
        if self.enabled:
            from std_msgs.msg import String
            self.message = String
            self.publisher = self.nodes.core.create_publisher(String, self.topic, 10)

    def start(self):
        if not self.enabled or self.worker:
            return
        from drdds.msg import BatteryData
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        self.subscription = self.nodes.robot.create_subscription(
            BatteryData, self.nodes.config["topics"].get("battery", "/BATTERY_DATA"),
            self.observe, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()
        self.ready = True

    def stop(self):
        self.done.set()
        with self.lock:
            self.ready = False
            if self.phase in ("retry", "navigating", "docking", "verifying"):
                if self.mode == "direct":
                    # Shutdown is not permission to cause a new physical motion.
                    self.phase, self.error = "unknown", "shutdown: check dock onsite"
                else:
                    self.cancel("shutdown")
        if self.worker:
            self.worker.join()

    def observe(self, msg):
        slots = [_decode_slot(i, s) for i, s in enumerate(msg.data)]
        currents = [s["current_a"] for s in slots if s["state"] == "present"]
        if len(slots) > 2 or any(s["state"] not in ("present", "placeholder") for s in slots):
            currents = []
        self.sample = self.clock(), currents

    def read(self, typ, cmd, payload=None):
        reply = self.nodes.native.request(typ, cmd, payload)
        body = reply["PatrolDevice"]
        data = body["Items"]
        self.raw[f"{typ}/{cmd}"] = self.clock(), body
        if (body["Type"], body["Command"]) != (typ, cmd) or not isinstance(data, dict):
            raise ValueError("invalid response")
        codes = [part[key] for part in (body, data) for key in ("ErrorCode", "ErrCode") if key in part]
        if any(type(code) is not int for code in codes):
            raise ValueError("invalid result code")
        if any(codes):
            raise Rejected(f"{typ}/{cmd}: {codes}")
        if typ not in (1002, 1007) and not codes:
            raise ValueError("missing acknowledgement")
        return data

    def pushed(self, typ, cmd):
        stamp, payload = self.nodes.native.report(typ, cmd)
        now = self.clock()
        if stamp is None or not 0 <= now - stamp <= 3:
            raise RuntimeError(f"stale or missing push {typ}/{cmd}")
        body = payload["PatrolDevice"]
        if (body["Type"], body["Command"]) != (typ, cmd) or not isinstance(body["Items"], dict):
            raise ValueError("invalid pushed report")
        self.raw[f"{typ}/{cmd}"] = stamp, body
        return body["Items"]

    def basic(self):
        return self.pushed(1002, 6)["BasicStatus"]

    def charge(self):
        value = (self.basic() if self.mode == "direct" else self.read(1002, 6)["BasicStatus"])["Charge"]
        if type(value) is not int or value not in range(6):
            raise ValueError("invalid Charge")
        return value

    def navigation(self):
        value = (self.pushed(1002, 7)["NavStatus"]["Status"] if self.mode == "direct"
                 else self.read(1007, 1)["Status"])
        if type(value) is not int or value not in range(5):
            raise ValueError("invalid Status")
        return value

    def submit_direct(self):
        # Direct docking operates on the vendor reflector-relative docking controller,
        # not the map-localization pose. Never silently fall back between modes.
        if self.navigation() != 0:
            raise RuntimeError("native navigation not idle")
        basic = self.basic()
        if (basic.get("Version") != "PRO" or basic.get("MotionState") != 17
                or basic.get("HES") != 0 or basic.get("Sleep") != 0
                or basic.get("ControlUsageMode") not in (0, 1) or basic.get("Charge") != 0
                or any(type(basic.get(k)) is not int for k in
                       ("MotionState", "HES", "Sleep", "ControlUsageMode", "Charge"))):
            raise RuntimeError("direct docking requires awake, standing, idle Pro in manual/navigation mode without E-stop")
        if self.estop.is_set() or self.done.is_set() or self.clock() >= self.deadline:
            raise RuntimeError("stopped or timeout")
        self.attempt = 1
        self.phase, self.busy, self.error = "docking", True, None
        self.sample = None, []
        self.submitted_at = self.clock()
        try:
            self.read(2, 24, {"Charge": 1})
        except Rejected as exc:
            self.phase, self.busy, self.error = "failed", False, str(exc)
        except Exception as exc:
            # An unacknowledged request may already have initiated motion. Do not retry,
            # issue a blind exit, or release the local chassis guard.
            self.phase, self.error = "unknown", str(exc)

    def submit(self):
        if self.navigation() != 0 or self.charge() != 0:
            raise RuntimeError("native controller not idle")
        if self.clock() >= self.deadline:
            self.phase, self.busy = "timeout", False
            return
        if self.estop.is_set() or self.done.is_set():
            raise RuntimeError("stopped")
        self.attempt += 1
        self.phase, self.busy, self.error = "navigating", True, None
        self.sample = None, []
        try:
            self.read(1003, 1, self.goal)
        except Rejected as exc:
            self.error = str(exc)
            self.busy = self.attempt <= self.retries
            self.phase = "retry" if self.busy else "failed"

    def cancel(self, reason):
        if self.phase == "retry":
            self.phase, self.busy = reason, False
            return
        try:
            if self.mode == "direct":
                # No navigation cancel for a reflector-relative session. Never move an
                # E-stopped machine or interfere with another navigation session.
                if self.estop.is_set() or self.navigation() != 0:
                    raise RuntimeError("unsafe direct cancellation; check onsite")
                basic = self.basic()
                if type(basic.get("HES")) is not int or basic["HES"] != 0:
                    raise RuntimeError("E-stop active or unknown")
                charge = basic.get("Charge")
                if type(charge) is not int or charge not in range(6):
                    raise ValueError("invalid Charge")
                if self.raw["1002/6"][0] <= self.submitted_at:
                    raise RuntimeError("no fresh post-start dock status")
                if charge == 0:
                    raise RuntimeError("idle report cannot confirm pending direct start cancelled")
            else:
                self.read(1004, 1)
                charge = self.charge()
            if charge in (1, 2):
                self.read(2, 24, {"Charge": 0})
            elif charge not in (0, 3):
                raise RuntimeError("unknown dock condition")
            self.phase = reason
            if self.mode == "direct":
                self.submitted_at = self.clock()  # require a new push after exit
            self.busy = True
        except Exception as exc:
            self.phase, self.busy = "unknown", True
            self.error = f"{self.error or reason}: cancel failed: {exc}"

    def tick(self):
        with self.lock:
            if self.estop.is_set() and self.busy:
                self.phase, self.error = "unknown", "soft_estop"
            if not self.busy or self.phase == "unknown":
                return
            try:
                if self.phase in ("cancelled_request", "timeout", "reset_request", "failed", "shutdown"):
                    if self.navigation() == 0 and self.charge() == 0:
                        if self.mode == "direct" and self.raw["1002/6"][0] <= self.submitted_at:
                            return
                        self.busy = False
                        if self.phase in ("cancelled_request", "reset_request"):
                            self.phase = "idle"
                    return
                if self.phase not in ("charging", "ended", "evidence_lost") and self.clock() >= self.deadline:
                    self.cancel("timeout")
                    return
                if self.phase == "retry":
                    self.submit()
                    return
                nav = self.navigation()
                if self.mode == "direct":
                    basic = self.basic()
                    if (nav != 0 or type(basic.get("HES")) is not int or basic["HES"] != 0
                            or type(basic.get("ControlUsageMode")) is not int
                            or basic["ControlUsageMode"] not in (0, 1)):
                        raise RuntimeError("external navigation, mode change or E-stop during direct docking")
                    charge = basic.get("Charge")
                    if type(charge) is not int or charge not in range(6):
                        raise ValueError("invalid Charge")
                    if self.raw["1002/6"][0] <= self.submitted_at:
                        return  # wait for a post-submission push, not the old idle report
                else:
                    charge = self.charge()
                stamp, currents = self.sample
                evidence = (stamp is not None and self.clock() - stamp <= 3
                            and currents and sum(currents) * self.sign > 0)
                if self.phase in ("charging", "evidence_lost"):
                    self.phase = "charging" if evidence else "evidence_lost"
                    if charge != 2:
                        self.phase = "ended"
                        self.busy = charge != 0 or nav != 0
                    return
                if self.phase == "ended":
                    self.busy = charge != 0 or nav != 0
                    return
                if self.clock() >= self.deadline:
                    self.cancel("timeout")
                    return
                if nav == 4 or charge >= 3:
                    raise RuntimeError(f"unexpected Status={nav}, Charge={charge}")
                self.phase = (("docking" if self.mode == "direct" else "navigating"), "docking", "verifying")[charge]
                if charge == 2 and evidence:
                    self.phase = "charging"
            except Exception as exc:
                self.error = str(exc)
                if self.mode == "direct":
                    # Unknown status must not produce an automatic exit command.
                    self.phase = "unknown"
                elif self.phase in ("navigating", "docking", "verifying", "retry"):
                    self.cancel("failed")
                else:
                    self.phase = "unknown"

    def status(self):
        stamp, currents = self.sample
        now = self.clock()
        phase = self.phase
        if phase == "charging":
            report_time = self.raw["1002/6"][0]
            if (stamp is None or now - min(stamp, report_time) > 3
                    or not currents or sum(currents) * self.sign <= 0):
                phase = "evidence_lost"
        return dict(phase=phase, mode=self.mode, busy=self.busy, ready=self.ready, attempt=self.attempt,
                    error=self.error, currents_a=currents,
                    battery_age_s=None if stamp is None else now - stamp,
                    reports={k: dict(age_s=now-t, raw=v) for k, (t, v) in self.raw.items()})

    def run(self):
        while not self.done.wait(0.5):
            self.tick()
            try:
                self.publisher.publish(self.message(data=json.dumps(self.dispatch("status", {}))))
            except Exception as exc:
                self.error = f"publish: {exc}"

    def dispatch(self, action, args):
        with self.lock:
            if action == "info" or (action == "start" and not (args.keys() - {"_tool_name"})):
                return {"state": "ready", **self.status()}
            if action == "stop":
                return {"state": "idle" if not self.busy else "busy", **self.status()}
            if action == "status":
                return self.status()
            if not self.ready or not self.enabled:
                raise RuntimeError("auto_charge disabled or unavailable")
            if action == "cancel":
                if self.busy:
                    if self.mode != "direct":
                        self.estop.clear()
                    self.cancel("cancelled_request")
            elif action == "reset":
                if args.get("confirm") is not True:
                    raise ValueError("confirm=true required")
                if (self.phase in ("navigating", "docking", "verifying", "retry")
                        or self.nodes._motion_command or self.nodes._active_motion
                        or self.navigation() != 0):
                    raise RuntimeError("cancel navigation first")
                self.busy, self.phase = True, "unknown"
                self.read(2, 24, {"Charge": 2})
                self.estop.clear()
                if self.mode == "direct":
                    self.submitted_at = self.clock()
                self.phase = "reset_request"
            elif action in ("start", "dock"):
                if self.busy or self.nodes._motion_command or self.nodes._active_motion:
                    raise RuntimeError("chassis busy")
                if type(self.sign) is not int or self.sign not in (-1, 1):
                    raise ValueError("calibrate current_sign first")
                if action == "dock":
                    if args.get("confirm_at_dock") is not True:
                        raise ValueError("confirm_at_dock=true required from onsite operator")
                    if args.keys() - {"_tool_name", "confirm_at_dock", "timeout"}:
                        raise ValueError("dock does not accept coordinates or retries")
                    timeout = args.get("timeout", 180)
                    if type(timeout) is not int or not 5 <= timeout <= 1800:
                        raise ValueError("timeout")
                    if self.estop.is_set():
                        raise RuntimeError("soft E-stop latched")
                    self.mode, self.retries = "direct", 0
                else:
                    self.goal, timeout, self.retries = parameters(args)
                    self.mode = "navigation"
                    self.estop.clear()
                self.deadline = self.clock() + timeout
                self.attempt, self.raw = 0, {}
                self.submitted_at = None
                try:
                    if self.mode == "direct":
                        self.submit_direct()
                    else:
                        self.submit()
                except Exception as exc:
                    self.error = str(exc)
                    if self.busy:
                        self.cancel("failed")
                    else:
                        self.phase = "failed"
            else:
                raise ValueError(action)
            return self.status()
