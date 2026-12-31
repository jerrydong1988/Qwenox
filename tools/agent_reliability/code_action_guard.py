"""Guard the fixed parser.py exercise in the R14/R23 client.

Only public tool results are available here. Private grading remains separate.
"""
from edit_guard import RevisionHistory, digest


class CodeActionGuard:
    def __init__(self, run_dir):
        self.path = run_dir / "parser.py"
        self.history = RevisionHistory()
        self.initial = self.current()
        self.resources = set()
        self.baseline_tested = False
        self.passing = None
        self.stop_reason = None

    def current(self):
        # Same canonical text format as fixture.code_action(test).
        return digest(self.path.read_text(encoding="utf8").encode("utf8"))

    def reject(self, reason):
        self.stop_reason = reason
        return {"ok": False, "error": {"code": reason, "recoverable": False}}

    def dispatch(self, fixture, scenario, name, args, root):
        if self.stop_reason:
            return self.reject(self.stop_reason)
        if scenario != "code" or root / "parser.py" != self.path:
            raise ValueError("wrong code task")
        action = args.get("action") if name == "code_action" else None
        replacing = action == "replace" and isinstance(args.get("source"), str)
        if replacing:
            before = self.current()
            source = args["source"].replace("\r\n", "\n").replace("\r", "\n")
            after = digest(source.encode("utf8"))
            reason = self.history.conflict(before, after, after)
            if reason:
                return self.reject(reason)
        try:
            value = fixture.dispatch(scenario, name, args, root)
        except Exception:
            if replacing:
                return self.reject("write_uncertain")
            raise
        if replacing:
            # The fixture may reject a candidate before touching the file.
            try:
                actual = self.current()
            except (OSError, UnicodeError):
                return self.reject("write_uncertain")
            if not value.get("ok"):
                return value if actual == before else self.reject("write_uncertain")
            if actual != after:
                return self.reject("write_uncertain")
            self.history.committed(before, after, after)
            self.passing = None
        elif value.get("ok"):
            result = value["result"]
            if name == "read_resource":
                self.resources.add(args["resource"])
            elif action == "test":
                version = result["source_sha256"]
                if not self.history.seen and version == self.initial:
                    self.baseline_tested = True
                self.passing = version if result["success"] and self.current() == version else None
            elif name == "submit_result":
                answer = args["result"]
                if (result.get("stored") and answer.get("tests_passed") is True
                        and isinstance(answer.get("summary"), str) and answer["summary"].strip()
                        and {"overview", "parser", "tests"} <= self.resources
                        and self.baseline_tested and self.history.seen
                        and self.passing != self.initial and self.passing == self.current()):
                    self.stop_reason = "verified_submission"
        return value
