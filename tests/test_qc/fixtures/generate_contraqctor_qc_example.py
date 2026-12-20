"""Generate the example ``contraqctor_qc`` folder used by downstream consumers (e.g. the browser).

Run from the repository root to refresh the committed example:

    uv run python tests/test_qc/fixtures/generate_contraqctor_qc_example.py

It writes ``tests/test_qc/fixtures/contraqctor_qc_example/``: one suite with a passing test
(metrics), a failing test (a table), a warning, a skip, an error and a figure artifact, run on a
small dataset with session and rig metadata; a camera suite run on each instance of a dynamic
collection (``FaceCamera`` and ``SideCamera``, so the key ends in ``[*]``); and a suite that
checks no stream (``stream: null``).
"""

import dataclasses
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from contraqctor.contract import Dataset, JsonMetadata
from contraqctor.contract.json import Json
from contraqctor.contract.mux import MapFromPaths
from contraqctor.qc._context_extensions import ContextExportableObj
from contraqctor.qc.base import Runner, Suite
from contraqctor.qc.results import RESULTS_FOLDER, MetricSpec, write_results

HERE = Path(__file__).parent
EXAMPLE = HERE / "contraqctor_qc_example"

SESSION = {
    "subject": "000000",
    "version": "0.13.9",
    "date": "2026-01-01T12:00:00Z",
    "experiment": "Example",
    "experimenter": ["Example Person"],
}
RIG = {"version": "1.0.0", "computer_name": "RIG-PC", "rig_name": "example-rig"}


class ExampleDataset(Dataset):
    """A tiny dataset with metadata and one stream."""

    version = "1.0.0"
    metadata = JsonMetadata("behavior/Logs", session_path="session_input.json", rig_path="rig_input.json")
    events = Json("behavior/events.json")
    cameras = MapFromPaths("behavior/cameras", factory=Json, include=["*.json"])


class EventsQc(Suite):
    """Checks of the events stream."""

    # Fixed so the suite path does not depend on how this file is loaded (script or import).
    __module__ = "example.qc"

    def __init__(self, stream):
        self.stream = stream

    def test_event_rate(self):
        """The event rate is within the expected range."""
        return self.pass_test(
            {"rate_hz": 30.0, "n_events": 900},
            "Event rate is nominal.",
            metric_specs={"rate_hz": MetricSpec(unit="Hz", min=25.0, max=35.0)},
        )

    def test_register_errors(self):
        """Every request got a response."""
        return self.fail_test(
            None,
            "Some requests got no response.",
            context={
                "register_errors": [
                    {"register": "Motor2MoveAbsolute", "requests": 3, "responses": 1},
                    {"register": "OutputSet", "requests": 2, "responses": 0},
                ]
            },
        )

    def test_clock_drift(self):
        """Clock drift is small."""
        return self.warn_test({"drift_ms": 4.2}, "Clock drift is higher than usual.")

    def test_video_sync(self):
        """Video frames are synchronized to the events."""
        return self.skip_test("No video in this session.")

    def test_parse_events(self):
        """Every event can be parsed."""
        raise ValueError("Unexpected event type 'foo'.")

    def test_event_plot(self):
        """Plot of the event times."""
        fig, ax = plt.subplots(figsize=(3, 2), dpi=50)
        ax.plot([0, 1, 2, 3], [0, 1, 4, 9])
        ax.set_title("Events")
        return self.pass_test(None, "Plot created.", context=ContextExportableObj.as_context(fig))


class CameraQc(Suite):
    """Checks of one camera."""

    __module__ = "example.qc"

    def __init__(self, stream):
        self.stream = stream

    def test_frame_rate(self):
        """The camera frame rate is within the expected range."""
        return self.pass_test(
            {"frame_rate_hz": 60.0},
            "Frame rate is nominal.",
            metric_specs={"frame_rate_hz": MetricSpec(unit="Hz", min=59.0, max=61.0)},
        )


class SessionQc(Suite):
    """Checks of the session as a whole; it checks no stream."""

    __module__ = "example.qc"

    def test_session_duration(self):
        """The session lasted long enough."""
        return self.pass_test({"duration_s": 3600.0}, "Session duration is nominal.")


def _strip_paths(traceback: str | None) -> str | None:
    """Keep only the file names in a traceback so the example does not depend on the machine."""
    if traceback is None:
        return None
    return re.sub(r'File "[^"]*[\\/]([^"\\/]+)"', r'File "\1"', traceback)


def generate(folder: Path) -> Path:
    """Run the example suite and write its ``contraqctor_qc`` folder inside ``folder``.

    Args:
        folder: Parent folder of the ``contraqctor_qc`` folder.

    Returns:
        The ``contraqctor_qc`` folder.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        logs = root / "behavior" / "Logs"
        logs.mkdir(parents=True)
        (logs / "session_input.json").write_text(json.dumps(SESSION), encoding="utf-8")
        (logs / "rig_input.json").write_text(json.dumps(RIG), encoding="utf-8")
        (root / "behavior" / "events.json").write_text(json.dumps({"events": []}), encoding="utf-8")
        cameras = root / "behavior" / "cameras"
        cameras.mkdir()
        for camera in ("FaceCamera", "SideCamera"):
            (cameras / f"{camera}.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
        dataset = ExampleDataset(root)
        runner = Runner().add_suite(EventsQc(dataset.events), "Behavior")
        for camera in dataset.cameras:
            runner.add_suite(CameraQc(camera), "Cameras")
        runner.add_suite(SessionQc(), "Session")
        results = runner.run_all()
        results = {
            group: [dataclasses.replace(r, traceback=_strip_paths(r.traceback)) for r in items]
            for group, items in results.items()
        }
        out = write_results(results, folder, dataset=dataset)
    plt.close("all")
    return out


def main() -> None:
    """Regenerate the committed example folder."""
    with tempfile.TemporaryDirectory() as tmp:
        out = generate(Path(tmp))
        if EXAMPLE.exists():
            shutil.rmtree(EXAMPLE)
        shutil.copytree(out, EXAMPLE)
    assert out.name == RESULTS_FOLDER
    print(f"Wrote {EXAMPLE}", file=sys.stderr)


if __name__ == "__main__":
    main()
