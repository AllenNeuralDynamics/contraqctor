import datetime
import re
import shutil
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from contraqctor.qc import ContextExportableObj
from contraqctor.qc.base import Runner, Suite
from contraqctor.qc.reporters import HtmlReporter
from contraqctor.qc.results import (
    ASSETS_FOLDER,
    RESULTS_FILE,
    Artifact,
    Codec,
    CodecRegistry,
    ResultEntry,
    ResultsFile,
    Summary,
    read_results,
    render_report,
)
from contraqctor.qc.serializers import ContextExportableObjSerializer

EXAMPLE = Path(__file__).parent / "fixtures" / "contraqctor_qc_example"


def _write(folder: Path, results_file: ResultsFile) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RESULTS_FILE).write_text(results_file.model_dump_json(indent=2), encoding="utf-8")
    return folder


def _results_file(entries: list[ResultEntry], session=None, rig=None) -> ResultsFile:
    summary = Summary()
    for entry in entries:
        setattr(summary, entry.status, getattr(summary, entry.status) + 1)
    return ResultsFile(
        created=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        contraqctor_version="0.0.0",
        contract=None,
        session=session,
        rig=rig,
        summary=summary,
        results=entries,
    )


def _entry(**kwargs) -> ResultEntry:
    values = dict(
        group="G", suite="pkg.Suite", test="test_x", stream=None, status="passed", message=None, description=None
    )
    values.update(kwargs)
    return ResultEntry(**values)


def test_render_report_writes_every_result(tmp_path):
    output = render_report(EXAMPLE, tmp_path / "report.html")
    assert output == tmp_path / "report.html"
    html = output.read_text(encoding="utf-8")
    for entry in read_results(EXAMPLE).results:
        assert entry.test in html
        assert entry.status in html
        if entry.message:
            assert entry.message.replace("'", "&#39;") in html


def test_render_report_shows_summary_and_identity(tmp_path):
    html = render_report(EXAMPLE, tmp_path / "report.html").read_text(encoding="utf-8")
    assert "000000" in html
    assert "000000_2026-01-01T120000Z" in html
    assert "example-rig" in html
    assert "2026-01-01" in html
    assert "Behavior" in html
    assert "EventsQc" in html


def test_render_report_embeds_images(tmp_path):
    html = render_report(EXAMPLE, tmp_path / "report.html").read_text(encoding="utf-8")
    assert '<img src="data:image/png;base64,' in html


def test_render_report_shows_metrics_tables_and_errors(tmp_path):
    html = render_report(EXAMPLE, tmp_path / "report.html").read_text(encoding="utf-8")
    for name in ("drift_ms", "rate_hz", "n_events", "Hz"):
        assert name in html
    assert "register_errors" in html
    assert "Motor2MoveAbsolute" in html
    assert "ValueError" in html
    assert "Traceback (most recent call last)" in html


def test_render_report_has_no_external_resources(tmp_path):
    html = render_report(EXAMPLE, tmp_path / "report.html").read_text(encoding="utf-8")
    assert "http" not in html


def test_render_report_escapes_content(tmp_path):
    folder = _write(
        tmp_path / "qc",
        _results_file(
            [_entry(message="<script>alert(1)</script>", metrics={"<b>m</b>": 1})],
            session={"subject": "<i>s</i>"},
        ),
    )
    html = render_report(folder, tmp_path / "report.html").read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<b>m</b>" not in html
    assert "<i>s</i>" not in html


def test_render_report_links_other_artifacts_by_name(tmp_path):
    folder = tmp_path / "qc"
    (folder / ASSETS_FOLDER).mkdir(parents=True)
    (folder / ASSETS_FOLDER / "G.test_x.rows.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    artifact = Artifact(name="rows", codec="csv", media_type="text/csv", path="assets/G.test_x.rows.csv")
    _write(folder, _results_file([_entry(artifacts=[artifact])]))
    html = render_report(folder, folder / "report.html").read_text(encoding="utf-8")
    assert 'href="assets/G.test_x.rows.csv"' in html
    assert "rows" in html
    assert "data:text/csv" not in html


def test_render_report_omits_missing_identity(tmp_path):
    folder = _write(tmp_path / "qc", _results_file([_entry()], session=None, rig={"rig_name": "only-rig"}))
    html = render_report(folder, tmp_path / "report.html").read_text(encoding="utf-8")
    assert "only-rig" in html
    assert "Subject" not in html
    assert "Session" not in html


def test_render_report_accepts_parent_of_old_nested_layout(tmp_path):
    shutil.copytree(EXAMPLE, tmp_path / "contraqctor_qc")
    html = render_report(tmp_path, tmp_path / "report.html").read_text(encoding="utf-8")
    assert "test_event_rate" in html


class _FigureSuite(Suite):
    """Suite producing a figure."""

    def test_figure(self):
        """Makes a figure."""
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        return self.pass_test(None, "figure", context=ContextExportableObj.as_context(fig))


def test_html_reporter_renders_from_results_folder(tmp_path):
    runner = Runner()
    runner.add_suite(_FigureSuite(), "Figures")
    output = tmp_path / "out.html"
    runner.run_all_with_progress(reporter=HtmlReporter(output))
    html = output.read_text(encoding="utf-8")
    assert "test_figure" in html
    assert '<img src="data:image/png;base64,' in html
    assert "http" not in html
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.html"]


class _TextCodec(Codec):
    """Encodes strings as text files."""

    name = "text"
    media_type = "text/plain"
    extension = ".txt"

    def can_encode(self, obj):
        return isinstance(obj, str)

    def encode(self, obj, path):
        path.write_text(obj, encoding="utf-8")

    def decode(self, path):
        return path.read_text(encoding="utf-8")


class _TextSuite(Suite):
    """Suite producing a text artifact."""

    def test_text(self):
        """Makes a text artifact."""
        return self.pass_test(None, "text", context=ContextExportableObj.as_context("hello"))


def test_html_reporter_copies_other_artifacts_next_to_output(tmp_path):
    runner = Runner()
    runner.add_suite(_TextSuite(), "Texts")
    output = tmp_path / "out.html"
    registry = CodecRegistry([_TextCodec()])
    runner.run_all_with_progress(reporter=HtmlReporter(output, registry=registry))
    html = output.read_text(encoding="utf-8")
    match = re.search(r'href="([^"]+)"', html)
    assert match is not None
    assert match.group(1).startswith("out_assets/")
    linked = tmp_path / match.group(1)
    assert linked.read_text(encoding="utf-8") == "hello"


def test_render_report_copies_artifacts_to_assets_dir(tmp_path):
    folder = tmp_path / "qc"
    (folder / ASSETS_FOLDER).mkdir(parents=True)
    (folder / ASSETS_FOLDER / "a.csv").write_text("a\n1\n", encoding="utf-8")
    artifact = Artifact(name="rows", codec="csv", media_type="text/csv", path="assets/a.csv")
    _write(folder, _results_file([_entry(artifacts=[artifact])]))
    output = tmp_path / "web" / "report.html"
    html = render_report(folder, output, assets_dir=tmp_path / "web" / "files").read_text(encoding="utf-8")
    assert 'href="files/a.csv"' in html
    assert (tmp_path / "web" / "files" / "a.csv").read_text(encoding="utf-8") == "a\n1\n"


def test_render_report_names_missing_custom_template(tmp_path):
    with pytest.raises(FileNotFoundError, match="results_report.html"):
        render_report(EXAMPLE, tmp_path / "report.html", template_dir=tmp_path)


def test_html_reporter_warns_on_serializer():
    with pytest.warns(DeprecationWarning, match="CodecRegistry"):
        HtmlReporter("x.html", serializer=ContextExportableObjSerializer())


def test_html_reporter_does_not_warn_without_serializer():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        HtmlReporter("x.html")
