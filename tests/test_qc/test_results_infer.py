"""Tests for inferring metrics, tables, data and exportables from a QC Result."""

import logging

import numpy as np

from contraqctor.qc._context_extensions import ContextExportableObj
from contraqctor.qc.base import Result, Status, Suite
from contraqctor.qc.results import MetricSpec, Outputs, infer_outputs


def _result(result=None, context=None, **kwargs) -> Result:
    return Result(
        status=Status.PASSED,
        result=result,
        test_name="test_x",
        suite_name="S",
        context=context,
        **kwargs,
    )


def test_scalar_result():
    out = infer_outputs(_result(np.float64(249.99)))
    assert isinstance(out, Outputs)
    assert out.metrics == {"value": 249.99}
    assert type(out.metrics["value"]) is float
    assert out.data is None


def test_flat_dict_result():
    out = infer_outputs(_result({"total_ticks": np.int64(20158017), "max_jump": np.int64(57)}))
    assert out.metrics == {"total_ticks": 20158017, "max_jump": 57}
    assert all(type(v) is int for v in out.metrics.values())
    assert out.data is None


def test_records_become_table():
    out = infer_outputs(
        _result(context={"register_errors": [{"register": "Motor2MoveAbsolute", "requests": 1, "responses": 0}]})
    )
    assert out.tables["register_errors"] == [{"register": "Motor2MoveAbsolute", "requests": 1, "responses": 0}]
    assert len(out.tables["register_errors"]) == 1
    assert out.data is None


def test_asset_is_exportable_and_metrics_not_duplicated():
    fig = object()
    out = infer_outputs(_result({"mean": 0.03}, context={"asset": ContextExportableObj(fig), "mean": 0.03}))
    assert "asset" in out.exportables
    assert out.exportables["asset"].asset is fig
    assert out.metrics == {"mean": 0.03}
    assert out.data is None


def test_nan_and_inf_become_none():
    out = infer_outputs(_result({"a": float("nan"), "b": np.inf}))
    assert out.metrics == {"a": None, "b": None}


def test_array_goes_to_data():
    out = infer_outputs(_result(np.arange(3)))
    assert out.data == {"result": [0, 1, 2]}
    assert out.metrics == {}


def test_unknown_object_falls_back_to_repr(caplog):
    with caplog.at_level(logging.WARNING):
        out = infer_outputs(_result(object()))
    assert isinstance(out.data["result"], str)
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_explicit_metrics_win():
    class _Suite(Suite):
        def test_explicit(self):
            return self.pass_test(5, metrics={"value": 7}, metric_specs={"value": MetricSpec(max=10)})

    result = _Suite().test_explicit()
    out = infer_outputs(result)
    assert out.metrics == {"value": 7}
    assert out.metric_specs["value"].max == 10


def test_explicit_keywords_on_warn_and_fail():
    class _Suite(Suite):
        def test_warn(self):
            return self.warn_test(1, "w", tables={"t": [{"a": 1}]})

        def test_fail(self):
            return self.fail_test(None, "f", context={"x": "y"}, metrics={"m": np.int32(3)})

    warn = _Suite().test_warn()
    fail = _Suite().test_fail()
    assert warn.tables == {"t": [{"a": 1}]}
    assert infer_outputs(warn).tables == {"t": [{"a": 1}]}
    fail_out = infer_outputs(fail)
    assert fail_out.metrics == {"m": 3}
    assert type(fail_out.metrics["m"]) is int
    assert fail_out.data == {"context": {"x": "y"}}


def test_context_scalar_with_different_value_stays_in_data():
    out = infer_outputs(_result({"mean": 0.03}, context={"mean": 0.5, "limits": {"low": 0, "high": 1}}))
    assert out.metrics == {"mean": 0.03}
    assert out.data == {"context": {"mean": 0.5, "limits": {"low": 0, "high": 1}}}


def test_table_rows_are_sanitized():
    out = infer_outputs(_result([{"a": np.int64(1), "b": float("nan"), "c": None}]))
    assert out.tables["result"] == [{"a": 1, "b": None, "c": None}]
    assert type(out.tables["result"][0]["a"]) is int
    assert out.metrics == {}
    assert out.data is None


def test_empty_result_gives_empty_outputs():
    out = infer_outputs(_result())
    assert out.metrics == {}
    assert out.tables == {}
    assert out.metric_specs == {}
    assert out.exportables == {}
    assert out.data is None


def test_explicit_table_with_unusual_cells_does_not_raise(caplog):
    import datetime

    when = datetime.datetime(2026, 12, 19, 12, 0)
    with caplog.at_level(logging.WARNING):
        out = infer_outputs(_result(tables={"t": [{"when": when, "items": [1, 2], "n": 3}]}))
    row = out.tables["t"][0]
    assert isinstance(row["when"], str)
    assert isinstance(row["items"], str)
    assert row["n"] == 3
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_explicit_table_that_is_not_a_list_is_skipped(caplog):
    with caplog.at_level(logging.WARNING):
        out = infer_outputs(_result(tables={"bad": "not a table", "none": None, "ok": [{"a": 1}]}))
    assert out.tables == {"ok": [{"a": 1}]}
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_context_scalar_of_another_type_is_not_a_duplicate():
    out = infer_outputs(_result({"flag": True}, context={"flag": 1}))
    assert out.metrics == {"flag": True}
    assert out.data == {"context": {"flag": 1}}


def test_context_nan_is_not_a_duplicate_of_a_none_metric():
    out = infer_outputs(_result({"a": float("nan")}, context={"a": float("nan")}))
    assert out.metrics == {"a": None}
    assert out.data == {"context": {"a": None}}
