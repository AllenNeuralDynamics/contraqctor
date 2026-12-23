from contraqctor.qc.base import Runner, Suite


class _Suite(Suite):
    def test_a(self):
        return self.pass_test(None, "a")

    def test_b_timing(self):
        return self.pass_test(None, "b")

    def test_c_timing(self):
        return self.pass_test(None, "c")


def _names(results):
    return sorted(r.test_name for group in results.values() for r in group)


def test_runner_exclude_by_name():
    runner = Runner().add_suite(_Suite(), "g", exclude=["test_a"])
    assert _names(runner.run_all()) == ["test_b_timing", "test_c_timing"]


def test_runner_exclude_by_pattern_is_per_suite():
    runner = Runner()
    runner.add_suite(_Suite(), "g", exclude=["test_*_timing"])
    runner.add_suite(_Suite(), "h")
    results = runner.run_all()
    assert [r.test_name for r in results["g"]] == ["test_a"]
    assert len(results["h"]) == 3


def test_suite_disabled_tests_class_attribute():
    class Disabled(_Suite):
        disabled_tests = ("test_b_timing",)

    assert sorted(t.__name__ for t in Disabled().get_tests()) == ["test_a", "test_c_timing"]


def test_suite_disabled_tests_instance_override():
    suite = _Suite()
    suite.disabled_tests = ["test_*"]
    assert list(suite.get_tests()) == []
    assert len(list(_Suite().get_tests())) == 3
