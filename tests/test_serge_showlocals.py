import unittest

from transformersci.agentic.serge_showlocals import show_compared_values
from transformersci.agentic.serge_verify_verdict import distill_failure


def _fails(actual, expected, **kwargs):
    raise AssertionError("Tensor-likes are not close!")


class ShowComparedValuesTest(unittest.TestCase):
    def _message(self, *args, **kwargs):
        with self.assertRaises(AssertionError) as ctx:
            show_compared_values(_fails)(*args, **kwargs)
        return str(ctx.exception)

    def test_appends_both_values_after_the_original_message(self):
        message = self._message([1.0], [2.0], rtol=1e-3)
        self.assertTrue(message.startswith("Tensor-likes are not close!"))
        self.assertIn("1st argument = [1.0]", message)
        self.assertIn("2nd argument = [2.0]", message)

    def test_keyword_arguments(self):
        for args, kwargs in (
            ((), {"expected": [2.0], "actual": [1.0]}),
            (([1.0],), {"expected": [2.0]}),
        ):
            message = self._message(*args, **kwargs)
            self.assertIn("1st argument = [1.0]\n2nd argument = [2.0]", message)

    def test_unprintable_value_keeps_the_failure(self):
        class Broken:
            def __repr__(self):
                raise RuntimeError("CUDA error")

        message = self._message(Broken(), [2.0])
        self.assertIn("1st argument = <unprintable Broken: RuntimeError>", message)

    def test_other_errors_and_passes_are_untouched(self):
        self.assertIsNone(show_compared_values(lambda a, b: None)(1, 1))

        def boom(a, b):
            raise ValueError("bad shapes")

        with self.assertRaisesRegex(ValueError, "^bad shapes$"):
            show_compared_values(boom)(1, 2)

    def test_compared_slice_survives_the_distiller(self):
        class Fake:  # prints like the BLT failure: 60 compared values
            def __repr__(self):
                return (
                    "tensor([" + ", ".join(["-10.500000"] * 59 + ["-9.812500"]) + "])"
                )

        text = (
            self._message(Fake(), Fake())
            + "\noutput = tensor(["
            + "1.0, " * 9000
            + "])"
        )
        out = distill_failure(text)
        self.assertEqual(out.count("-9.812500"), 2)
        self.assertIn("chars elided", out)


if __name__ == "__main__":
    unittest.main()
