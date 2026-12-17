import importlib.util
from pathlib import Path
import unittest


SPEC = importlib.util.spec_from_file_location(
    "easyuse_math", Path(__file__).resolve().parents[1] / "py" / "libs" / "math.py"
)
math_utils = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(math_utils)
evaluate = math_utils.evaluate_formula


class SimpleMathTests(unittest.TestCase):
    def test_numeric_formulas(self):
        for formula, expected in (
            ("-2**2 + +3*4 - 7//3 + 7%3", 7.0),
            ("(2**53 + 1) - 2**53", 1.0),
            ("round(5/2) + round(3/2)", 4.0),
            ("round(number=1/3, ndigits=2)", 0.33),
            ("round(125, -1) + round(135, -1)", 260.0),
            ("round(10**300, -310)", 0.0),
            ("pow(2, 8, 7) + pow(base=2, exp=3)", 12.0),
            ("pow(base=2, exp=-1, mod=5)", 3.0),
            ("sin(pi/2) + cos(0) + tan(0)", 2.0),
            ("asin(0) + acos(1) + atan(0)", 0.0),
            ("sqrt(9) + log(e) + log(8, 2) + log10(100) + exp(0)", 10.0),
            ("abs(-3) + ceil(1.2) + floor(1.8)", 6.0),
            ("0 < 2 <= 2 != 3", 1.0),
            ("2 < 1 < 1/0", 0.0),
            ("(a>b)*b+(a<=b)*a", 2.0),
            ("(a==b) + (a>=b) + d", 4.0),
        ):
            with self.subTest(formula=formula):
                result = evaluate(formula, 2, 3, d=4)
                self.assertIs(type(result), float)
                self.assertAlmostEqual(result, expected)

    def test_sequence_broadcast_and_empty_inputs(self):
        self.assertEqual(evaluate("a + b + c", [1, 2, 3], (10, 20), "0.5"), [11.5, 22.5, 23.5])
        self.assertEqual(evaluate("a + b", [], ()), [])
        with self.assertRaises(ValueError):
            evaluate("a + b", [], [1])

    def test_nonfinite_inputs_and_intermediates_can_produce_finite_results(self):
        self.assertEqual(evaluate("a > b", [float("inf"), float("nan"), 1], 0), [1.0, 0.0, 1.0])
        self.assertEqual(evaluate("1 / (1e308 * 2)"), 0.0)

    def test_unlisted_syntax_and_numeric_errors(self):
        for formula in ("[1, 2]", "a << 2", "sum(1, 2)", "x + 1", "'text'", "1/0", "sqrt(-1)"):
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                evaluate(formula)

    def test_resource_limits(self):
        for formula, value, reason in (
            (" " * 2048 + "1", 0, "长度"),
            ("+" * 30 + "1", 0, "嵌套"),
            ("(" + "+".join(["1"] * 22) + ")+(" + "+".join(["1"] * 22) + ")", 0, "复杂"),
            ("2**2000", 0, "整数幂"),
            ("pow(2, 2000)", 0, "整数幂"),
            ("pow(2, 5000, 7)", 0, "模幂"),
            ("a", [1] * 10_001, "批量"),
            ("+".join(["a"] * 20), [1] * 10_000, "批量"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                evaluate(formula, value)

    def test_batch_budget_counts_integer_power_cost(self):
        formula = "pow(2, 4096, 2**900 - 1) > a"
        self.assertEqual(evaluate(formula, [0, 1]), [1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "幂运算超出计算量"):
            evaluate(formula, [0] * 2000)
