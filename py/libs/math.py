"""Math utility functions for formula evaluation."""
import ast
import math
import operator
from functools import partial


_MAX_FORMULA_LENGTH = 2048
_MAX_NODES = 128
_MAX_DEPTH = 24
_MAX_ROWS = 10_000
_MAX_WORK = 200_000
_MAX_INTEGER_BITS = 1024

_CONSTANTS = {"pi": math.pi, "e": math.e}
_VARIABLES = ("a", "b", "c", "d")
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_COMPARE = {
    ast.Gt: operator.gt, ast.Lt: operator.lt, ast.GtE: operator.ge,
    ast.LtE: operator.le, ast.Eq: operator.eq, ast.NotEq: operator.ne,
}


def _bounded_number(value):
    if type(value) in (int, bool):
        if value.bit_length() <= _MAX_INTEGER_BITS:
            return value
    elif type(value) is float:
        return value
    raise ValueError("公式数值超出范围")


def _pow(charge, /, base, exp, mod=None):
    if mod is not None:
        if abs(exp) > 4096:
            raise ValueError("公式模幂指数超出范围")
        if isinstance(exp, int) and isinstance(mod, int):
            steps = abs(exp).bit_length()
            if exp < 0:
                steps += mod.bit_length()  # Computing a modular inverse also takes work.
            charge(steps * max(1, (mod.bit_length() + 63) // 64))
        return pow(base, exp, mod)
    if isinstance(base, int) and isinstance(exp, int) and exp > 0 and abs(base) > 1:
        # Bound the allocation before computing an integer power.
        if (base.bit_length() - 1) * exp >= _MAX_INTEGER_BITS:
            raise ValueError("公式整数幂超出范围")
        result_words = (base.bit_length() * exp + 63) // 64
        charge(exp.bit_length() * result_words)
    return pow(base, exp)


def _round(number, ndigits=None):
    if isinstance(number, int) and isinstance(ndigits, int) and -3 * ndigits > number.bit_length():
        # Every permitted integer rounds to zero at this precision.
        return 0
    return round(number, ndigits)


_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
_FUNCTIONS = {"abs": abs, "round": _round}
_FUNCTIONS.update({
    name: getattr(math, name)
    for name in ("ceil", "floor", "sqrt", "exp", "log", "log10",
                 "sin", "cos", "tan", "asin", "acos", "atan")
})
_KEYWORDS = {"pow": {"base", "exp", "mod"}, "round": {"number", "ndigits"}}


def _compile_formula(node, power, depth=0):
    """Translate only the permitted expression nodes into numeric operations."""
    if depth > _MAX_DEPTH:
        raise ValueError("公式嵌套过深")

    def child(expr):
        return _compile_formula(expr, power, depth + 1)

    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = _bounded_number(node.value)
        return lambda env: value
    if isinstance(node, ast.Name):
        if node.id in _VARIABLES:
            return operator.itemgetter(node.id)
        if node.id in _CONSTANTS:
            value = _CONSTANTS[node.id]
            return lambda env: value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        op, operand = _UNARY[type(node.op)], child(node.operand)
        return lambda env: _bounded_number(op(operand(env)))
    if isinstance(node, ast.BinOp):
        op = power if isinstance(node.op, ast.Pow) else _BINARY.get(type(node.op))
        if op is not None:
            left, right = child(node.left), child(node.right)
            return lambda env: _bounded_number(op(left(env), right(env)))
    if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
        left = child(node.left)
        comparisons = [(_COMPARE[type(op)], child(right)) for op, right in zip(node.ops, node.comparators)]

        def compare(env):
            value = left(env)
            for op, operand in comparisons:
                other = operand(env)
                if not op(value, other):
                    return False
                value = other
            return True

        return compare
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        fn = power if name == "pow" else _FUNCTIONS.get(name)
        if (fn is not None and len(node.args) + len(node.keywords) <= 3
                and all(kw.arg in _KEYWORDS.get(name, ()) for kw in node.keywords)):
            args = [child(arg) for arg in node.args]
            kwargs = [(kw.arg, child(kw.value)) for kw in node.keywords]
            if len({key for key, _ in kwargs}) != len(kwargs):
                raise ValueError("公式关键字参数重复")
            return lambda env: _bounded_number(fn(
                *(arg(env) for arg in args), **{key: arg(env) for key, arg in kwargs}
            ))
    raise ValueError("公式包含不支持的语法")


def evaluate_formula(formula: str, a=0, b=0, c=0, d=0):
    """Evaluate numeric expressions with a–d, pi, e and the allowed math functions.

    Comparisons retain Python's chained comparison behavior. List and tuple
    inputs are broadcast element by element, repeating the last item of a
    shorter sequence. The result is a float or a list of floats.
    """
    if type(formula) is not str or len(formula) > _MAX_FORMULA_LENGTH:
        raise ValueError("公式类型无效或长度超出限制")

    try:
        tree = ast.parse(formula.strip(), mode="eval")
        count = sum(1 for _ in ast.walk(tree))
        if count > _MAX_NODES:
            raise ValueError("公式过于复杂")
        values = dict(zip(_VARIABLES, (a, b, c, d)))
        sequences = {k: v for k, v in values.items() if isinstance(v, (list, tuple))}
        rows = max(map(len, sequences.values()), default=1)
        if rows > _MAX_ROWS or rows * count > _MAX_WORK:
            raise ValueError("公式批量运算超出限制")
        remaining = _MAX_WORK - rows * count

        def charge(cost):
            nonlocal remaining
            remaining -= cost
            if remaining < 0:
                raise ValueError("公式幂运算超出计算量限制")

        calculate = _compile_formula(tree.body, partial(_pow, charge))
        if rows == 0:
            return []
        if any(not v for v in sequences.values()):
            raise ValueError("不能将空列表与非空列表一起计算")

        def as_number(value):
            if isinstance(value, (str, bytes, bytearray)) and len(value) > _MAX_FORMULA_LENGTH:
                raise ValueError("公式输入数值过长")
            return _bounded_number(float(value))

        env = {k: as_number(v) for k, v in values.items() if k not in sequences}
        if not sequences:
            return float(calculate(env))
        results = []
        for i in range(rows):
            env.update({k: as_number(v[min(i, len(v) - 1)]) for k, v in sequences.items()})
            results.append(float(calculate(env)))
        return results
    except (ArithmeticError, SyntaxError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"公式计算错误: {exc}") from exc


def ceil_value(value: float) -> int:
    """向上取整"""
    return math.ceil(value)


def floor_value(value: float) -> int:
    """向下取整"""
    return math.floor(value)


def round_value(value: float, decimals: int = 0) -> float:
    """
    四舍五入
    
    Args:
        value: 要取整的值
        decimals: 保留小数位数
    
    Returns:
        四舍五入后的值
    """
    return round(value, decimals)


def power(base: float, exponent: float) -> float:
    """计算幂运算"""
    return math.pow(base, exponent)


def sqrt_value(value: float) -> float:
    """计算平方根"""
    if value < 0:
        raise ValueError("不能对负数求平方根")
    return math.sqrt(value)


def add(a: float, b: float) -> float:
    """加法"""
    return a + b


def subtract(a: float, b: float) -> float:
    """减法"""
    return a - b


def multiply(a: float, b: float) -> float:
    """乘法"""
    return a * b


def divide(a: float, b: float) -> float:
    """除法"""
    if b == 0:
        raise ValueError("除数不能为零")
    return a / b
