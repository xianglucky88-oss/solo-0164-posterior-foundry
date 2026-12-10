"""处理零质量及极小非零质量的对数运算。"""
from fractions import Fraction
from math import exp, fsum, log, inf, isfinite, frexp, ldexp
import struct

ZERO = -inf
LN2 = log(2.0)
_PACK = struct.pack
_UNPACK = struct.unpack
_QWORD_BITS = 64
_MANT_BITS = 52
_EXP_BIAS = 1023
_EXP_BITS = _QWORD_BITS - _MANT_BITS - 1
_EXP_MASK = (1 << _EXP_BITS) - 1
_SUBNORMAL_EXP = 0
# 把次正规数结果平移回正规数区间所使用的二进制指数位移。
_SUBNORMAL_SHIFT = 750
_MIN_NORMAL_EXP = -1021
_ULP_BIAS = 1074
_ULP_UNIT = Fraction(1, 1 << (_MANT_BITS + _EXP_BIAS + 1))
_SUBNORMAL_BIT_LIMIT = 1 << _MANT_BITS


def safe_log(value):
    return log(value) if value else ZERO


def logsumexp(values):
    values = tuple(values)
    largest = max(values, default=ZERO)
    if largest == ZERO:
        return ZERO
    return largest + log(fsum(exp(x - largest) for x in values))


def accurate_exp(value):
    """返回与 ``exp(value)`` 最接近的可表示浮点值。

    常规输入直接委托 :func:`math.exp`，因此正规数范围的结果与原实现逐位一致。
    平台 libc 的 ``exp`` 在次正规数边界会把本应舍入为最小次正规数的正值直接
    冲刷为零（真实结果仍为正且可表示）。此时先按精确的 2 的整数次幂把参数平移
    到正规数区间取指数，再以 :func:`math.frexp` 拆出尾数与二进制指数，最后在
    2**-1074 的 ULP 整数网格上显式舍入，还原最接近的次正规数。真实结果小于
    最小次正规数一半时，最近可表示值本来就是零，仍按零返回；``-inf`` 等零质量
    契约保持不变。
    """
    result = exp(value)
    if result != 0.0 or not isfinite(value):
        return result
    shift = _SUBNORMAL_SHIFT * LN2
    mantissa, binary_exp = frexp(exp(value + shift))
    target_exp = binary_exp - _SUBNORMAL_SHIFT
    if target_exp >= _MIN_NORMAL_EXP:
        return ldexp(mantissa, target_exp)
    ulp_value = mantissa * (2.0 ** (target_exp + _ULP_BIAS))
    ulps = int(ulp_value + 0.5)
    if ulps <= 0:
        return 0.0
    return _UNPACK('<d', _PACK('<Q', ulps))[0]


def _exact_fraction(value):
    """正有限浮点数的精确有理值。"""
    bits = _UNPACK('<Q', _PACK('<d', value))[0]
    exponent = (bits >> _MANT_BITS) & _EXP_MASK
    mantissa = bits & (_SUBNORMAL_BIT_LIMIT - 1)
    if exponent == _SUBNORMAL_EXP:
        return Fraction(mantissa, 1 << (_MANT_BITS + _EXP_BIAS + 1))
    return Fraction(_SUBNORMAL_BIT_LIMIT | mantissa,
                    1 << (_MANT_BITS + _EXP_BIAS + 1 - exponent))


def _round_to_even(fraction):
    """把非负有理数按就近偶数规则舍入为整数。"""
    whole, remainder = divmod(fraction.numerator, fraction.denominator)
    doubled = remainder * 2
    if doubled < fraction.denominator:
        return whole
    if doubled > fraction.denominator:
        return whole + 1
    return whole if whole % 2 == 0 else whole + 1


def accurate_multiply(left, right):
    """返回与 ``left * right`` 最接近的可表示浮点值。

    正规数区间的乘积由硬件直接给出且与历史实现逐位一致。平台在结果落入次正规数
    区间时会冲刷为零；此时用两个操作数的精确二进制有理值在 2**-1074 的 ULP
    整数网格上做一次就近偶数舍入，保证正且可表示的乘积不被记为零，而真实结果
    小于半个 ULP 时仍按零返回。零操作数与非有限值沿用硬件契约。
    """
    if left == 0.0 or right == 0.0:
        return left * right
    hardware = left * right
    if hardware != 0.0 or not isfinite(left) or not isfinite(right):
        return hardware
    ulps = _round_to_even(_exact_fraction(left) * _exact_fraction(right) / _ULP_UNIT)
    if ulps <= 0:
        return 0.0
    return _UNPACK('<d', _PACK('<Q', ulps))[0]


def accurate_sum(values):
    """返回与输入精确总和最接近的可表示浮点值。

    :func:`math.fsum` 内部保留部分和并做一次正确舍入，在次正规数区间也不会像
    逐项 ``+=`` 那样丢失可表示的正值，因此直接委托以保证极小质量的合并不被冲刷。
    """
    return fsum(values)
