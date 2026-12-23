[![Langulus::SIMD CI](https://github.com/Langulus/SIMD/actions/workflows/ci.yml/badge.svg)](https://github.com/Langulus/SIMD/actions/workflows/ci.yml)

# Langulus::SIMD

Langulus::SIMD provides element-wise operations on scalars, fixed-size arrays, and compatible vector types. It uses [SIMD Everywhere (SIMDe)](https://github.com/simd-everywhere/simde) for SIMD kernels and lets callers use the same arithmetic API without managing registers directly.

## Getting started

Link the `LangulusSIMD` CMake target and include `<Langulus/SIMD/SIMD.hpp>`. The current Langulus build requires CMake 3.30 or newer and inherits the C++26 requirement from Langulus::Core.

```cpp
#include <Langulus/SIMD/SIMD.hpp>

namespace simd = Langulus::SIMD;

static_assert(simd::Add(20, 22) == 42);

void example() {
    const int input[] {1, 2, 3, 4};
    int shifted[4] {};

    simd::Add(input, 2, shifted); // {3, 4, 5, 6}: broadcast 2 to every lane

    const int expected[] {3, 4, 0, 6};
    const auto matches = simd::Equals(shifted, expected);
    // One bit per lane: true, true, false, true.
}
```

## Main features

- **One API for scalar and vector operations.** Binary arithmetic supports scalar operands, lane-by-lane vector operands, and scalar-to-vector broadcasting. Many operations can return a result or write into a caller-provided destination.
- **Compile-time selection.** Arithmetic and comparisons try a SIMD kernel when the operand types, sizes, and target support it. Where a fallback is provided, the same operation can run without SIMD or participate in constant evaluation when its operands and math permit it. There is no runtime CPU dispatch.
- **Typed registers.** `V128<T>`, `V256<T>`, and `V512<T>` retain the lane type. The available widths depend on the compiler target and `LANGULUS_ALIGNMENT`: the thresholds are 16, 32, and 64 bytes, respectively. Alignment alone does not enable an instruction set.
- **Packed comparisons.** Comparison return overloads default to `Bitmask<N>`, with one bit per compared lane and support for up to 64 lanes. Converting a mask to `bool` tests whether **all** its bits are set.
- **Opt-in saturation.** Pass `<true>` to `Add`, `Subtract`, or `Multiply` for saturating arithmetic, for example `Add<true>(lhs, rhs, out)`.

> [!WARNING]
> **AVX512 support is incomplete!** It will be complete once SIMDe supports it better and the proper hardware is available for testing.

## Operation catalogue

| Category | Operations | Notes |
| --- | --- | --- |
| Arithmetic | `Add`, `Subtract`, `Multiply`, `Divide` | Element-wise; the first three offer saturation. |
| Minimum and maximum | `Min`, `Max` | Pairwise operations, not horizontal reductions. |
| Comparisons | `Equals`, `NotEquals`, `Greater`, `Lesser`, `EqualsOrGreater`, `EqualsOrLesser` | Per-lane results; a packed mask is the default return type. |
| Absolute value and rounding | `Abs`, `Floor`, `Ceil`, `Round` | Unary, element-wise operations. |
| Powers | `Power` | Element-wise exponentiation. SIMD coverage varies by lane type and width. |
| Logarithms | `Log<LogStyle::…>` | Floating-point SIMD inputs. Styles: `Natural`, `Base10` (default), `Base1P` (`log1p`), `Base2`, and `FlooredBase2` (implemented with `logb`). |
| Bitwise operations | `Not`, `XOr`, `ShiftLeft`, `ShiftRight` | Integer lane operations. Native shift coverage varies by lane width and instruction set. |
| Register I/O | `Load`, `Set`, `Fill`, `Store` | Load values into a register, construct a register with padding, broadcast a scalar, or write results back. |
| Lane conversion | `Convert<DEF>(input, output)`, `Pack`, `UnpackLo`, `UnpackHi` | Convert numeric element types or narrow and widen integer register lanes where supported. |
| Shuffle immediates | `Shuffle1`, `Shuffle2`, `Shuffle4` | Compile-time helpers for encoding lane selections for intrinsics. |

A public operation does not imply a native SIMD implementation for every type and width. For example, some integer shifts fall back on SSE-only builds. Prefer the value or output-parameter APIs unless you need to keep an intermediate result in a register.

## Tests

Enable `LANGULUS_OPTION_TESTING` to build `LangulusSIMDTest`. In a configured build, run just this suite with:

```sh
ctest --test-dir <build-directory> -R "^LangulusSIMDTest$" --output-on-failure
```

## Considerations
Langulus::SIMD's current API is unlikely to change drastically. A lot more functions remain to be added, but the changes are likely to be only additive.

## Community feedback
I would love feedback and suggestions, please feel free to join the [forum](https://github.com/Langulus/SIMD/discussions).
However it should be stated clearly, that Langulus is primarily a personal project that I've been developing for over 15 years, and is aiming primarily at satisfying my own requirements.
As such, ideas and suggestions may not be necessarily implemented by [me](https://github.com/Epixu), unless I find them exceedingly useful.
If you really need me to add or improve something that isn't on my daily agenda, you should consider sponsoring me.
