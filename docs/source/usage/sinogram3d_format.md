# Sinogram3D format

This page describes the *Sinogram3D* data structure in YRT-PET.

Unlike the *Histogram3D* (see `histogram3d_format`), which uses logical
detector-pair indices as bin coordinates, a *Sinogram3D* uses physical
coordinates:

- **phi** — view angle in $[0, \pi)$
- **r** — signed radial offset in $(-R, R)$ where $R$ is the scanner radius
- **z** — axial plane index (segment-compressed)
- **tof** — time-of-flight bin (1 for non-TOF data)

This makes sinograms more portable across scanners with different ring counts
and ring geometries, and directly compatible with analytic reconstruction and
scatter estimation algorithms that expect standard PET sinogram coordinates.

## SinogramParams

A `SinogramParams` object fully describes a sinogram geometry.
User-specified fields:

| Field         | Description                                                                  |
|---------------|------------------------------------------------------------------------------|
| `numPhi`      | Number of view-angle bins over $[0, \pi)$                                    |
| `numR`        | Number of radial-offset bins over $(-R, R)$                                  |
| `span`        | Axial compression factor (1 = no compression)                                |
| `maxRingDiff` | Max ring difference to include; 0 = direct planes, `numRings-1` = all planes |
| `numTOF`      | Number of TOF bins (1 for non-TOF data)                                      |

Derived (read-only) fields:

| Field        | Description                                                    |
|--------------|----------------------------------------------------------------|
| `numZ`       | Total number of axial planes across all segments               |
| `numSegSide` | Number of segments on each side: `maxRingDiff / span + 1`      |
| `phiStep`    | $\pi / \text{numPhi}$                                          |
| `rStep`      | $2R / \text{numR}$                                             |
| `rMin`       | $-R$ (center of the first radial bin)                          |

The most convenient way to build a `SinogramParams` is `fromScanner`:

```python3
params = yrt.SinogramParams.fromScanner(
    scanner,
    numPhi=200,
    numR=200,
    span=11,
    maxRingDiff=scanner.numRings - 1,  # or 0 for direct planes only
    numTOF=1)
```

## Axial (z) organisation — segments and span

The axial dimension uses segment-based compression as in standard 3D PET
sinograms.

Segments are ordered as $0, +1, -1, +2, -2, \ldots$ The number of axial planes
in each segment decreases with $|s|$:

$$
N_\text{planes}(s) = N_\text{rings} - |s| \cdot \text{span}
$$

The total axial size is:

$$
\text{numZ} = N_\text{rings} + 2 \sum_{s=1}^{\text{numSegSide}-1}
              (N_\text{rings} - s \cdot \text{span})
$$

Segment $s > 0$ stores LORs where ring$_2$ - ring$_1$ = $s \cdot \text{span}$;
segment $s < 0$ is the mirror.

## Array format

The array is stored in C row-major order with shape:

$$
[\text{numTOF},\ \text{numZ},\ \text{numPhi},\ \text{numR}]
$$

Flat bin index:

$$
b = \text{tof} \cdot (\text{numZ} \cdot \text{numPhi} \cdot \text{numR})
  + z \cdot (\text{numPhi} \cdot \text{numR})
  + \phi \cdot \text{numR}
  + r
$$

## File format

Each sinogram is stored as two files that must stay together:

- **`<name>.sino`** — binary array (pure storage)
- **`<name>.sinoparams`** — JSON companion file (geometry metadata)

#### `.sino` binary layout (all little-endian on x86)

| Bytes                                | Type      | Value / Description       |
|--------------------------------------|-----------|---------------------------|
| 4                                    | `int32`   | Magic number: `732174000` (same as plain `Array4D`) |
| 4                                    | `int32`   | Number of dimensions: `4` |
| 8                                    | `uint64`  | `numTOF`                  |
| 8                                    | `uint64`  | `numZ`                    |
| 8                                    | `uint64`  | `numPhi`                  |
| 8                                    | `uint64`  | `numR`                    |
| 4 × `numTOF`×`numZ`×`numPhi`×`numR` | `float32` | Projection values         |

Total header: 40 bytes.

#### `.sinoparams` JSON companion file

```json
{
  "numPhi": 400,
  "numR": 400,
  "numTOF": 1,
  "span": 1,
  "maxRingDiff": 143
}
```

All five user-specified `SinogramParams` fields are stored here.  The binary
array dimensions (`numTOF`, `numZ`, `numPhi`, `numR`) are also embedded in the
`.sino` header for validation, but the `.sinoparams` file is the authoritative
source for parameters.  The scanner JSON must still be supplied separately to
derive ring geometry (`validate()` uses it to compute `numZ`, `phiStep`, etc.).

## C++ usage

```cpp
#include "yrt-pet/datastruct/projection/Sinogram3D.hpp"

// Build params from scanner
const SinogramParams params =
    SinogramParams::fromScanner(scanner, 200, 200, 11, scanner.numRings - 1);

// Allocate and fill
Sinogram3DOwned sino(scanner, params);
sino.allocate();
sino.clearProjections(0.0f);
sino.setProjectionValue(42, 7.0f);

// Write / read back
sino.writeToFile("output.sino");
Sinogram3DOwned sinoIn(scanner, params, "output.sino");
```

`Sinogram3DAlias` wraps an externally-owned buffer with the same interface:

```cpp
Array4DOwned<float> buf(params.numTOF, params.numZ, params.numPhi, params.numR);
Sinogram3DAlias alias(scanner, params);
alias.bind(buf);
```

## Python usage

```python3
import pyyrtpet as yrt
import numpy as np

scanner = yrt.Scanner("myscanner.json")
params = yrt.SinogramParams.fromScanner(scanner, 200, 200, 11,
                                        scanner.numRings - 1)

# Allocate
sino = yrt.Sinogram3DOwned(scanner, params)
sino.allocate()
sino.clearProjections(0.0)

# Zero-copy numpy view (shares memory with the C++ object)
arr = np.asarray(sino)          # shape (numTOF, numZ, numPhi, numR), float32
arr[0, 5, 10, 15] = 3.14

# Write / read back
sino.writeToFile("output.sino")
sino_in = yrt.Sinogram3DOwned(scanner, params)
sino_in.readFromFile("output.sino")

# Wrap an existing numpy array
alias = yrt.Sinogram3DAlias(scanner, params)
alias.bind(arr)
```

## Conversion between Sinogram3D and Histogram3D

Three converter functions are available (both C++ in `yrt::sino` and Python):

| Python function         | Description                                          |
|-------------------------|------------------------------------------------------|
| `fillSinoFromListMode`  | Bin a `ListMode` into a `Sinogram3D` in-place        |
| `sinoFromHistogram3D`   | Convert a `Histogram3D` to a new `Sinogram3DOwned`   |
| `sinoFromHistogram`     | Accumulate any `Histogram` (sensitivity, `RandomsHistogram`) into a new `Sinogram3DOwned`, without a `Histogram3D` in memory |
| `sinoToHistogram3D`     | Convert a `Sinogram3D` to a new `Histogram3DOwned`   |

```python3
# List-mode → sinogram
sino = yrt.Sinogram3DOwned(scanner, params)
sino.allocate()
yrt.fillSinoFromListMode(sino, listmode, num_threads=-1)

# Histogram3D → sinogram
sino = yrt.sinoFromHistogram3D(h3d, params)

# Sensitivity and randoms -> sinograms, without a Histogram3D in memory
norm_sino = yrt.sinoFromHistogram(norm, params, r_max=160)
randoms_sino = yrt.sinoFromHistogram(randoms, params, scale=scan_duration_s,
                                     r_max=160)

# Sinogram → Histogram3D
h3d = yrt.sinoToHistogram3D(sino)
```

The C++ headers are in
`include/yrt-pet/datastruct/projection/SinogramConverter.hpp`.

## 3-D FBP reconstruction (`fbp3d.py`)

The `fbp3d` Python module implements analytic 3-D reconstruction from a
Sinogram3D using the exact **Colsher (1980)** filter.

### Algorithm

For each sinogram segment (group of planes at the same axial inclination β):

1. For each view angle φ, the 2-D array `[num_planes × numR]` of radial
   profiles is assembled.
2. The exact Colsher 2-D filter is applied in `(ρ_r, ρ_z)` Fourier space.
   The filter accounts for the segment inclination β and the scanner
   acceptance angle ψ = arctan(maxRingDiff × ring_pitch / 2R).
3. Each filtered plane is backprojected into every image z-slice it spans,
   then slices are normalised by the number of contributing planes.

The Colsher inverse filter (eq. 16/17 of Colsher 1980) is:

```
H_β⁻¹(ρ, α) = ψρ / arcsin(sin ψ / √q)   q > sin²ψ
             = 2ψρ / π                    q ≤ sin²ψ
```

where `ρ = √(ρ_r² + ρ_z²)` and `q = (ρ_z² + ρ_r² sin²β) / ρ²`.

### Python API

```python3
from pyyrtpet.fbp3d import fbp3d

volume = fbp3d(sino, scanner,
               image_size=200,
               fov=400.0,
               window='hann',   # 'none', 'hann', 'hamming'
               verbose=True)
# volume: numpy array [numRings, image_size, image_size], float32
```

### CLI

```
python -m pyyrtpet.fbp3d \
    --scanner myscanner.json \
    --input   frame0.sino \
    --output  image.rawd \
    --image_size 200 \
    --fov 400 \
    --window hann
```

Output is a raw float32 array (`.rawd`) or NumPy file (`.npy`).

## Command-line: `yrtpet_make_sinogram`

The `yrtpet_make_sinogram` executable bins a list-mode file into a `.sino` file.

```
yrtpet_make_sinogram \
    --scanner myscanner.json \
    --format  LM \
    --input   scan.lm \
    --out     frame0.sino \
    --num_phi 200 \
    --num_r   200 \
    --span    11
```

The default for `--max_ring_diff` is the scanner's maximum ring difference.
Pass `--max_ring_diff 0` for direct planes only.  `--span 1` disables axial
compression.

## Corrector and projector integration

`Sinogram3D` inherits from `Histogram` (and transitively from
`ProjectionData`), so it is a first-class input to the corrector and the
projector pipeline.  Pass it anywhere a `Histogram*` or `ProjectionData*` is
expected, for example as the scatter estimate in `Corrector::setScatter`.
