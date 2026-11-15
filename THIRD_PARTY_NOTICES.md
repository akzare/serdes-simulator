# Third-party notices

The legacy notebooks contain portions of serdespy. The package source under
`serdes-simulator-refactor/src/serdes_sim/` is a separate implementation.

## serdespy

Source: [richard259/serdespy](https://github.com/richard259/serdespy).
Copied/adapted portions are identified in
[`serdes-simulator-refactor/docs/PROVENANCE.md`](serdes-simulator-refactor/docs/PROVENANCE.md).

```text
The MIT License (MIT)

Copyright (c) 2022 Richard Barrie

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Reed-Solomon dependency in the legacy notebook

The historical Reed-Solomon source cell has been removed. The archived KP4
experiment imports the published [`reedsolo`](https://github.com/tomerfiliba-org/reedsolomon)
package, listed in [`legacy/requirements.txt`](legacy/requirements.txt). No
reedsolo source is redistributed by this repository. The upstream project
offers the choice of the Unlicense or MIT-0; consult its current license when
installing or redistributing that dependency.
