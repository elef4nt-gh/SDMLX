# LTX 2.5 Suite runtime setup (0.3.0 RC1)

LTX 2.5 uses an isolated Python environment to preserve its validated MLX
versions. Its source packages are included in this Suite; it does not need
`SDMLX-Labs/LTX25` after the new runtime has been set up. This does not install
model weights or provision the required LTX 2.5 model package.

Use a Python 3.13 interpreter to run, once, from this Suite:

```sh
python3.13 install_ltx25_runtime.py
```

Setup downloads the pinned Python dependencies once from the configured Python
package index. It then builds both bundled LTX packages, checks dependencies and
source integrity, and puts the environment under `.venv-ltx25` inside the
Suite. Running Comfy thereafter does not download runtime packages. The setup
refuses to overwrite an existing destination; if setup fails, it removes only
the new environment it created. It never changes Comfy's Python environment.

The explicit `SDMLX_LTX25_PYTHON` override is still supported for deliberate
expert use. Existing model packages and workflow semantics are unchanged.
The bundled source snapshot is MIT licensed; see its LICENSE and manifest.
